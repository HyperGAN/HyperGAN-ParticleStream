"""Shared stream runtime helpers for ``StreamTrainer`` and ``ReplicatedStreamTrainer``.

Provides:
- ``PriorManipulator`` construction and ``ManipulatedPrior`` wrapping (while
  keeping ``trainer.prior`` / ``trainer.ema_prior`` as clean base storage priors).
- Detached stream context resolution and RNG-isolated pre-update ``online_predict``.
- Portable ``extra_state_dict`` / ``load_extra_state_dict`` checkpointing.
- Federated ``extract_engine_sync_state`` / ``apply_engine_sync_state`` supporting
  ``sync_prior_stats`` in ``("merge", "master", "local")`` with island-local memory.
"""
from __future__ import annotations

from collections.abc import Mapping
import contextlib
import inspect
import math
from typing import Any

import torch
from torch import nn

from .config import extract_engine_args
from .memory_state import (
    detach_and_clone_state,
    detect_episode_reset,
    extract_memory_output,
    portable_state,
    prepare_mem_state,
    state_batch_size,
    state_to_device,
)

ONLINE_PREDICT_SEED_OFFSET = 7919
_EXTRA_STATE_SCHEMA = 1


def _filter_kwargs_for_callable(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def build_prior_manipulator(
    engine_args: Mapping[str, Any],
    base_prior: nn.Module,
    graph: Any,
    device: torch.device,
    *,
    context_dim_override: int | None = None,
) -> tuple[Any | None, Any | None]:
    """Instantiate the configured Tier 2 ``PriorManipulator`` and wrap ``base_prior``."""
    kind = engine_args.get("prior_manipulator", "none")
    if not kind or kind == "none":
        return None, None

    from particlegan.priors import ManipulatedPrior
    from particlestream.vector_priors import (
        VectorCausalContractionPrior,
        VectorFeatureConditionalPrior,
        VectorGAILConditionalPrior,
    )

    cls_map = {
        "vector_feature": VectorFeatureConditionalPrior,
        "vector_gail": VectorGAILConditionalPrior,
        "vector_causal_contraction": VectorCausalContractionPrior,
    }
    cls = cls_map.get(kind)
    if cls is None:
        raise ValueError(f"Unsupported prior_manipulator kind: {kind!r}")

    recipe_kwargs: dict[str, Any] = {}
    stream_recipe = engine_args.get("stream_recipe")
    if stream_recipe:
        from particlestream.recipes import get_stream_recipe

        recipe = get_stream_recipe(stream_recipe)
        prior_kwargs_fn = getattr(recipe, "prior_kwargs", None)
        if callable(prior_kwargs_fn):
            recipe_kwargs = dict(prior_kwargs_fn())

    # Filter recipe defaults to the target manipulator class so overriding a
    # recipe cleanly drops incompatible recipe defaults, while explicit user
    # overrides in prior_manipulator_args remain strictly checked.
    kwargs = _filter_kwargs_for_callable(cls.__init__, recipe_kwargs)

    user_kwargs = dict(engine_args.get("prior_manipulator_args") or {})
    kwargs.update(user_kwargs)

    init_params = inspect.signature(cls.__init__).parameters
    accepts_var_kw = any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in init_params.values()
    )
    if engine_args.get("reconstruction_weight") is not None:
        rw = float(engine_args["reconstruction_weight"])
        if accepts_var_kw or "reconstruction_weight" in init_params:
            kwargs["reconstruction_weight"] = rw
        elif rw != 0.0:
            raise ValueError(
                f"prior_manipulator={kind!r} is strictly pure-adversarial and does not "
                f"accept nonzero reconstruction_weight={rw!r}"
            )
    if engine_args.get("reconstruction_loss") is not None:
        rl = str(engine_args["reconstruction_loss"])
        if accepts_var_kw or "reconstruction_loss" in init_params:
            kwargs["reconstruction_loss"] = rl
        elif rl != "none":
            raise ValueError(
                f"prior_manipulator={kind!r} is strictly pure-adversarial and does not "
                f"accept reconstruction_loss={rl!r}"
            )

    if context_dim_override is not None:
        kwargs["context_dim"] = int(context_dim_override)
    elif "context_dim" not in kwargs or kwargs["context_dim"] is None:
        # Infer context_dim from memory_component when not explicitly supplied.
        mem_name = engine_args.get("memory_component")
        context_key = engine_args.get("context_key")
        if mem_name and mem_name in getattr(graph, "models", {}):
            if (
                context_key is None
                or context_key == f"components.{mem_name}"
                or context_key.startswith(f"components.{mem_name}.")
            ):
                mem_mod = graph.models[mem_name]
                inferred = getattr(mem_mod, "context_dim", None)
                if isinstance(inferred, int) and inferred >= 0:
                    kwargs["context_dim"] = inferred

    manipulator = cls(**kwargs).to(device)
    manipulated = ManipulatedPrior(base_prior, [manipulator])
    return manipulator, manipulated


_PER_SLOT_MANIPULATOR_BUFFERS: frozenset[str] = frozenset({
    "return_trace",
    "return_mean",
    "return_var",
    "slot_gail_updates",
})


def is_causal_contraction_manipulator(manipulator: Any) -> bool:
    """Return True when ``manipulator`` is a ``VectorCausalContractionPrior``-style module."""
    return (
        manipulator is not None
        and hasattr(manipulator, "rff_bank")
        and hasattr(manipulator, "_online_rff_states")
    )


def _manipulator_update_count(manipulator: Any) -> int:
    if manipulator is None:
        return 0
    for attr in ("assignment_updates", "online_updates"):
        val = getattr(manipulator, attr, None)
        if isinstance(val, torch.Tensor):
            return int(val.item())
        if isinstance(val, int):
            return int(val)
    return 0


def _stats_has_updates(stats: Mapping[str, Any]) -> bool:
    return (
        int(stats.get("assignment_updates", 0)) > 0
        or int(stats.get("feature_count", 0)) > 0
        or int(stats.get("online_updates", 0)) > 0
    )


def _adapt_online_slots(
    manipulator: Any,
    slot_batch_size: int,
    *,
    device: torch.device,
) -> None:
    """Adapt per-slot ``VectorCausalContractionPrior`` online state for elastic batch-size resume."""
    if not is_causal_contraction_manipulator(manipulator):
        return
    old_slots = int(getattr(manipulator, "_online_slot_count", 0))
    if old_slots in (0, slot_batch_size):
        return

    rff_bank = getattr(manipulator, "rff_bank", ())
    rff_states = getattr(manipulator, "_online_rff_states", [])
    adapted_rff: list[torch.Tensor] = []
    for mem, st in zip(rff_bank, rff_states):
        st_dev = st.detach().to(device=device)
        s_mat, tail, tlen = mem.unpack_state(st_dev)
        # Pool learned associative memory across previous slots while resetting per-slot
        # episode tails (matching _mem_state reset on cross-topology resume).
        s_mean = (
            s_mat.mean(dim=0, keepdim=True)
            .expand(slot_batch_size, *s_mat.shape[1:])
            .contiguous()
            .clone()
        )
        fresh_tail = torch.zeros(
            (slot_batch_size, *tail.shape[1:]),
            device=st_dev.device,
            dtype=tail.dtype,
        )
        fresh_tlen = torch.zeros(
            (slot_batch_size, *tlen.shape[1:]),
            device=st_dev.device,
            dtype=tlen.dtype,
        )
        adapted_rff.append(mem.pack_state(s_mean, fresh_tail, fresh_tlen))
    manipulator._online_rff_states = adapted_rff

    scan_state = getattr(manipulator, "_online_scan_state", None)
    work_dtype = scan_state.dtype if isinstance(scan_state, torch.Tensor) and scan_state.numel() else torch.float32
    ctx_dim = int(getattr(manipulator, "context_dim", 0))
    manipulator._online_slot_count = int(slot_batch_size)
    manipulator._online_scan_state = torch.zeros((slot_batch_size, ctx_dim), device=device, dtype=work_dtype)
    manipulator._online_drift_state = torch.zeros((slot_batch_size, ctx_dim), device=device, dtype=work_dtype)
    manipulator._online_prev_ctx = torch.zeros((slot_batch_size, ctx_dim), device=device, dtype=work_dtype)
    manipulator._online_has_prev = torch.zeros((slot_batch_size,), device=device, dtype=torch.bool)
    manipulator._thermo_ring_count = 0
    if isinstance(getattr(manipulator, "_thermo_target_ring", None), torch.Tensor) and manipulator._thermo_target_ring.numel():
        manipulator._thermo_target_ring.zero_()
    if isinstance(getattr(manipulator, "_thermo_hit_ring", None), torch.Tensor) and manipulator._thermo_hit_ring.numel():
        manipulator._thermo_hit_ring.zero_()


def manipulator_replica_digest_state(
    manipulator: Any,
    *,
    include_stats: bool,
) -> dict[str, Any] | None:
    """Return the cross-rank shared portion of ``manipulator`` state for ``_replica_digest``."""
    if manipulator is None:
        return None
    out: dict[str, Any] = {}
    trainable = {
        name: param.detach()
        for name, param in manipulator.named_parameters()
        if param.requires_grad
    }
    if trainable:
        out["trainable_params"] = trainable
    if include_stats:
        if is_causal_contraction_manipulator(manipulator):
            # Hash shared cross-rank RFF associative matrices S and update count while
            # excluding strictly rank-local per-slot episode traces (scan/drift/prev_ctx/tail).
            shared_rff = [
                mem.unpack_state(st)[0].detach()
                for mem, st in zip(manipulator.rff_bank, manipulator._online_rff_states)
            ]
            out["stats"] = {
                "format": "vector_causal_contraction_shared_v1",
                "target_dim": getattr(manipulator, "_resolved_target_dim", None),
                "context_dim": int(getattr(manipulator, "context_dim", 0)),
                "online_updates": int(manipulator.online_updates.item()),
                "shared_rff_s": shared_rff,
            }
        else:
            export_fn = getattr(manipulator, "export_stats_state", None)
            if callable(export_fn):
                out["stats"] = export_fn()
    return out if out else None


def _serialize_manipulator_state(manipulator: Any) -> dict[str, Any]:
    """Capture full portable state of a ``PriorManipulator`` for bit-exact resume."""
    payload: dict[str, Any] = {
        "class": f"{type(manipulator).__module__}.{type(manipulator).__qualname__}",
        "state_dict": portable_state(dict(manipulator.state_dict())),
    }
    export_fn = getattr(manipulator, "export_stats_state", None)
    if callable(export_fn):
        payload["stats_state"] = portable_state(export_fn())
    for attr, key in (
        ("_routing_gen", "routing_gen_state"),
        ("_thermostat_gen", "thermostat_gen_state"),
    ):
        gen = getattr(manipulator, attr, None)
        if isinstance(gen, torch.Generator):
            payload[key] = gen.get_state().to(device="cpu", copy=True)
    return payload


def _restore_manipulator_state(
    manipulator: Any,
    saved: Mapping[str, Any],
    *,
    device: torch.device,
    slot_batch_size: int,
) -> None:
    """Restore full ``PriorManipulator`` state onto ``device``, adapting per-slot buffers if needed."""
    raw_sd = saved.get("state_dict")
    if isinstance(raw_sd, Mapping):
        prepared_sd: dict[str, Any] = {}
        for key, val in raw_sd.items():
            if isinstance(val, torch.Tensor):
                leaf = key.rsplit(".", 1)[-1]
                if (
                    leaf in _PER_SLOT_MANIPULATOR_BUFFERS
                    and val.ndim == 1
                    and int(val.shape[0]) not in (0, slot_batch_size)
                ):
                    prepared_sd[key] = torch.empty(0, device=device, dtype=val.dtype)
                else:
                    prepared_sd[key] = val.detach().to(device=device).clone()
            else:
                prepared_sd[key] = val
        manipulator.load_state_dict(prepared_sd, strict=True)
        _adapt_online_slots(manipulator, slot_batch_size, device=device)
    else:
        # Fallback if only stats_state is present.
        stats_state = saved.get("stats_state")
        if isinstance(stats_state, Mapping):
            merge_fn = getattr(manipulator, "merge_stats_state", None)
            if callable(merge_fn):
                merge_fn(state_to_device(dict(stats_state), device), mode="master")
                _adapt_online_slots(manipulator, slot_batch_size, device=device)

    for attr, key in (
        ("_routing_gen", "routing_gen_state"),
        ("_thermostat_gen", "thermostat_gen_state"),
    ):
        gen = getattr(manipulator, attr, None)
        saved_gen = saved.get(key)
        if isinstance(gen, torch.Generator) and isinstance(saved_gen, torch.Tensor):
            if saved_gen.shape == gen.get_state().shape and saved_gen.dtype == torch.uint8:
                gen.set_state(saved_gen.to(device="cpu", copy=True))


class StreamStateMixin:
    """Shared stream episode-memory, online-prediction, checkpoint, and federation logic."""

    def _init_stream_state(
        self,
        config: Mapping[str, Any],
        *,
        slot_batch_size: int,
        rank: int = 0,
    ) -> None:
        self._engine_args = extract_engine_args(config)
        self._memory_component_name: str | None = self._engine_args["memory_component"]
        self._mem_state_key: str = self._engine_args["mem_state_key"]
        self._episode_reset_key: str = self._engine_args["episode_reset_key"]
        self._episode_id_key: str = self._engine_args["episode_id_key"]
        self._target_key: str = self._engine_args["target_key"]
        self._context_key: str | None = self._engine_args["context_key"]
        self._online_predict: bool = bool(self._engine_args["online_predict"])
        self._online_predict_use_ema: bool = bool(self._engine_args["online_predict_use_ema"])
        self._sync_prior_stats: str = str(self._engine_args["sync_prior_stats"])
        self._all_gather_prior_stats: bool = bool(self._engine_args["all_gather_prior_stats"])
        self._slot_batch_size: int = int(slot_batch_size)

        if self._memory_component_name is not None:
            if self._memory_component_name not in self.graph.models:
                raise ValueError(
                    f"Configured memory_component {self._memory_component_name!r} "
                    "was not found in graph.models"
                )

        self._mem_state: Any = None
        self._prev_episode_ids: torch.Tensor | list[Any] | None = None
        self._episode_steps: torch.Tensor | None = None
        self._total_episodes: int = 0
        self._last_draw_context: dict[str, Any] | None = None

        seed = int(config["training"]["seed"])
        pred_seed = (seed + ONLINE_PREDICT_SEED_OFFSET + 104729 * int(rank)) % (2 ** 63)
        self._online_predict_stream = torch.Generator(device=self.device).manual_seed(pred_seed)

        self._explicit_context_dim: bool = (
            "context_dim" in (self._engine_args.get("prior_manipulator_args") or {})
        )
        self._resolved_context_dim_override: int | None = None
        self._manipulator_in_opt_g: bool = False
        self._manipulator_opt: Any | None = None
        self._manipulator_opt_base_lr: float = float(config["optimizer"]["lr"])
        self.prior_manipulator, self.manipulated_prior = build_prior_manipulator(
            self._engine_args, self.prior, self.graph, self.device
        )
        self._register_manipulator_in_opt_g()
        self._sync_delta_manipulator: Any | None = None
        self._reset_sync_delta_manipulator()

    def _manipulator_trainable_params(self) -> list[nn.Parameter]:
        if self.prior_manipulator is None:
            return []
        return [p for p in self.prior_manipulator.parameters() if p.requires_grad]

    def _register_manipulator_in_opt_g(self) -> None:
        """Register statically initialized ``PriorManipulator`` params (e.g. ``StickBreakingCopyGate``) in ``opt_g``."""
        manip_params = self._manipulator_trainable_params()
        if not manip_params:
            return
        existing_ids = {
            id(p) for grp in self.opt_g.param_groups for p in grp["params"]
        }
        new_params = [p for p in manip_params if id(p) not in existing_ids]
        if not new_params:
            self._manipulator_in_opt_g = True
            return
        template = {
            k: v for k, v in self.opt_g.param_groups[0].items() if k != "params"
        }
        router_group = dict(template)
        router_group["params"] = new_params
        if "role" in template:
            router_group["role"] = "router"
        self.opt_g.add_param_group(router_group)
        if hasattr(self, "lr_roles") and self.lr_roles:
            self.lr_roles[0].append("router")
        if hasattr(self, "base_lrs") and self.base_lrs:
            self.base_lrs[0].append(float(router_group["lr"]))
        if hasattr(self.opt_g, "_scalar_geometries"):
            try:
                from particlegan._unified_v22 import collect_scalar_geometries

                self.opt_g._scalar_geometries.update(
                    collect_scalar_geometries((self.prior_manipulator,))
                )
            except Exception:
                pass
        self._manipulator_in_opt_g = True

    def _ensure_lazy_manipulator_optimizer(self) -> None:
        """Create a dedicated optimizer for lazily bound ``PriorManipulator`` params without altering ``opt_g`` layout."""
        if self._manipulator_in_opt_g:
            return
        manip_params = self._manipulator_trainable_params()
        if not manip_params:
            self._manipulator_opt = None
            return
        opt_cfg = self.config.get("optimizer", {})
        betas = tuple(float(b) for b in opt_cfg.get("betas", (0.0, 0.999)))
        self._manipulator_opt = torch.optim.Adam(
            manip_params,
            lr=self._manipulator_opt_base_lr,
            betas=betas,
        )

    def _scale_manipulator_optimizer_lr(self, scale: float) -> None:
        if self._manipulator_opt is None:
            return
        lr = self._manipulator_opt_base_lr * float(scale)
        for grp in self._manipulator_opt.param_groups:
            grp["lr"] = lr

    def _apply_manipulator_trainable_params(
        self,
        peer_params: Mapping[str, Any] | None,
        *,
        blend_weight: float | None = None,
    ) -> None:
        if not isinstance(peer_params, Mapping) or self.prior_manipulator is None:
            return
        local_params = {
            name: param
            for name, param in self.prior_manipulator.named_parameters()
            if param.requires_grad
        }
        if not local_params:
            return
        with torch.no_grad():
            for name, param in local_params.items():
                src = peer_params.get(name)
                if not isinstance(src, torch.Tensor) or src.shape != param.shape:
                    continue
                src_t = src.detach().to(device=param.device, dtype=param.dtype)
                if blend_weight is None:
                    param.data.copy_(src_t)
                else:
                    alpha = max(0.0, min(1.0, float(blend_weight)))
                    param.data.mul_(1.0 - alpha).add_(src_t, alpha=alpha)

    def _reset_sync_delta_manipulator(self) -> None:
        """Reset the incremental federated delta accumulator (used in ``sync_prior_stats='merge'``)."""
        if self.prior_manipulator is None or self._sync_prior_stats != "merge":
            self._sync_delta_manipulator = None
            return
        shadow, _ = build_prior_manipulator(
            self._engine_args,
            self.prior,
            self.graph,
            self.device,
            context_dim_override=self._resolved_context_dim_override,
        )
        if shadow is not None:
            shadow.requires_grad_(False)
        self._sync_delta_manipulator = shadow

    def _maybe_bind_lazy_context_dim(self, incoming_context_dim: int) -> None:
        """Lazily bind ``context_dim`` on an untouched manipulator before its first observation."""
        if (
            self.prior_manipulator is not None
            and not self._explicit_context_dim
            and getattr(self.prior_manipulator, "context_dim", 0) == 0
            and int(incoming_context_dim) > 0
            and _manipulator_update_count(self.prior_manipulator) == 0
        ):
            self._resolved_context_dim_override = int(incoming_context_dim)
            self.prior_manipulator, self.manipulated_prior = build_prior_manipulator(
                self._engine_args,
                self.prior,
                self.graph,
                self.device,
                context_dim_override=self._resolved_context_dim_override,
            )
            self._ensure_lazy_manipulator_optimizer()
            self._reset_sync_delta_manipulator()

    def _commit_prior_observations(
        self,
        contexts: torch.Tensor,
        features: torch.Tensor,
        *,
        episode_reset: torch.Tensor | None = None,
        fake_d: torch.Tensor | None = None,
    ) -> None:
        """Commit observations to both live manipulator and incremental federation delta tracker."""
        if self.prior_manipulator is None:
            return
        extra: dict[str, Any] = {}
        if episode_reset is not None:
            extra["episode_reset"] = episode_reset
        if fake_d is not None:
            extra["fake_d"] = fake_d
        live_kwargs = _filter_kwargs_for_callable(
            self.prior_manipulator.commit_observations, extra
        )
        self.prior_manipulator.commit_observations(contexts, features, **live_kwargs)
        if self._sync_delta_manipulator is not None:
            delta_kwargs = _filter_kwargs_for_callable(
                self._sync_delta_manipulator.commit_observations, extra
            )
            self._sync_delta_manipulator.commit_observations(
                contexts, features, **delta_kwargs
            )

    def _prepare_stream_batch(
        self,
        batch: Mapping[str, Any],
        *,
        batch_size: int,
    ) -> tuple[dict[str, Any], torch.Tensor, tuple[Any, torch.Tensor, int]]:
        prepared = dict(batch)
        episode_reset, next_ids = detect_episode_reset(
            prepared,
            self._prev_episode_ids,
            batch_size=batch_size,
            device=self.device,
            reset_key=self._episode_reset_key,
            episode_id_key=self._episode_id_key,
        )

        if self._episode_steps is None or int(self._episode_steps.shape[0]) != batch_size:
            next_episode_steps = torch.zeros(batch_size, dtype=torch.long, device=self.device)
            new_episodes = batch_size
        else:
            prev_steps = self._episode_steps.to(device=self.device)
            next_episode_steps = torch.where(
                episode_reset,
                torch.zeros_like(prev_steps),
                prev_steps + 1,
            )
            new_episodes = int(episode_reset.sum().item())

        if self._memory_component_name is not None:
            mem_module = self.graph.models[self._memory_component_name]
            ref_tensor = prepared.get(self._target_key)
            if not (isinstance(ref_tensor, torch.Tensor) and ref_tensor.is_floating_point()):
                ref_tensor = prepared.get("real")
            ref_dtype = (
                ref_tensor.dtype
                if isinstance(ref_tensor, torch.Tensor) and ref_tensor.is_floating_point()
                else torch.float32
            )
            mem_state = prepare_mem_state(
                mem_module,
                self._mem_state,
                episode_reset,
                batch_size=batch_size,
                device=self.device,
                dtype=ref_dtype,
            )
            prepared[self._mem_state_key] = mem_state
            prepared[self._episode_reset_key] = episode_reset

        pending_meta = (next_ids, next_episode_steps, new_episodes)
        return prepared, episode_reset, pending_meta

    def _resolve_stream_context(
        self,
        batch: Mapping[str, Any],
        *,
        batch_size: int,
    ) -> torch.Tensor | None:
        """Resolve a detached ``[B, C]`` conditioning context for Tier 2 ``PriorManipulator``."""
        key = self._context_key
        value: Any = None
        if key is not None:
            if key.startswith("components."):
                with torch.no_grad():
                    tmp_ctx = {
                        "latent": None,
                        "batch": batch,
                        "components": {},
                        "prior": {},
                        "_prior": self.prior,
                    }
                    value = self.graph.resolve(key, tmp_ctx)
            else:
                batch_field = key.removeprefix("batch.")
                if batch_field not in batch:
                    raise ValueError(f"Configured context_key {key!r} is missing from batch")
                value = batch[batch_field]
        elif self._memory_component_name is not None:
            with torch.no_grad():
                tmp_ctx = {
                    "latent": None,
                    "batch": batch,
                    "components": {},
                    "prior": {},
                    "_prior": self.prior,
                }
                raw = self.graph.call(self._memory_component_name, tmp_ctx)
                value, _ = extract_memory_output(raw)
        elif (
            self.prior_manipulator is not None
            and getattr(self.prior_manipulator, "context_dim", 0) == 0
            and not self._explicit_context_dim
        ):
            return None
        elif isinstance(batch.get("context"), torch.Tensor):
            value = batch["context"]
        elif isinstance(batch.get("condition"), torch.Tensor):
            value = batch["condition"]
        else:
            return None

        if value is None:
            return None
        if not isinstance(value, torch.Tensor):
            raise ValueError(
                f"Resolved stream context must be a Tensor, got {type(value).__name__}"
            )
        ctx = value.detach().to(device=self.device, dtype=torch.float32)
        if ctx.ndim == 1:
            if int(ctx.shape[0]) != batch_size:
                raise ValueError(
                    f"1D stream context length {ctx.shape[0]} does not match batch_size {batch_size}"
                )
            ctx = ctx.unsqueeze(1)
        elif ctx.ndim >= 2:
            if int(ctx.shape[0]) != batch_size:
                raise ValueError(
                    f"Stream context leading dim {ctx.shape[0]} does not match batch_size {batch_size}"
                )
            ctx = ctx.reshape(batch_size, -1)
        else:
            raise ValueError("Stream context must have at least 1 dimension [B, ...]")

        # If context_key was configured without explicit context_dim, bind context_dim lazily
        # before the first observation is committed.
        self._maybe_bind_lazy_context_dim(int(ctx.shape[1]))

        if self.prior_manipulator is not None and getattr(self.prior_manipulator, "context_dim", 0) == 0:
            return None
        return ctx

    def _resolve_stream_target(self, batch: Mapping[str, Any]) -> torch.Tensor:
        if self._target_key not in batch:
            raise ValueError(f"Configured target_key {self._target_key!r} is missing from batch")
        target = batch[self._target_key]
        if not isinstance(target, torch.Tensor):
            raise ValueError(f"batch[{self._target_key!r}] must be a Tensor")
        return target.detach().to(device=self.device)

    def _run_online_predict(
        self,
        batch: Mapping[str, Any],
        stream_context: torch.Tensor | None,
        episode_reset: torch.Tensor,
        *,
        batch_size: int,
    ) -> dict[str, float]:
        """Run a detached, RNG-isolated pre-update prediction and return ``online/*`` metrics."""
        from hypergan.checkpoints import capture_rng, restore_rng
        from hypergan.recipes import generation_output

        rng = capture_rng()
        stream_states = {name: s.get_state() for name, s in self.streams.items()}
        pred_graph = self.ema_graph if self._online_predict_use_ema else self.graph
        saved_graph_modes = [(m, m.training) for m in pred_graph.modules()]
        saved_prior_modes = [(m, m.training) for m in self.prior.modules()]
        saved_manip_modes = (
            [(m, m.training) for m in self.prior_manipulator.modules()]
            if self.prior_manipulator is not None
            else []
        )
        saved_diag_buffers: list[tuple[torch.Tensor, torch.Tensor]] = []
        if self.prior_manipulator is not None:
            for attr in ("last_mean_hit", "last_copy_weight", "last_thermostat_p_drop"):
                buf = getattr(self.prior_manipulator, attr, None)
                if isinstance(buf, torch.Tensor):
                    saved_diag_buffers.append((buf, buf.detach().clone()))
        prev_probe = getattr(pred_graph, "_probe_hook", None)
        pred_graph._probe_hook = None
        try:
            pred_graph.eval()
            if self.prior_manipulator is not None:
                from particlegan.priors import ManipulatedPrior

                base_p = self.ema_prior if self._online_predict_use_ema else self.prior
                pred_prior = (
                    ManipulatedPrior(base_p, [self.prior_manipulator])
                    if self._online_predict_use_ema
                    else self.manipulated_prior
                )
                pred_prior.eval()
                ctx_cm = (
                    self.prior_manipulator.eval_context(stream_context)
                    if callable(getattr(self.prior_manipulator, "eval_context", None))
                    else contextlib.nullcontext()
                )
            else:
                pred_prior = self.ema_prior if self._online_predict_use_ema else self.prior
                pred_prior.eval()
                ctx_cm = contextlib.nullcontext()

            with torch.no_grad(), ctx_cm:
                z_pred, _ = pred_prior.sample(batch_size, generator=self._online_predict_stream)
                pred_ctx = pred_graph.generate(z_pred, batch, prior=pred_prior)
                if (
                    self.prior_manipulator is not None
                    and getattr(pred_prior, "postprocesses_generated", False)
                ):
                    pred_ctx["generated"] = pred_prior.postprocess_generated(pred_ctx["generated"])
                # Resolve the primary adversarial fake binding (e.g. 'generated' [B, D]) rather
                # than sampling.generated, which may be a visualization/preview overlay component.
                program = getattr(self, "program", None)
                terms = getattr(program, "adversarial_terms", ()) if program is not None else ()
                if terms:
                    pred = pred_graph.resolve(terms[0].generator_phase.fake.path, pred_ctx)
                elif isinstance(pred_ctx.get("generated"), torch.Tensor):
                    pred = pred_ctx["generated"]
                else:
                    pred = generation_output(pred_graph, pred_ctx, self.config["sampling"])
                target = self._resolve_stream_target(batch)
                if pred.shape != target.shape and pred.numel() == target.numel():
                    pred = pred.reshape(target.shape)
                diff = pred.detach().float() - target.detach().float()
                mse_val = float(diff.square().mean().item())
                l1_val = float(diff.abs().mean().item())
                reset_frac = float(episode_reset.float().mean().item())
        finally:
            pred_graph._probe_hook = prev_probe
            for mod, mode in saved_graph_modes:
                mod.training = mode
            for mod, mode in saved_prior_modes:
                mod.training = mode
            for mod, mode in saved_manip_modes:
                mod.training = mode
            with torch.no_grad():
                for buf, prev_val in saved_diag_buffers:
                    buf.copy_(prev_val)
            restore_rng(rng)
            for name, state in stream_states.items():
                self.streams[name].set_state(state)

        return {
            "online/mse": mse_val if math.isfinite(mse_val) else 0.0,
            "online/l1": l1_val if math.isfinite(l1_val) else 0.0,
            "online/reset_fraction": reset_frac if math.isfinite(reset_frac) else 0.0,
        }

    def _extract_next_mem_state(
        self,
        draw_context: Mapping[str, Any] | None,
        batch: Mapping[str, Any],
    ) -> Any:
        if self._memory_component_name is None:
            return None
        raw = None
        if isinstance(draw_context, Mapping):
            comps = draw_context.get("components")
            if isinstance(comps, Mapping) and self._memory_component_name in comps:
                raw = comps[self._memory_component_name]
        if raw is None:
            with torch.no_grad():
                tmp_ctx = {
                    "latent": None,
                    "batch": batch,
                    "components": {},
                    "prior": {},
                    "_prior": self.prior,
                }
                raw = self.graph.call(self._memory_component_name, tmp_ctx)
        _, next_state = extract_memory_output(raw)
        return next_state

    def _commit_stream_step_state(
        self,
        pending_meta: tuple[Any, torch.Tensor, int],
        next_mem_state: Any,
    ) -> None:
        next_ids, next_episode_steps, new_episodes = pending_meta
        self._prev_episode_ids = next_ids
        self._episode_steps = next_episode_steps.detach().clone()
        self._total_episodes += int(new_episodes)
        if self._memory_component_name is not None:
            self._mem_state = detach_and_clone_state(next_mem_state)

    def _prior_rows_for_regularize(
        self,
        ids: torch.Tensor | None,
        fallback_z: torch.Tensor,
    ) -> torch.Tensor:
        table = getattr(self.prior, "z", None)
        if not isinstance(table, torch.Tensor):
            return fallback_z
        if ids is None or self.program.prior_rows == "full":
            return table
        return table[ids.unique()]

    def _stream_metrics_dict(
        self,
        episode_reset: torch.Tensor,
        *,
        manip_loss_val: float | None = None,
    ) -> dict[str, float]:
        mean_ep_step = (
            float(self._episode_steps.float().mean().item())
            if self._episode_steps is not None
            else 0.0
        )
        metrics: dict[str, float] = {
            "stream/reset_fraction": float(episode_reset.float().mean().item()),
            "stream/mean_episode_step": mean_ep_step if math.isfinite(mean_ep_step) else 0.0,
            "stream/total_episodes": float(self._total_episodes),
        }
        if self.prior_manipulator is not None:
            if manip_loss_val is not None and math.isfinite(manip_loss_val):
                metrics["stream/prior_manipulation"] = float(manip_loss_val)
            else:
                metrics["stream/prior_manipulation"] = 0.0
            if is_causal_contraction_manipulator(self.prior_manipulator):
                for key, attr in (
                    ("stream/mean_hit", "last_mean_hit"),
                    ("stream/copy_weight", "last_copy_weight"),
                    ("stream/thermostat_p_drop", "last_thermostat_p_drop"),
                    ("stream/self_feed_steps", "self_feed_steps"),
                ):
                    buf = getattr(self.prior_manipulator, attr, None)
                    val = float(buf.item()) if isinstance(buf, torch.Tensor) else 0.0
                    metrics[key] = val if math.isfinite(val) else 0.0
            else:
                feat_count = getattr(self.prior_manipulator, "feature_count", None)
                ctx_count = getattr(self.prior_manipulator, "context_count", None)
                metrics["stream/feature_count"] = (
                    float(feat_count.item()) if isinstance(feat_count, torch.Tensor) else 0.0
                )
                metrics["stream/context_count"] = (
                    float(ctx_count.item()) if isinstance(ctx_count, torch.Tensor) else 0.0
                )
        return metrics

    # ------------------------------------------------------------------
    # HyperGAN Optional Trainer Checkpoint Hooks
    # ------------------------------------------------------------------

    def extra_state_dict(self) -> dict[str, Any]:
        """Return portable engine state persisted under ``state['engine_state']``."""
        return {
            "schema_version": _EXTRA_STATE_SCHEMA,
            "slot_batch_size": int(self._slot_batch_size),
            "mem_state": portable_state(self._mem_state),
            "prev_episode_ids": portable_state(self._prev_episode_ids),
            "episode_steps": portable_state(self._episode_steps),
            "total_episodes": int(self._total_episodes),
            "online_predict_stream": self._online_predict_stream.get_state().to(
                device="cpu", copy=True
            ),
            "prior_manipulator": (
                _serialize_manipulator_state(self.prior_manipulator)
                if self.prior_manipulator is not None
                else None
            ),
            "sync_delta_manipulator": (
                _serialize_manipulator_state(self._sync_delta_manipulator)
                if self._sync_delta_manipulator is not None
                else None
            ),
            "prior_manipulator_optimizer": (
                portable_state(self._manipulator_opt.state_dict())
                if self._manipulator_opt is not None
                else None
            ),
        }

    def load_extra_state_dict(self, state: dict[str, Any]) -> None:
        """Restore engine state from ``state['engine_state']`` with cross-topology adaptation."""
        if not isinstance(state, Mapping):
            raise ValueError(
                f"StreamTrainer extra state must be a dict, got {type(state).__name__}"
            )
        if state.get("schema_version") != _EXTRA_STATE_SCHEMA:
            raise ValueError(
                f"Unsupported StreamTrainer extra state schema_version: {state.get('schema_version')!r}"
            )

        saved_mem = state.get("mem_state")
        if saved_mem is not None and state_batch_size(saved_mem) == self._slot_batch_size:
            self._mem_state = detach_and_clone_state(state_to_device(saved_mem, self.device))
        else:
            self._mem_state = None

        saved_ids = state.get("prev_episode_ids")
        if saved_ids is not None and len(saved_ids) == self._slot_batch_size:
            self._prev_episode_ids = (
                saved_ids.detach().to(device="cpu", copy=True)
                if isinstance(saved_ids, torch.Tensor)
                else list(saved_ids)
            )
        else:
            self._prev_episode_ids = None

        saved_ep_steps = state.get("episode_steps")
        if (
            isinstance(saved_ep_steps, torch.Tensor)
            and saved_ep_steps.ndim == 1
            and int(saved_ep_steps.shape[0]) == self._slot_batch_size
        ):
            self._episode_steps = saved_ep_steps.detach().to(device=self.device).clone()
        else:
            self._episode_steps = None

        self._total_episodes = int(state.get("total_episodes", 0))

        saved_pred_rng = state.get("online_predict_stream")
        if isinstance(saved_pred_rng, torch.Tensor):
            current_shape = self._online_predict_stream.get_state().shape
            if saved_pred_rng.shape == current_shape and saved_pred_rng.dtype == torch.uint8:
                self._online_predict_stream.set_state(saved_pred_rng.to(device="cpu", copy=True))
            else:
                # Cross-device resume (cpu <-> cuda): reseed deterministically.
                seed = int(self.config["training"]["seed"])
                rank = int(getattr(self, "rank", 0))
                reseed = (
                    seed + ONLINE_PREDICT_SEED_OFFSET + 104729 * rank + int(self.step)
                ) % (2 ** 63)
                self._online_predict_stream.manual_seed(reseed)

        saved_manip = state.get("prior_manipulator")
        if self.prior_manipulator is not None:
            if isinstance(saved_manip, Mapping):
                saved_stats = saved_manip.get("stats_state")
                if isinstance(saved_stats, Mapping):
                    self._maybe_bind_lazy_context_dim(int(saved_stats.get("context_dim", 0)))
                _restore_manipulator_state(
                    self.prior_manipulator,
                    saved_manip,
                    device=self.device,
                    slot_batch_size=self._slot_batch_size,
                )
        elif saved_manip is not None:
            raise ValueError(
                "Checkpoint contains prior_manipulator state, but current trainer has no prior_manipulator"
            )

        saved_delta = state.get("sync_delta_manipulator")
        if self._sync_delta_manipulator is not None:
            if isinstance(saved_delta, Mapping):
                _restore_manipulator_state(
                    self._sync_delta_manipulator,
                    saved_delta,
                    device=self.device,
                    slot_batch_size=self._slot_batch_size,
                )
            else:
                self._reset_sync_delta_manipulator()

        saved_manip_opt = state.get("prior_manipulator_optimizer")
        if self._manipulator_opt is not None and isinstance(saved_manip_opt, Mapping):
            self._manipulator_opt.load_state_dict(dict(saved_manip_opt))

    # ------------------------------------------------------------------
    # HyperGAN Optional Federated Sync Hooks (mem_state stays island-local!)
    # ------------------------------------------------------------------

    def extract_engine_sync_state(self) -> dict[str, Any] | None:
        """Export portable ``PriorManipulator`` stats for federation (never ``mem_state``).

        In ``sync_prior_stats='merge'`` mode, exports BOTH cumulative ``stats``
        (used by Master replies) and incremental ``delta_stats`` collected since
        the last worker sync (used by Master when merging a worker update so
        multi-round federation never double-counts prior rounds).
        """
        if self.prior_manipulator is None or self._sync_prior_stats == "local":
            return None
        export_fn = getattr(self.prior_manipulator, "export_stats_state", None)
        if not callable(export_fn):
            return None
        payload: dict[str, Any] = {
            "schema_version": _EXTRA_STATE_SCHEMA,
            "manipulator_kind": self._engine_args["prior_manipulator"],
            "stats": portable_state(export_fn()),
        }
        trainable = {
            name: param.detach().to(device="cpu", copy=True)
            for name, param in self.prior_manipulator.named_parameters()
            if param.requires_grad
        }
        if trainable:
            payload["trainable_params"] = trainable
        if self._sync_delta_manipulator is not None:
            delta_export_fn = getattr(self._sync_delta_manipulator, "export_stats_state", None)
            if callable(delta_export_fn):
                payload["delta_stats"] = portable_state(delta_export_fn())
        return payload

    def apply_engine_sync_state(
        self,
        state: dict[str, Any] | None,
        *,
        role: str = "worker",
        weight: float = 1.0,
    ) -> None:
        """Apply/merge federated ``PriorManipulator`` stats according to ``sync_prior_stats``."""
        if state is None or self.prior_manipulator is None:
            return
        if self._sync_prior_stats == "local":
            return
        if not isinstance(state, Mapping):
            raise ValueError(
                f"Engine sync state must be a mapping, got {type(state).__name__}"
            )
        merge_fn = getattr(self.prior_manipulator, "merge_stats_state", None)
        if not callable(merge_fn):
            return

        peer_trainable = state.get("trainable_params")

        if self._sync_prior_stats == "master":
            if role == "master":
                # Master's own stats remain authoritative; ignore incoming worker stats.
                return
            peer_stats = state.get("stats")
            if isinstance(peer_stats, Mapping):
                self._maybe_bind_lazy_context_dim(int(peer_stats.get("context_dim", 0)))
                merge_fn = getattr(self.prior_manipulator, "merge_stats_state", None)
                if callable(merge_fn):
                    merge_fn(state_to_device(dict(peer_stats), self.device), mode="master")
            self._apply_manipulator_trainable_params(peer_trainable, blend_weight=None)
            return

        if self._sync_prior_stats == "merge":
            if role == "master":
                # Merge ONLY the worker's incremental delta since last sync (falling back
                # to cumulative stats if a synthetic caller omits delta_stats) so multi-round
                # federation never double-counts prior observations or RLS precision.
                incoming = state.get("delta_stats")
                if not isinstance(incoming, Mapping):
                    incoming = state.get("stats")
                if isinstance(incoming, Mapping) and _stats_has_updates(incoming):
                    was_untouched = _manipulator_update_count(self.prior_manipulator) == 0
                    self._maybe_bind_lazy_context_dim(int(incoming.get("context_dim", 0)))
                    merge_fn = getattr(self.prior_manipulator, "merge_stats_state", None)
                    if callable(merge_fn):
                        merge_fn(state_to_device(dict(incoming), self.device), mode="merge")
                    self._apply_manipulator_trainable_params(
                        peer_trainable,
                        blend_weight=None if was_untouched else weight,
                    )
            else:
                # Worker adopts Master's cumulative merged snapshot and resets its
                # incremental delta accumulator for the next round.
                master_stats = state.get("stats")
                if isinstance(master_stats, Mapping):
                    self._maybe_bind_lazy_context_dim(int(master_stats.get("context_dim", 0)))
                    merge_fn = getattr(self.prior_manipulator, "merge_stats_state", None)
                    if callable(merge_fn):
                        merge_fn(state_to_device(dict(master_stats), self.device), mode="master")
                self._apply_manipulator_trainable_params(peer_trainable, blend_weight=None)
                self._reset_sync_delta_manipulator()
            return
