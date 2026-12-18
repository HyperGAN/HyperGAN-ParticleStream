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
        VectorFeatureConditionalPrior,
        VectorGAILConditionalPrior,
    )

    cls_map = {
        "vector_feature": VectorFeatureConditionalPrior,
        "vector_gail": VectorGAILConditionalPrior,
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
    # GAIL recipe to vector_feature cleanly drops GAIL-only recipe defaults,
    # while explicit user overrides in prior_manipulator_args remain strictly checked.
    kwargs = _filter_kwargs_for_callable(cls.__init__, recipe_kwargs)

    user_kwargs = dict(engine_args.get("prior_manipulator_args") or {})
    kwargs.update(user_kwargs)

    if engine_args.get("reconstruction_weight") is not None:
        kwargs["reconstruction_weight"] = float(engine_args["reconstruction_weight"])
    if engine_args.get("reconstruction_loss") is not None:
        kwargs["reconstruction_loss"] = str(engine_args["reconstruction_loss"])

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


def _serialize_manipulator_state(manipulator: Any) -> dict[str, Any]:
    """Capture full portable state of a ``PriorManipulator`` for bit-exact resume."""
    payload: dict[str, Any] = {
        "class": f"{type(manipulator).__module__}.{type(manipulator).__qualname__}",
        "state_dict": portable_state(dict(manipulator.state_dict())),
    }
    export_fn = getattr(manipulator, "export_stats_state", None)
    if callable(export_fn):
        payload["stats_state"] = portable_state(export_fn())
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
        return

    # Fallback if only stats_state is present.
    stats_state = saved.get("stats_state")
    if isinstance(stats_state, Mapping):
        merge_fn = getattr(manipulator, "merge_stats_state", None)
        if callable(merge_fn):
            merge_fn(state_to_device(dict(stats_state), device), mode="master")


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
        self.prior_manipulator, self.manipulated_prior = build_prior_manipulator(
            self._engine_args, self.prior, self.graph, self.device
        )
        self._sync_delta_manipulator: Any | None = None
        self._reset_sync_delta_manipulator()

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
        self._sync_delta_manipulator = shadow

    def _maybe_bind_lazy_context_dim(self, incoming_context_dim: int) -> None:
        """Lazily bind ``context_dim`` on an untouched manipulator before its first observation."""
        if (
            self.prior_manipulator is not None
            and not self._explicit_context_dim
            and getattr(self.prior_manipulator, "context_dim", 0) == 0
            and int(incoming_context_dim) > 0
            and int(getattr(self.prior_manipulator, "assignment_updates", torch.zeros(())).item()) == 0
        ):
            self._resolved_context_dim_override = int(incoming_context_dim)
            self.prior_manipulator, self.manipulated_prior = build_prior_manipulator(
                self._engine_args,
                self.prior,
                self.graph,
                self.device,
                context_dim_override=self._resolved_context_dim_override,
            )
            self._reset_sync_delta_manipulator()

    def _commit_prior_observations(
        self,
        contexts: torch.Tensor,
        features: torch.Tensor,
    ) -> None:
        """Commit observations to both live manipulator and incremental federation delta tracker."""
        if self.prior_manipulator is None:
            return
        self.prior_manipulator.commit_observations(contexts, features)
        if self._sync_delta_manipulator is not None:
            self._sync_delta_manipulator.commit_observations(contexts, features)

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
        del weight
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
            return

        if self._sync_prior_stats == "merge":
            if role == "master":
                # Merge ONLY the worker's incremental delta since last sync (falling back
                # to cumulative stats if a synthetic caller omits delta_stats) so multi-round
                # federation never double-counts prior observations or RLS precision.
                incoming = state.get("delta_stats")
                if not isinstance(incoming, Mapping):
                    incoming = state.get("stats")
                if isinstance(incoming, Mapping) and (
                    int(incoming.get("assignment_updates", 0)) > 0
                    or int(incoming.get("feature_count", 0)) > 0
                ):
                    self._maybe_bind_lazy_context_dim(int(incoming.get("context_dim", 0)))
                    merge_fn = getattr(self.prior_manipulator, "merge_stats_state", None)
                    if callable(merge_fn):
                        merge_fn(state_to_device(dict(incoming), self.device), mode="merge")
            else:
                # Worker adopts Master's cumulative merged snapshot and resets its
                # incremental delta accumulator for the next round.
                master_stats = state.get("stats")
                if isinstance(master_stats, Mapping):
                    self._maybe_bind_lazy_context_dim(int(master_stats.get("context_dim", 0)))
                    merge_fn = getattr(self.prior_manipulator, "merge_stats_state", None)
                    if callable(merge_fn):
                        merge_fn(state_to_device(dict(master_stats), self.device), mode="master")
                self._reset_sync_delta_manipulator()
            return
