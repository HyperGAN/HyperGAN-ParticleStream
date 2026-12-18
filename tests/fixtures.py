"""Deterministic sequential episode fixtures for hypergan-particlestream tests."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from particlestream.functional_memory import (
    FunctionalCausalStateMemory,
    FunctionalFastWeightMemory,
)


class SequentialEpisodeData:
    """Deterministic multi-slot episode stream emitter with staggered resets.

    Supports ``B >= 1``, checkpoint ``state_dict`` / ``load_state_dict``,
    federated ``reset_sampler()``, and optional ``rank`` / ``world_size`` sharding.
    """

    def __init__(
        self,
        obs_dim: int = 8,
        target_dim: int = 4,
        slot_lengths: tuple[int, ...] = (3, 5, 2, 4),
        emit_reset: bool = True,
        emit_episode_id: bool = True,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.target_dim = int(target_dim)
        self.slot_lengths = tuple(int(x) for x in slot_lengths)
        self.emit_reset = bool(emit_reset)
        self.emit_episode_id = bool(emit_episode_id)
        self._step_in_slot: list[int] | None = None
        self._episode_ids: list[int] | None = None
        self._next_episode_id: int = 1
        self._calls: int = 0

    def _ensure_slots(self, count: int) -> None:
        if self._step_in_slot is None or len(self._step_in_slot) != count:
            self._step_in_slot = [0] * count
            self._episode_ids = [self._next_episode_id + i for i in range(count)]
            self._next_episode_id += count

    def reset_sampler(self) -> None:
        self._step_in_slot = None
        self._episode_ids = None
        self._next_episode_id = 1
        self._calls = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "step_in_slot": None if self._step_in_slot is None else list(self._step_in_slot),
            "episode_ids": None if self._episode_ids is None else list(self._episode_ids),
            "next_episode_id": int(self._next_episode_id),
            "calls": int(self._calls),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._step_in_slot = None if state["step_in_slot"] is None else list(state["step_in_slot"])
        self._episode_ids = None if state["episode_ids"] is None else list(state["episode_ids"])
        self._next_episode_id = int(state["next_episode_id"])
        self._calls = int(state["calls"])

    def resume_identity(self) -> dict[str, Any]:
        return {
            "kind": "sequential_episode_data_v1",
            "obs_dim": self.obs_dim,
            "target_dim": self.target_dim,
            "slot_lengths": list(self.slot_lengths),
            "emit_reset": self.emit_reset,
            "emit_episode_id": self.emit_episode_id,
        }

    def __call__(
        self,
        batch_size: int,
        *,
        generator: torch.Generator,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, torch.Tensor]:
        if rank is not None and world_size is not None and world_size > 1:
            local_b = batch_size // world_size
            slot_offset = rank * local_b
        else:
            local_b = batch_size
            slot_offset = 0

        self._ensure_slots(local_b)
        assert self._step_in_slot is not None and self._episode_ids is not None

        resets: list[bool] = []
        ep_ids: list[int] = []
        ep_steps: list[int] = []
        for i in range(local_b):
            slot_len = self.slot_lengths[(slot_offset + i) % len(self.slot_lengths)]
            step_idx = self._step_in_slot[i]
            is_reset = step_idx == 0
            resets.append(is_reset)
            ep_ids.append(self._episode_ids[i])
            ep_steps.append(step_idx)
            next_step = step_idx + 1
            if next_step >= slot_len:
                self._step_in_slot[i] = 0
                self._episode_ids[i] = self._next_episode_id
                self._next_episode_id += 1
            else:
                self._step_in_slot[i] = next_step

        self._calls += 1
        # Deterministic episode-dependent features so rank shards are distinct.
        ep_t = torch.tensor(ep_ids, dtype=torch.float32).unsqueeze(1)
        st_t = torch.tensor(ep_steps, dtype=torch.float32).unsqueeze(1)
        noise_obs = 0.05 * torch.randn((local_b, self.obs_dim), generator=generator)
        obs = torch.sin(0.3 * ep_t + 0.5 * st_t + torch.arange(self.obs_dim, dtype=torch.float32)) + noise_obs
        target_base = obs[:, : self.target_dim] if self.obs_dim >= self.target_dim else torch.nn.functional.pad(obs, (0, self.target_dim - self.obs_dim))
        real = 0.7 * target_base + 0.1 * torch.cos(0.4 * st_t) + 0.02 * torch.randn((local_b, self.target_dim), generator=generator)

        out: dict[str, torch.Tensor] = {
            "obs": obs.to(torch.float32),
            "real": real.to(torch.float32),
            "episode_step": torch.tensor(ep_steps, dtype=torch.long),
        }
        if self.emit_reset:
            out["episode_reset"] = torch.tensor(resets, dtype=torch.bool)
        if self.emit_episode_id:
            out["episode_id"] = torch.tensor(ep_ids, dtype=torch.long)
        return out


class StreamMemoryBridge(nn.Module):
    """ComponentGraph-compatible wrapper around ``FunctionalCausalStateMemory`` / ``FunctionalFastWeightMemory``.

    Reads optional ``batch.get("mem_state")`` and ``batch.get("episode_reset")``
    with auto zero-init fallback so training, step-0/mid-run previews,
    ``save_bundle``, and ``metric_evaluation_worker`` all work cleanly.
    """

    def __init__(
        self,
        obs_dim: int = 8,
        context_dim: int = 8,
        kind: str = "causal_state",
        return_dict: bool = False,
        decay: float = 0.90,
        write_lr: float = 0.35,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.context_dim = int(context_dim)
        self.return_dict = bool(return_dict)
        if kind == "causal_state":
            self.memory: nn.Module = FunctionalCausalStateMemory(
                obs_dim=self.obs_dim,
                context_dim=self.context_dim,
                decay=decay,
                write_lr=write_lr,
            )
        elif kind == "fast_weight":
            self.memory = FunctionalFastWeightMemory(
                obs_dim=self.obs_dim,
                context_dim=self.context_dim,
                decay=decay,
                write_lr=write_lr,
            )
        else:
            raise ValueError(f"Unknown memory kind: {kind!r}")
        self.state_dim = int(self.memory.state_dim)

    def initial_state(self, batch_size: int, *, device=None, dtype=None):
        return self.memory.initial_state(batch_size, device=device, dtype=dtype)

    def reset_slots(self, mem_state, episode_reset):
        return self.memory.reset_slots(mem_state, episode_reset)

    def forward(self, obs: torch.Tensor, batch: dict[str, Any] | None = None):
        mem_state = batch.get("mem_state") if isinstance(batch, dict) else None
        episode_reset = batch.get("episode_reset") if isinstance(batch, dict) else None
        context, next_state = self.memory(obs, mem_state=mem_state, episode_reset=episode_reset)
        if self.return_dict:
            return {"context": context, "next_mem_state": next_state}
        return context, next_state


class StreamConditionedGenerator(nn.Module):
    """Simple MLP generator conditioned on ``latent``, ``obs``, and optional ``stream_context``."""

    def __init__(
        self,
        z_dim: int = 6,
        obs_dim: int = 8,
        context_dim: int = 0,
        target_dim: int = 4,
        hidden: int = 32,
    ) -> None:
        super().__init__()
        in_dim = int(z_dim) + int(obs_dim) + int(context_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, target_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        obs: torch.Tensor,
        stream_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        parts = [x, obs]
        if stream_context is not None:
            parts.append(stream_context)
        return self.net(torch.cat(parts, dim=-1))


class StreamConditionedCritic(nn.Module):
    """Simple zero-norm MLP critic scoring ``candidate`` given ``obs`` and optional ``stream_context``."""

    def __init__(
        self,
        target_dim: int = 4,
        obs_dim: int = 8,
        context_dim: int = 0,
        hidden: int = 32,
    ) -> None:
        super().__init__()
        in_dim = int(target_dim) + int(obs_dim) + int(context_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        obs: torch.Tensor,
        stream_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        parts = [x, obs]
        if stream_context is not None:
            parts.append(stream_context)
        return self.net(torch.cat(parts, dim=-1))


class PreviewOverlayComponent(nn.Module):
    """Non-trainable visualization overlay emitting a different shape than the adversarial target."""

    def __init__(self, in_dim: int = 4, out_dim: int = 12) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)

    def forward(self, generated: torch.Tensor) -> torch.Tensor:
        repeats = (self.out_dim + self.in_dim - 1) // self.in_dim
        return generated.repeat(1, repeats)[:, : self.out_dim]


def make_stream_config(
    *,
    defaults: str = "particlegan:unified_v20",
    batch_size: int = 4,
    steps: int = 6,
    seed: int = 42,
    z_dim: int = 6,
    num_particles: int = 16,
    obs_dim: int = 8,
    target_dim: int = 4,
    context_dim: int = 8,
    use_memory: bool = True,
    memory_kind: str = "causal_state",
    memory_return_dict: bool = False,
    direct_memory_bindings: bool = False,
    emit_reset: bool = True,
    emit_episode_id: bool = True,
    sampling_count: int | None = None,
    engine_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a resolved HyperGAN config dict targeting the ``particlestream`` engine."""
    from hypergan.config import resolve_config

    mem_ctx_dim = context_dim if use_memory else 0
    gen_inputs: dict[str, str] = {"x": "latent", "obs": "batch.obs"}
    disc_inputs: dict[str, str] = {"x": "candidate", "obs": "batch.obs"}
    components: dict[str, Any] = {}

    if use_memory:
        if direct_memory_bindings:
            components["memory"] = {
                "factory": "particlestream.functional_memory:FunctionalCausalStateMemory",
                "args": {"obs_dim": obs_dim, "context_dim": context_dim},
                "inputs": {
                    "obs": "batch.obs",
                    "mem_state": "batch.mem_state",
                    "episode_reset": "batch.episode_reset",
                },
                "trainable": True,
            }
            ctx_path = "components.memory.0"
        else:
            components["memory"] = {
                "factory": "tests.fixtures:StreamMemoryBridge",
                "args": {
                    "obs_dim": obs_dim,
                    "context_dim": context_dim,
                    "kind": memory_kind,
                    "return_dict": memory_return_dict,
                },
                "inputs": {"obs": "batch.obs", "batch": "batch"},
                "trainable": True,
            }
            ctx_path = "components.memory.context" if memory_return_dict else "components.memory.0"
        gen_inputs["stream_context"] = ctx_path
        disc_inputs["stream_context"] = ctx_path

    components["generator"] = {
        "factory": "tests.fixtures:StreamConditionedGenerator",
        "args": {
            "z_dim": z_dim,
            "obs_dim": obs_dim,
            "context_dim": mem_ctx_dim,
            "target_dim": target_dim,
        },
        "inputs": gen_inputs,
        "trainable": True,
    }
    components["discriminator"] = {
        "factory": "tests.fixtures:StreamConditionedCritic",
        "args": {
            "target_dim": target_dim,
            "obs_dim": obs_dim,
            "context_dim": mem_ctx_dim,
        },
        "inputs": disc_inputs,
        "trainable": True,
    }

    e_args = dict(engine_args or {})
    if use_memory and "memory_component" not in e_args:
        e_args["memory_component"] = "memory"

    raw: dict[str, Any] = {
        "defaults": defaults,
        "name": "test/particlestream",
        "data": {
            "factory": "tests.fixtures:SequentialEpisodeData",
            "args": {
                "obs_dim": obs_dim,
                "target_dim": target_dim,
                "emit_reset": emit_reset,
                "emit_episode_id": emit_episode_id,
            },
        },
        "components": components,
        "prior": {
            "kind": "particles",
            "args": {"num_particles": num_particles, "z_dim": z_dim},
        },
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "seed": seed,
            "device": "cpu",
            "ema": 0.9,
        },
        "sampling": {"count": sampling_count if sampling_count is not None else max(2, batch_size), "seed": 77},
        "engine": {"name": "particlestream", "args": e_args},
    }
    return resolve_config(raw)
