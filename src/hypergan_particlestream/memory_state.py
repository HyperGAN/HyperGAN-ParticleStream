"""Functional episode memory state management for batched sequential streams.

Keeps per-slot detached memory state ``mem_state[B, ...]`` in Python across
training steps without mutating module buffers or leaking autograd graphs
between steps. Supports both packed ``Tensor[B, state_dim]`` (default in
``particlestream`` and directly compatible with HyperGAN previews/bundles)
and nested ``dict[str, Tensor]`` state containers.
"""
from __future__ import annotations

import inspect
from typing import Any

import torch


def detach_and_clone_state(state: Any) -> Any:
    """Return a detached, independent deep copy of a memory state container."""
    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        return state.detach().clone()
    if isinstance(state, dict):
        return {k: detach_and_clone_state(v) for k, v in state.items()}
    if isinstance(state, tuple):
        return tuple(detach_and_clone_state(v) for v in state)
    if isinstance(state, list):
        return [detach_and_clone_state(v) for v in state]
    return state


def state_to_device(state: Any, device: torch.device | str) -> Any:
    """Move all tensors inside a detached memory state container to ``device``."""
    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        return state.detach().to(device=device)
    if isinstance(state, dict):
        return {k: state_to_device(v, device) for k, v in state.items()}
    if isinstance(state, tuple):
        return tuple(state_to_device(v, device) for v in state)
    if isinstance(state, list):
        return [state_to_device(v, device) for v in state]
    return state


def portable_state(state: Any) -> Any:
    """Convert tensors in a state container to detached CPU clones for checkpoints."""
    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        return state.detach().to(device="cpu", copy=True)
    if isinstance(state, dict):
        return {k: portable_state(v) for k, v in state.items()}
    if isinstance(state, tuple):
        return tuple(portable_state(v) for v in state)
    if isinstance(state, list):
        return [portable_state(v) for v in state]
    return state


def state_batch_size(state: Any) -> int | None:
    """Inspect the leading batch dimension ``B`` of a memory state container."""
    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        return int(state.shape[0]) if state.ndim >= 1 else None
    if isinstance(state, dict):
        for val in state.values():
            size = state_batch_size(val)
            if size is not None:
                return size
        return None
    if isinstance(state, (tuple, list)):
        for val in state:
            size = state_batch_size(val)
            if size is not None:
                return size
        return None
    return None


def _normalize_reset_mask(raw: Any, batch_size: int, device: torch.device) -> torch.Tensor:
    if isinstance(raw, torch.Tensor):
        if raw.ndim == 2 and raw.shape == (batch_size, 1):
            mask = raw.detach().reshape(batch_size)
        elif raw.ndim == 1 and int(raw.shape[0]) == batch_size:
            mask = raw.detach()
        else:
            raise ValueError(
                f"episode_reset tensor must have shape ({batch_size},) or ({batch_size}, 1), "
                f"got {tuple(raw.shape)}"
            )
        return mask.to(device=device, dtype=torch.bool).clone()
    if isinstance(raw, (list, tuple)):
        if len(raw) != batch_size:
            raise ValueError(
                f"episode_reset sequence must have length {batch_size}, got {len(raw)}"
            )
        return torch.tensor([bool(item) for item in raw], dtype=torch.bool, device=device)
    raise ValueError(
        f"episode_reset must be a 1D tensor or sequence of length {batch_size}, "
        f"got {type(raw).__name__}"
    )


def _normalize_episode_ids(raw: Any, batch_size: int) -> torch.Tensor | list[Any]:
    if isinstance(raw, torch.Tensor):
        if raw.ndim == 2 and raw.shape == (batch_size, 1):
            return raw.detach().to(device="cpu", copy=True).reshape(batch_size)
        if raw.ndim == 1 and int(raw.shape[0]) == batch_size:
            return raw.detach().to(device="cpu", copy=True)
        raise ValueError(
            f"episode_id tensor must have shape ({batch_size},) or ({batch_size}, 1), "
            f"got {tuple(raw.shape)}"
        )
    if isinstance(raw, (list, tuple)):
        if len(raw) != batch_size:
            raise ValueError(
                f"episode_id sequence must have length {batch_size}, got {len(raw)}"
            )
        return list(raw)
    raise ValueError(
        f"episode_id must be a 1D tensor or sequence of length {batch_size}, "
        f"got {type(raw).__name__}"
    )


def detect_episode_reset(
    batch: dict[str, Any],
    prev_episode_ids: torch.Tensor | list[Any] | None,
    *,
    batch_size: int,
    device: torch.device,
    reset_key: str = "episode_reset",
    episode_id_key: str = "episode_id",
) -> tuple[torch.Tensor, torch.Tensor | list[Any] | None]:
    """Detect per-slot episode resets ``BoolTensor[B]`` from ``batch``.

    Priority:
    1. Explicit ``batch[reset_key]`` boolean/int mask if present.
    2. Slot-wise transitions in ``batch[episode_id_key]`` compared against
       ``prev_episode_ids`` (first step marks all slots as reset).
    3. All-False ``BoolTensor[B]`` if neither key is present.
    """
    next_ids = prev_episode_ids
    has_ids = episode_id_key in batch and batch[episode_id_key] is not None
    if has_ids:
        curr_ids = _normalize_episode_ids(batch[episode_id_key], batch_size)
        next_ids = curr_ids
    else:
        curr_ids = None

    if reset_key in batch and batch[reset_key] is not None:
        return _normalize_reset_mask(batch[reset_key], batch_size, device), next_ids

    if curr_ids is not None:
        if prev_episode_ids is None or len(prev_episode_ids) != batch_size:
            return torch.ones(batch_size, dtype=torch.bool, device=device), next_ids
        if isinstance(curr_ids, torch.Tensor) and isinstance(prev_episode_ids, torch.Tensor):
            changed = (curr_ids != prev_episode_ids).to(device=device, dtype=torch.bool)
            return changed, next_ids
        prev_list = prev_episode_ids.tolist() if isinstance(prev_episode_ids, torch.Tensor) else list(prev_episode_ids)
        curr_list = curr_ids.tolist() if isinstance(curr_ids, torch.Tensor) else list(curr_ids)
        changed = torch.tensor(
            [bool(c != p) for c, p in zip(curr_list, prev_list)],
            dtype=torch.bool,
            device=device,
        )
        return changed, next_ids

    return torch.zeros(batch_size, dtype=torch.bool, device=device), next_ids


def _call_initial_state(
    memory_module: Any,
    batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Any:
    init_fn = getattr(memory_module, "initial_state", None)
    if not callable(init_fn):
        raise ValueError(
            f"Memory component {type(memory_module).__name__} must implement "
            "initial_state(batch_size, *, device=..., dtype=...)"
        )
    sig = inspect.signature(init_fn)
    params = sig.parameters
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {}
    if has_var_kw or "device" in params:
        kwargs["device"] = device
    if has_var_kw or "dtype" in params:
        kwargs["dtype"] = dtype
    state = init_fn(batch_size, **kwargs)
    return detach_and_clone_state(state_to_device(state, device))


def _where_reset(current: Any, fresh: Any, reset_mask: torch.Tensor) -> Any:
    if isinstance(current, torch.Tensor) and isinstance(fresh, torch.Tensor):
        if current.ndim == 0:
            return fresh.clone() if bool(reset_mask.any().item()) else current.clone()
        view_shape = (int(reset_mask.shape[0]),) + (1,) * (current.ndim - 1)
        mask = reset_mask.to(device=current.device).view(view_shape)
        return torch.where(mask, fresh.to(device=current.device, dtype=current.dtype), current)
    if isinstance(current, dict) and isinstance(fresh, dict):
        return {k: _where_reset(current[k], fresh[k], reset_mask) for k in current}
    if isinstance(current, (tuple, list)) and isinstance(fresh, (tuple, list)):
        return type(current)(_where_reset(c, f, reset_mask) for c, f in zip(current, fresh))
    return current


def prepare_mem_state(
    memory_module: Any,
    mem_state: Any,
    episode_reset: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Any:
    """Initialize or selectively reset ``mem_state`` for slots where ``episode_reset`` is True."""
    if mem_state is None or state_batch_size(mem_state) != batch_size:
        return _call_initial_state(memory_module, batch_size, device=device, dtype=dtype)
    state = state_to_device(mem_state, device)
    if bool(episode_reset.any().item()):
        reset_fn = getattr(memory_module, "reset_slots", None)
        if callable(reset_fn):
            state = reset_fn(state, episode_reset)
        else:
            fresh = _call_initial_state(memory_module, batch_size, device=device, dtype=dtype)
            state = _where_reset(state, fresh, episode_reset)
    return detach_and_clone_state(state)


def extract_memory_output(raw_output: Any) -> tuple[torch.Tensor | None, Any]:
    """Extract ``(context, detached_next_mem_state)`` from a functional memory forward output."""
    if isinstance(raw_output, (tuple, list)) and len(raw_output) == 2:
        context, next_state = raw_output
        return (
            context if isinstance(context, torch.Tensor) else None,
            detach_and_clone_state(next_state),
        )
    if isinstance(raw_output, dict):
        context = raw_output.get("context", raw_output.get("stream_context"))
        if "next_mem_state" in raw_output:
            next_state = raw_output["next_mem_state"]
        elif "mem_state" in raw_output:
            next_state = raw_output["mem_state"]
        else:
            raise ValueError(
                "Memory component dict output must contain 'next_mem_state' or 'mem_state'"
            )
        return (
            context if isinstance(context, torch.Tensor) else None,
            detach_and_clone_state(next_state),
        )
    raise ValueError(
        "Memory component must return a 2-tuple (context, next_mem_state) or dict with "
        f"'next_mem_state'/'mem_state', got {type(raw_output).__name__}"
    )
