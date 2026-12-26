"""Torch-free HyperGAN Engine plugin entry point for ParticleStream."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .config import (
    extract_engine_args,
    resolve_stream_defaults,
    validate_stream_engine_args,
)

STREAM_METRIC_DEFINITIONS: dict[str, dict[str, Any]] = {
    "stream/reset_fraction": {
        "label": "Episode reset fraction",
        "unit": "fraction",
        "panel": "Stream",
        "direction": "none",
        "description": "Fraction of concurrent episode slots starting a new episode on this step.",
    },
    "stream/mean_episode_step": {
        "label": "Mean episode step",
        "unit": "steps",
        "panel": "Stream",
        "direction": "none",
        "description": "Mean step index across concurrent episode slots.",
    },
    "stream/total_episodes": {
        "label": "Total episodes started",
        "unit": "episodes",
        "panel": "Stream",
        "direction": "none",
        "description": "Cumulative episode starts observed across all concurrent slots.",
    },
}

MANIPULATOR_METRIC_DEFINITIONS: dict[str, dict[str, Any]] = {
    "stream/prior_manipulation": {
        "label": "Prior manipulation loss",
        "unit": "loss",
        "panel": "Stream",
        "direction": "min",
        "description": "Weighted prior manipulator objective (reconstruction / GAIL modulation).",
    },
    "stream/feature_count": {
        "label": "Feature prototype count",
        "unit": "count",
        "panel": "Stream",
        "direction": "none",
        "description": "Number of online feature prototypes allocated by the prior manipulator.",
    },
    "stream/context_count": {
        "label": "Context bucket count",
        "unit": "count",
        "panel": "Stream",
        "direction": "none",
        "description": "Number of observed context buckets stored by the prior manipulator.",
    },
}

CONTRACTION_METRIC_DEFINITIONS: dict[str, dict[str, Any]] = {
    "stream/mean_hit": {
        "label": "RFF memory mean hit",
        "unit": "fraction",
        "panel": "Stream",
        "direction": "none",
        "description": "Mean multi-scale RFF Delta-Rule memory hit score.",
    },
    "stream/copy_weight": {
        "label": "Copy-gate recall weight",
        "unit": "fraction",
        "panel": "Stream",
        "direction": "none",
        "description": "Mean total stick-breaking copy-gate recall blend weight.",
    },
    "stream/thermostat_p_drop": {
        "label": "Dirac thermostat drop prob",
        "unit": "fraction",
        "panel": "Stream",
        "direction": "none",
        "description": "Self-regulating Dirac thermostat memory drop probability during training.",
    },
    "stream/self_feed_steps": {
        "label": "Self-feed contraction steps",
        "unit": "steps",
        "panel": "Stream",
        "direction": "none",
        "description": "Cumulative steps where causal self-feeding rollout contraction activated.",
    },
}

ONLINE_METRIC_DEFINITIONS: dict[str, dict[str, Any]] = {
    "online/mse": {
        "label": "Online pre-update MSE",
        "unit": "mse",
        "panel": "Online",
        "direction": "min",
        "description": "Detached pre-update prediction MSE measured before training on the arriving target.",
    },
    "online/l1": {
        "label": "Online pre-update L1",
        "unit": "l1",
        "panel": "Online",
        "direction": "min",
        "description": "Detached pre-update prediction L1 error measured before training on the arriving target.",
    },
    "online/reset_fraction": {
        "label": "Online reset fraction",
        "unit": "fraction",
        "panel": "Online",
        "direction": "none",
        "description": "Fraction of concurrent slots reset before the pre-update online prediction.",
    },
}


class StreamEngine:
    """HyperGAN ``Engine`` plugin implementing ParticleStream sequential & online training.

    Importing this module and calling ``resolve_defaults``, ``validate_engine_args``,
    and ``metric_definitions`` is strictly Torch-free so ``hypergan validate`` and
    CLI config resolution never import PyTorch.
    """

    name: str = "particlestream"

    def resolve_defaults(self, preset: str | None = None) -> dict[str, Any]:
        """Resolve ``defaults = 'particlestream[:<preset>]'`` without importing Torch."""
        return resolve_stream_defaults(preset)

    def validate_engine_args(
        self,
        args: dict[str, Any],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate and normalize ``[engine.args]`` without importing Torch."""
        return validate_stream_engine_args(args, config)

    def metric_definitions(self, config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """Declare stream and online scalar metrics for HyperGAN Observatory."""
        defs: dict[str, dict[str, Any]] = {
            key: dict(spec) for key, spec in STREAM_METRIC_DEFINITIONS.items()
        }
        try:
            args = extract_engine_args(config)
        except Exception:
            args = {}
        manip_kind = args.get("prior_manipulator", "none")
        if manip_kind == "vector_causal_contraction":
            defs["stream/prior_manipulation"] = dict(
                MANIPULATOR_METRIC_DEFINITIONS["stream/prior_manipulation"]
            )
            for key, spec in CONTRACTION_METRIC_DEFINITIONS.items():
                defs[key] = dict(spec)
        elif manip_kind != "none":
            for key, spec in MANIPULATOR_METRIC_DEFINITIONS.items():
                defs[key] = dict(spec)
        if args.get("online_predict", False):
            for key, spec in ONLINE_METRIC_DEFINITIONS.items():
                defs[key] = dict(spec)
        return defs

    def create_trainer(self, config: dict[str, Any]) -> Any:
        """Construct a single-process ``StreamTrainer`` for ``SingleProcessExecution``."""
        from .trainer import StreamTrainer

        return StreamTrainer(config)

    def create_replicated_trainer(
        self,
        config: dict[str, Any],
        *,
        world_size: int,
        accumulation_steps: int,
        execution: dict[str, Any],
    ) -> Any:
        """Construct a synchronized ``ReplicatedStreamTrainer`` for ``replicated_worker``."""
        from .replicated import ReplicatedStreamTrainer

        return ReplicatedStreamTrainer(
            config,
            world_size=world_size,
            accumulation_steps=accumulation_steps,
            execution=execution,
        )
