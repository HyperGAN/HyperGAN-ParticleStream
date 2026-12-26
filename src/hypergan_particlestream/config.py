"""Torch-free configuration resolution and validation for the ParticleStream engine."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import functools
import importlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any

VALID_SYNC_PRIOR_STATS: tuple[str, ...] = ("merge", "master", "local")
VALID_RECONSTRUCTION_LOSSES: tuple[str, ...] = ("mse", "l1", "binary_cross_entropy", "none")
PRIOR_MANIPULATOR_ALIASES: dict[str, str] = {
    "none": "none",
    "feature": "vector_feature",
    "vector_feature": "vector_feature",
    "gail": "vector_gail",
    "vector_gail": "vector_gail",
    "causal_contraction": "vector_causal_contraction",
    "vector_causal_contraction": "vector_causal_contraction",
}

ALLOWED_ENGINE_ARGS: frozenset[str] = frozenset({
    "stream_recipe",
    "prior_manipulator",
    "prior_manipulator_args",
    "memory_component",
    "mem_state_key",
    "episode_reset_key",
    "episode_id_key",
    "target_key",
    "context_key",
    "online_predict",
    "online_predict_use_ema",
    "sync_prior_stats",
    "all_gather_prior_stats",
    "reconstruction_weight",
    "reconstruction_loss",
})


def _load_particlestream_recipes_module() -> Any:
    """Load ``particlestream/recipes.py`` without importing Torch or ``particlestream.__init__``."""
    existing = sys.modules.get("particlestream.recipes")
    if existing is not None:
        return existing
    cached = sys.modules.get("_hypergan_particlestream_recipes")
    if cached is not None:
        return cached
    pkg_spec = importlib.util.find_spec("particlestream")
    if pkg_spec is None or not pkg_spec.submodule_search_locations:
        raise ValueError(
            "The 'particlestream' engine requires the 'particlestream' package to be installed"
        )
    recipe_path = Path(pkg_spec.submodule_search_locations[0]) / "recipes.py"
    if not recipe_path.is_file():
        raise ValueError(
            f"Installed 'particlestream' package at {pkg_spec.submodule_search_locations[0]} "
            "does not provide Torch-free 'recipes.py'"
        )
    mod_name = "_hypergan_particlestream_recipes"
    spec = importlib.util.spec_from_file_location(mod_name, recipe_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Unable to load particlestream recipes module from {recipe_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return module


def list_stream_recipes_torch_free() -> tuple[str, ...]:
    """Return all available ParticleStream recipe preset names without importing Torch."""
    mod = _load_particlestream_recipes_module()
    return tuple(mod.list_stream_recipes())


def default_stream_recipe_name() -> str:
    """Return the default ParticleStream recipe preset name without importing Torch."""
    mod = _load_particlestream_recipes_module()
    return str(getattr(mod, "DEFAULT_STREAM_RECIPE", "stateful_unified_v22"))


@functools.cache
def _cached_stream_recipe_fields(preset: str | None) -> dict[str, Any]:
    mod = _load_particlestream_recipes_module()
    raw = mod.get_stream_recipe_fields() if preset is None else mod.get_stream_recipe_fields(preset)
    return dict(raw)


def get_stream_recipe_fields_torch_free(preset: str | None = None) -> dict[str, Any]:
    """Read a ParticleStream recipe preset's fields without importing Torch."""
    return deepcopy(_cached_stream_recipe_fields(preset))


def _check_finite_json(value: Any, location: str) -> None:
    if value is None or type(value) in (bool, int, str):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{location} must be finite, got {value!r}")
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _check_finite_json(item, f"{location}[{idx}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{location} keys must be strings, got {type(key).__name__}")
            _check_finite_json(item, f"{location}.{key}")
        return
    raise ValueError(
        f"{location} must be JSON-serializable (primitives, lists, dicts), got {type(value).__name__}"
    )


def _normalize_prior_manipulator(raw: Any, location: str) -> str:
    if raw is None:
        return "none"
    if not isinstance(raw, str):
        raise ValueError(f"{location} must be a string or null, got {type(raw).__name__}")
    key = raw.strip().lower()
    if key not in PRIOR_MANIPULATOR_ALIASES:
        allowed = ", ".join(sorted(PRIOR_MANIPULATOR_ALIASES))
        raise ValueError(f"{location} must be one of ({allowed}), got {raw!r}")
    return PRIOR_MANIPULATOR_ALIASES[key]


def _require_nonempty_str(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location} must be a non-empty string")
    return value.strip()


def _require_bool(value: Any, location: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{location} must be a boolean, got {type(value).__name__}")
    return value


def resolve_stream_defaults(preset: str | None = None) -> dict[str, Any]:
    """Resolve ``defaults = 'particlestream[:<preset>]'`` strictly without importing Torch.

    Returns a nested dict compatible with ``hypergan.engine.Engine.resolve_defaults``
    containing the underlying ParticleGAN recipe + scalar defaults as well as the
    default ``engine`` block for ``particlestream``.
    """
    from hypergan.particlegan_integration import (
        PARTICLEGAN_DEFAULT_FIELDS,
        particlegan_recipe_fields,
    )

    fields = get_stream_recipe_fields_torch_free(preset)
    recipe_name = str(fields.get("name") or preset or default_stream_recipe_name())
    base_recipe = fields.get("base_recipe") or None
    pg_overrides = dict(fields.get("particlegan_overrides") or {})

    pg_fields = dict(
        particlegan_recipe_fields() if base_recipe is None else particlegan_recipe_fields(base_recipe)
    )
    for k, v in pg_overrides.items():
        pg_fields[k] = list(v) if isinstance(v, tuple) else deepcopy(v)
    if pg_fields.get("prior_betas") is None and "betas" in pg_fields:
        pg_fields["prior_betas"] = deepcopy(pg_fields["betas"])

    resolved: dict[str, Any] = {"recipe": pg_fields}
    for (section, key), pg_field in PARTICLEGAN_DEFAULT_FIELDS.items():
        if pg_field in pg_fields:
            val = pg_fields[pg_field]
            resolved.setdefault(section, {})[key] = list(val) if isinstance(val, tuple) else deepcopy(val)
    if pg_fields:
        resolved.setdefault("optimizer", {})["implementation"] = "recipe"

    default_engine_args: dict[str, Any] = {
        "stream_recipe": recipe_name,
        "prior_manipulator": _normalize_prior_manipulator(
            fields.get("prior_manipulator"), "stream_recipe.prior_manipulator"
        ),
        "online_predict": bool(fields.get("online_predict", False)),
        "sync_prior_stats": str(fields.get("sync_prior_stats", "merge")),
        "all_gather_prior_stats": bool(fields.get("all_gather_prior_stats", True)),
    }
    resolved["engine"] = {
        "name": "particlestream",
        "args": default_engine_args,
    }
    return resolved


def validate_stream_engine_args(
    args: Mapping[str, Any] | None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and normalize ``[engine.args]`` strictly without importing Torch."""
    raw = {} if args is None else dict(args)
    if not isinstance(args, Mapping) and args is not None:
        raise ValueError(f"engine.args must be a table/dict, got {type(args).__name__}")

    unknown = sorted(set(raw) - ALLOWED_ENGINE_ARGS)
    if unknown:
        allowed = ", ".join(sorted(ALLOWED_ENGINE_ARGS))
        raise ValueError(
            f"Unknown particlestream engine.args field(s): {', '.join(unknown)}; "
            f"allowed fields: {allowed}"
        )

    _check_finite_json(raw, "engine.args")
    # Also enforce strict JSON round-trip with allow_nan=False.
    json.dumps(raw, allow_nan=False)

    # 1. Optional stream_recipe preset (Torch-free lookup).
    stream_recipe = raw.get("stream_recipe")
    recipe_fields: dict[str, Any] = {}
    if stream_recipe is not None:
        stream_recipe = _require_nonempty_str(stream_recipe, "engine.args.stream_recipe")
        available = list_stream_recipes_torch_free()
        if stream_recipe not in available:
            raise ValueError(
                f"Unknown engine.args.stream_recipe {stream_recipe!r}; "
                f"available recipes: {', '.join(available)}"
            )
        recipe_fields = get_stream_recipe_fields_torch_free(stream_recipe)

    # 2. Prior manipulator selection & overrides.
    if "prior_manipulator" in raw and raw["prior_manipulator"] is not None:
        prior_manipulator = _normalize_prior_manipulator(
            raw["prior_manipulator"], "engine.args.prior_manipulator"
        )
    elif recipe_fields:
        prior_manipulator = _normalize_prior_manipulator(
            recipe_fields.get("prior_manipulator"), "stream_recipe.prior_manipulator"
        )
    else:
        prior_manipulator = "none"

    if prior_manipulator != "none" and isinstance(config, Mapping):
        prior_cfg = config.get("prior")
        if isinstance(prior_cfg, Mapping) and prior_cfg.get("kind") == "gaussian":
            raise ValueError(
                f"engine.args.prior_manipulator={prior_manipulator!r} requires "
                "prior.kind in ('particles', 'mog'), got 'gaussian'"
            )

    prior_manipulator_args = raw.get("prior_manipulator_args", {})
    if prior_manipulator_args is None:
        prior_manipulator_args = {}
    if not isinstance(prior_manipulator_args, dict):
        raise ValueError("engine.args.prior_manipulator_args must be a table/dict")
    prior_manipulator_args = deepcopy(prior_manipulator_args)
    _check_finite_json(prior_manipulator_args, "engine.args.prior_manipulator_args")

    reconstruction_weight = raw.get("reconstruction_weight")
    if reconstruction_weight is not None:
        if (
            type(reconstruction_weight) not in (int, float)
            or not math.isfinite(reconstruction_weight)
            or reconstruction_weight < 0
        ):
            raise ValueError(
                "engine.args.reconstruction_weight must be a finite nonnegative number"
            )
        reconstruction_weight = float(reconstruction_weight)

    reconstruction_loss = raw.get("reconstruction_loss")
    if reconstruction_loss is not None:
        if not isinstance(reconstruction_loss, str) or reconstruction_loss not in VALID_RECONSTRUCTION_LOSSES:
            allowed = ", ".join(VALID_RECONSTRUCTION_LOSSES)
            raise ValueError(
                f"engine.args.reconstruction_loss must be one of ({allowed}), got {reconstruction_loss!r}"
            )

    if prior_manipulator == "vector_causal_contraction":
        if reconstruction_weight is not None and reconstruction_weight != 0.0:
            raise ValueError(
                "engine.args.prior_manipulator='vector_causal_contraction' is strictly "
                "pure-adversarial: reconstruction_weight must be 0.0 or null"
            )
        if reconstruction_loss is not None and reconstruction_loss != "none":
            raise ValueError(
                "engine.args.prior_manipulator='vector_causal_contraction' is strictly "
                "pure-adversarial: reconstruction_loss must be 'none' or null"
            )
        if "contraction_mode" in prior_manipulator_args:
            cmode = prior_manipulator_args["contraction_mode"]
            recipes_mod = _load_particlestream_recipes_module()
            valid_modes = tuple(getattr(recipes_mod, "VALID_CONTRACTION_MODES", ("off", "clean_d_self_g")))
            unsafe_modes = tuple(getattr(recipes_mod, "UNSAFE_CONTRACTION_MODES", ("clean_d_self_man", "alt_cond_man")))
            if cmode in unsafe_modes:
                raise ValueError(
                    f"Unsafe contraction_mode {cmode!r} is rejected; choose from {valid_modes}"
                )
            if not isinstance(cmode, str) or cmode not in valid_modes:
                raise ValueError(
                    f"engine.args.prior_manipulator_args.contraction_mode must be one of "
                    f"{valid_modes}, got {cmode!r}"
                )

    # 3. Functional memory component & batch key bindings.
    components = None
    if isinstance(config, Mapping):
        if isinstance(config.get("components"), Mapping):
            components = config["components"]
        elif isinstance(config.get("networks"), Mapping):
            components = config["networks"]

    memory_component = raw.get("memory_component")
    if memory_component is not None:
        memory_component = _require_nonempty_str(memory_component, "engine.args.memory_component")
        if memory_component == "discriminator":
            raise ValueError("engine.args.memory_component cannot be 'discriminator'")
        if components is not None and memory_component not in components:
            declared = ", ".join(sorted(components))
            raise ValueError(
                f"engine.args.memory_component {memory_component!r} is not declared in components "
                f"(available: {declared})"
            )

    mem_state_key = _require_nonempty_str(
        raw.get("mem_state_key", "mem_state"), "engine.args.mem_state_key"
    )
    episode_reset_key = _require_nonempty_str(
        raw.get("episode_reset_key", "episode_reset"), "engine.args.episode_reset_key"
    )
    episode_id_key = _require_nonempty_str(
        raw.get("episode_id_key", "episode_id"), "engine.args.episode_id_key"
    )
    target_key = _require_nonempty_str(
        raw.get("target_key", "real"), "engine.args.target_key"
    )

    context_key = raw.get("context_key")
    if context_key is not None:
        context_key = _require_nonempty_str(context_key, "engine.args.context_key")
        if context_key.startswith("components.") and components is not None:
            parts = context_key.split(".")
            if len(parts) < 2 or parts[1] not in components:
                raise ValueError(
                    f"engine.args.context_key {context_key!r} references unknown component"
                )

    # 4. Online prediction, federated stats sync, and multi-GPU gathering.
    if "online_predict" in raw:
        online_predict = _require_bool(raw["online_predict"], "engine.args.online_predict")
    else:
        online_predict = bool(recipe_fields.get("online_predict", False))

    online_predict_use_ema = _require_bool(
        raw.get("online_predict_use_ema", False), "engine.args.online_predict_use_ema"
    )

    if "sync_prior_stats" in raw:
        sync_prior_stats = raw["sync_prior_stats"]
    else:
        sync_prior_stats = recipe_fields.get("sync_prior_stats", "merge")
    if not isinstance(sync_prior_stats, str) or sync_prior_stats not in VALID_SYNC_PRIOR_STATS:
        allowed = ", ".join(VALID_SYNC_PRIOR_STATS)
        raise ValueError(
            f"engine.args.sync_prior_stats must be one of ({allowed}), got {sync_prior_stats!r}"
        )

    if "all_gather_prior_stats" in raw:
        all_gather_prior_stats = _require_bool(
            raw["all_gather_prior_stats"], "engine.args.all_gather_prior_stats"
        )
    else:
        all_gather_prior_stats = bool(recipe_fields.get("all_gather_prior_stats", True))

    return {
        "stream_recipe": stream_recipe,
        "prior_manipulator": prior_manipulator,
        "prior_manipulator_args": prior_manipulator_args,
        "memory_component": memory_component,
        "mem_state_key": mem_state_key,
        "episode_reset_key": episode_reset_key,
        "episode_id_key": episode_id_key,
        "target_key": target_key,
        "context_key": context_key,
        "online_predict": online_predict,
        "online_predict_use_ema": online_predict_use_ema,
        "sync_prior_stats": sync_prior_stats,
        "all_gather_prior_stats": all_gather_prior_stats,
        "reconstruction_weight": reconstruction_weight,
        "reconstruction_loss": reconstruction_loss,
    }


def extract_engine_args(config: Mapping[str, Any]) -> dict[str, Any]:
    """Read and normalize ``config['engine']['args']`` safely at trainer startup."""
    engine_cfg = config.get("engine") if isinstance(config, Mapping) else None
    raw_args = engine_cfg.get("args", {}) if isinstance(engine_cfg, Mapping) else {}
    return validate_stream_engine_args(raw_args, config)
