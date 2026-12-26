"""Torch-free engine discovery, defaults resolution, and TOML validation tests."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest


def test_entry_point_and_defaults_strictly_torch_free():
    """Importing StreamEngine, discovering via entry points, and resolving defaults never imports torch."""
    code = """
import sys
from hypergan.engine import Engine, get_engine, list_engines, engine_metric_definitions
from hypergan.config import resolve_config
from hypergan_particlestream.config import default_stream_recipe_name

assert "particlestream" in list_engines()
eng = get_engine("particlestream")
assert isinstance(eng, Engine)
assert eng.name == "particlestream"
assert default_stream_recipe_name() == "stateful_unified_v22"

for preset in (
    None,
    "stateful_unified_v22",
    "fast_weight_unified_v22",
    "stateful_unified_v21",
    "stateful_unified_v20",
    "feature_prior",
    "gail_core",
    "causal_contraction",
    "stateful_bcap_adam",
):
    defs = eng.resolve_defaults(preset)
    assert "recipe" in defs
    assert defs["engine"]["name"] == "particlestream"
    if preset is None:
        assert defs["engine"]["args"]["stream_recipe"] == "stateful_unified_v22"
        assert defs["recipe"]["prior_regularizer"] == "unified_v22"
    elif preset in (
        "stateful_unified_v22",
        "fast_weight_unified_v22",
        "feature_prior",
        "gail_core",
        "causal_contraction",
    ):
        assert defs["recipe"]["prior_regularizer"] == "unified_v22"
        if preset == "causal_contraction":
            assert defs["engine"]["args"]["prior_manipulator"] == "vector_causal_contraction"
    elif preset == "stateful_unified_v21":
        assert defs["recipe"]["prior_regularizer"] == "unified_v21"
    elif preset == "stateful_unified_v20":
        assert defs["recipe"]["prior_regularizer"] == "unified_v20"

cfg = resolve_config({
    "defaults": "particlestream:gail_core",
    "engine": {"name": "particlestream", "args": {"online_predict": True}},
    "training": {"steps": 10, "batch_size": 1, "device": "cpu"},
})
assert cfg["engine"]["name"] == "particlestream"
assert cfg["engine"]["args"]["stream_recipe"] == "gail_core"
assert cfg["engine"]["args"]["prior_manipulator"] == "vector_gail"
assert cfg["engine"]["args"]["online_predict"] is True
assert cfg["recipe"]["prior_regularizer"] == "unified_v22"

metric_defs = engine_metric_definitions(cfg)
assert "online/mse" in metric_defs
assert "stream/prior_manipulation" in metric_defs

# CausalContraction-GAN preset resolution & Observatory metrics (Torch-free)
cc_cfg = resolve_config({
    "defaults": "particlestream:causal_contraction",
    "engine": {"name": "particlestream", "args": {"online_predict": True}},
    "training": {"steps": 10, "batch_size": 1, "device": "cpu"},
})
assert cc_cfg["engine"]["name"] == "particlestream"
assert cc_cfg["engine"]["args"]["stream_recipe"] == "causal_contraction"
assert cc_cfg["engine"]["args"]["prior_manipulator"] == "vector_causal_contraction"
assert cc_cfg["engine"]["args"]["online_predict"] is True
assert cc_cfg["recipe"]["prior_regularizer"] == "unified_v22"

cc_metric_defs = engine_metric_definitions(cc_cfg)
assert "online/mse" in cc_metric_defs
assert "stream/prior_manipulation" in cc_metric_defs
assert "stream/mean_hit" in cc_metric_defs
assert "stream/copy_weight" in cc_metric_defs
assert "stream/thermostat_p_drop" in cc_metric_defs
assert "stream/self_feed_steps" in cc_metric_defs
assert "stream/feature_count" not in cc_metric_defs

# Orthogonal combination: particlegan:unified_v22 defaults + particlestream engine
ortho = resolve_config({
    "defaults": "particlegan:unified_v22",
    "engine": {
        "name": "particlestream",
        "args": {"stream_recipe": "stateful_unified_v22", "sync_prior_stats": "master"},
    },
    "training": {"steps": 10, "batch_size": 4, "device": "cpu"},
})
assert ortho["engine"]["args"]["stream_recipe"] == "stateful_unified_v22"
assert ortho["engine"]["args"]["prior_manipulator"] == "none"
assert ortho["engine"]["args"]["sync_prior_stats"] == "master"
assert ortho["recipe"]["prior_regularizer"] == "unified_v22"

assert "torch" not in sys.modules, f"torch was unexpectedly imported!"
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_cli_hypergan_validate_toml_torch_free(tmp_path: Path):
    """`hypergan validate` validates hypergan-model/1 TOMLs with `[engine] name = "particlestream"` Torch-free."""
    toml_path = tmp_path / "stream_model.toml"
    toml_path.write_text(
        """
format = "hypergan-model/1"
name = "test/cli-stream-validate"
defaults = "particlestream:gail_core"

[engine]
name = "particlestream"

[engine.args]
stream_recipe = "gail_core"
prior_manipulator = "vector_gail"
online_predict = true
sync_prior_stats = "merge"
all_gather_prior_stats = true
episode_reset_key = "episode_reset"
target_key = "real"

[data]
builtin = "gaussian_grid"

[prior]
kind = "particles"
z_dim = 4
num_particles = 32

[networks.generator]
role = "generator"
source = "linear(16)\\nleaky_relu(0.2)\\nlinear()"
input_shape = ["B", 4]
output_shape = ["B", 2]
inputs = { x = "latent" }

[networks.critic]
role = "critic"
source = "linear(16)\\nleaky_relu(0.2)\\nlinear()"
input_shape = ["B", 2]
output_shape = ["B", 1]
inputs = { x = "candidate" }

[[losses]]
type = "adversarial"
critic = "critic"

[[losses]]
type = "prior"

[train]
steps = 10
batch_size = 1
device = "cpu"
""",
        encoding="utf-8",
    )

    code = f"""
import sys
from hypergan.cli import main

rc = main(["validate", {str(toml_path)!r}])
assert rc == 0, f"validate returned {{rc}}"
assert "torch" not in sys.modules, "hypergan validate imported torch!"
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_cli_hypergan_validate_causal_contraction_toml_torch_free(tmp_path: Path):
    """`hypergan validate` validates `defaults = "particlestream:causal_contraction"` TOMLs Torch-free."""
    toml_path = tmp_path / "causal_contraction.toml"
    toml_path.write_text(
        """
format = "hypergan-model/1"
name = "test/cli-causal-contraction-validate"
defaults = "particlestream:causal_contraction"

[engine]
name = "particlestream"

[engine.args]
stream_recipe = "causal_contraction"
prior_manipulator = "causal_contraction"
online_predict = true
sync_prior_stats = "merge"
all_gather_prior_stats = true

[engine.args.prior_manipulator_args]
rff_d_k = 64
contraction_mode = "clean_d_self_g"

[data]
builtin = "gaussian_grid"

[prior]
kind = "particles"
z_dim = 4
num_particles = 32

[networks.generator]
role = "generator"
source = "linear(16)\\nleaky_relu(0.2)\\nlinear()"
input_shape = ["B", 4]
output_shape = ["B", 2]
inputs = { x = "latent" }

[networks.critic]
role = "critic"
source = "linear(16)\\nleaky_relu(0.2)\\nlinear()"
input_shape = ["B", 2]
output_shape = ["B", 1]
inputs = { x = "candidate" }

[[losses]]
type = "adversarial"
critic = "critic"

[[losses]]
type = "prior"

[train]
steps = 10
batch_size = 1
device = "cpu"
""",
        encoding="utf-8",
    )

    code = f"""
import sys
from hypergan.cli import main

rc = main(["validate", {str(toml_path)!r}])
assert rc == 0, f"validate returned {{rc}}"
assert "torch" not in sys.modules, "hypergan validate imported torch!"
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_validate_engine_args_rejections():
    from hypergan_particlestream import StreamEngine

    eng = StreamEngine()
    base_cfg = {
        "components": {
            "generator": {},
            "discriminator": {},
            "memory": {},
        },
        "prior": {"kind": "particles"},
    }

    # Valid normalized args
    norm = eng.validate_engine_args(
        {
            "stream_recipe": "gail_core",
            "prior_manipulator": "gail",
            "memory_component": "memory",
            "online_predict": True,
            "sync_prior_stats": "local",
            "all_gather_prior_stats": False,
            "reconstruction_weight": 5.0,
            "reconstruction_loss": "l1",
        },
        base_cfg,
    )
    assert norm["prior_manipulator"] == "vector_gail"
    assert norm["memory_component"] == "memory"
    assert norm["sync_prior_stats"] == "local"
    assert norm["all_gather_prior_stats"] is False
    assert norm["reconstruction_weight"] == 5.0
    assert norm["reconstruction_loss"] == "l1"

    with pytest.raises(ValueError, match="Unknown particlestream engine.args"):
        eng.validate_engine_args({"bogus_key": 1}, base_cfg)

    with pytest.raises(ValueError, match="Unknown engine.args.stream_recipe"):
        eng.validate_engine_args({"stream_recipe": "nonexistent_preset"}, base_cfg)

    with pytest.raises(ValueError, match="prior_manipulator"):
        eng.validate_engine_args({"prior_manipulator": "invalid_kind"}, base_cfg)

    with pytest.raises(ValueError, match="sync_prior_stats"):
        eng.validate_engine_args({"sync_prior_stats": "average"}, base_cfg)

    with pytest.raises(ValueError, match="online_predict"):
        eng.validate_engine_args({"online_predict": "yes"}, base_cfg)

    with pytest.raises(ValueError, match="all_gather_prior_stats"):
        eng.validate_engine_args({"all_gather_prior_stats": 1}, base_cfg)

    with pytest.raises(ValueError, match="memory_component"):
        eng.validate_engine_args({"memory_component": "missing_comp"}, base_cfg)

    with pytest.raises(ValueError, match="discriminator"):
        eng.validate_engine_args({"memory_component": "discriminator"}, base_cfg)

    with pytest.raises(ValueError, match="prior.kind"):
        eng.validate_engine_args(
            {"prior_manipulator": "vector_feature"},
            {**base_cfg, "prior": {"kind": "gaussian"}},
        )

    with pytest.raises(ValueError, match="finite"):
        eng.validate_engine_args({"prior_manipulator_args": {"feature_scale": float("nan")}}, base_cfg)

    with pytest.raises(ValueError, match="reconstruction_loss"):
        eng.validate_engine_args({"reconstruction_loss": "huber"}, base_cfg)

    # Causal contraction aliases, valid pure-adversarial args, and rejections
    cc_norm = eng.validate_engine_args(
        {
            "stream_recipe": "causal_contraction",
            "prior_manipulator": "causal_contraction",
            "reconstruction_weight": 0.0,
            "reconstruction_loss": "none",
            "prior_manipulator_args": {"rff_d_k": 64, "contraction_mode": "clean_d_self_g"},
        },
        base_cfg,
    )
    assert cc_norm["prior_manipulator"] == "vector_causal_contraction"
    assert cc_norm["stream_recipe"] == "causal_contraction"

    cc_norm_full = eng.validate_engine_args(
        {"prior_manipulator": "vector_causal_contraction"},
        base_cfg,
    )
    assert cc_norm_full["prior_manipulator"] == "vector_causal_contraction"

    with pytest.raises(ValueError, match="pure-adversarial"):
        eng.validate_engine_args(
            {"stream_recipe": "causal_contraction", "reconstruction_weight": 1.0},
            base_cfg,
        )

    with pytest.raises(ValueError, match="pure-adversarial"):
        eng.validate_engine_args(
            {"prior_manipulator": "causal_contraction", "reconstruction_loss": "mse"},
            base_cfg,
        )

    for unsafe_mode in ("clean_d_self_man", "alt_cond_man"):
        with pytest.raises(ValueError, match="Unsafe contraction_mode"):
            eng.validate_engine_args(
                {
                    "stream_recipe": "causal_contraction",
                    "prior_manipulator_args": {"contraction_mode": unsafe_mode},
                },
                base_cfg,
            )

    with pytest.raises(ValueError, match="contraction_mode"):
        eng.validate_engine_args(
            {
                "prior_manipulator": "vector_causal_contraction",
                "prior_manipulator_args": {"contraction_mode": "bogus_mode"},
            },
            base_cfg,
        )

    with pytest.raises(ValueError, match="prior.kind"):
        eng.validate_engine_args(
            {"prior_manipulator": "causal_contraction"},
            {**base_cfg, "prior": {"kind": "gaussian"}},
        )
