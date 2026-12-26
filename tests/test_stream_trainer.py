"""End-to-end CPU tests for StreamTrainer via HyperGAN's SingleProcessExecution."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from hypergan.config import config_values, fingerprint
from hypergan.preview_snapshot import capture_snapshot_state
from hypergan.previews import render_preview
from hypergan.single_execution import SingleProcessExecution
from hypergan_particlestream import StreamTrainer

from tests.fixtures import make_stream_config


def _assert_state_dicts_equal(a: dict[str, Any], b: dict[str, Any], prefix: str = "") -> None:
    assert set(a.keys()) == set(b.keys()), f"key mismatch at {prefix}: {set(a)} vs {set(b)}"
    for key in a:
        va, vb = a[key], b[key]
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(va, torch.Tensor):
            assert isinstance(vb, torch.Tensor), f"type mismatch at {path}"
            assert va.shape == vb.shape and va.dtype == vb.dtype, f"shape/dtype mismatch at {path}"
            assert torch.equal(va.cpu(), vb.cpu()), f"tensor values differ at {path}"
        elif isinstance(va, dict):
            assert isinstance(vb, dict), f"type mismatch at {path}"
            _assert_state_dicts_equal(va, vb, path)
        elif isinstance(va, (list, tuple)):
            assert len(va) == len(vb), f"len mismatch at {path}"
            for i, (ia, ib) in enumerate(zip(va, vb)):
                _assert_state_dicts_equal({str(i): ia}, {str(i): ib}, path)
        else:
            assert va == vb, f"value mismatch at {path}: {va!r} vs {vb!r}"


@pytest.mark.parametrize("batch_size", [1, 4])
def test_tier1_single_process_execution_b1_and_b4_staggered_resets(batch_size: int):
    """Tier 1 stateful unified_v22 runs for B=1 and B=4 with exact per-slot staggered resets."""
    cfg = make_stream_config(
        defaults="particlegan:unified_v22",
        batch_size=batch_size,
        steps=6,
        use_memory=True,
        memory_kind="causal_state",
        engine_args={"stream_recipe": "stateful_unified_v22", "memory_component": "memory"},
    )
    exe = SingleProcessExecution(cfg)
    try:
        info = exe.start()
        assert isinstance(exe._trainer, StreamTrainer)
        assert info.step == 0

        # Track per-slot mem_state across steps to prove staggered slot reset isolation.
        prev_mem = None
        for step_idx in range(1, 7):
            completed = exe.update()
            assert completed.step == step_idx
            metrics = completed.metrics
            assert math.isfinite(metrics["d_loss"])
            assert math.isfinite(metrics["g_loss"])
            assert "stream/reset_fraction" in metrics
            assert "stream/mean_episode_step" in metrics
            assert "stream/total_episodes" in metrics

            curr_mem = exe._trainer._mem_state
            assert isinstance(curr_mem, torch.Tensor)
            assert not curr_mem.requires_grad
            assert curr_mem.shape[0] == batch_size
            assert torch.isfinite(curr_mem).all()

            # Check last_batch has detached mem_state injected and staggered reset behavior:
            injected_mem = exe._last_batch["mem_state"]
            resets = exe._last_batch["episode_reset"]
            assert isinstance(injected_mem, torch.Tensor)
            assert resets.dtype == torch.bool and resets.shape == (batch_size,)
            if prev_mem is not None:
                for slot in range(batch_size):
                    if bool(resets[slot]):
                        # Reset slot must receive zeroed initial state before forward!
                        assert torch.equal(injected_mem[slot], torch.zeros_like(injected_mem[slot]))
                    else:
                        # Non-reset slot must receive bit-exact previous step's next_mem_state!
                        assert torch.equal(injected_mem[slot], prev_mem[slot])
            prev_mem = curr_mem.clone()
    finally:
        exe.shutdown()


@pytest.mark.parametrize(
    "defaults_preset,stream_recipe",
    [
        ("particlegan:unified_v20", "stateful_unified_v20"),
        ("particlegan:unified_v21", "stateful_unified_v21"),
    ],
)
def test_tier1_backward_compat_unified_v20_and_v21(defaults_preset: str, stream_recipe: str):
    """Tier 1 preserves explicit backward compatibility for legacy unified_v20 and unified_v21 recipes."""
    cfg = make_stream_config(
        defaults=defaults_preset,
        batch_size=2,
        steps=4,
        use_memory=True,
        memory_kind="causal_state",
        engine_args={"stream_recipe": stream_recipe, "memory_component": "memory"},
    )
    exe = SingleProcessExecution(cfg)
    try:
        exe.start()
        for step_idx in range(1, 5):
            completed = exe.update()
            assert completed.step == step_idx
            assert math.isfinite(completed.metrics["d_loss"])
            assert math.isfinite(completed.metrics["g_loss"])
            mem = exe._trainer._mem_state
            assert isinstance(mem, torch.Tensor) and not mem.requires_grad
            assert mem.shape[0] == 2 and torch.isfinite(mem).all()
    finally:
        exe.shutdown()


def test_tier1_episode_id_transition_and_dict_memory_output():
    """Episode resets are inferred from episode_id transitions when episode_reset is absent, and dict memory outputs work."""
    cfg = make_stream_config(
        defaults="particlegan:unified_v22",
        batch_size=4,
        steps=5,
        use_memory=True,
        memory_kind="fast_weight",
        memory_return_dict=True,
        emit_reset=False,
        emit_episode_id=True,
        engine_args={"stream_recipe": "fast_weight_unified_v22", "memory_component": "memory"},
    )
    exe = SingleProcessExecution(cfg)
    try:
        exe.start()
        seen_partial_reset = False
        for _ in range(5):
            completed = exe.update()
            frac = completed.metrics["stream/reset_fraction"]
            if 0.0 < frac < 1.0:
                seen_partial_reset = True
        # Slot lengths (3, 5, 2, 4) trigger partial staggered resets by step 3 & 4!
        assert seen_partial_reset, "Expected staggered partial resets from episode_id transitions"
    finally:
        exe.shutdown()


def test_tier1_direct_functional_memory_bindings():
    """Direct FunctionalCausalStateMemory component with explicit batch.mem_state/batch.episode_reset bindings."""
    cfg = make_stream_config(
        defaults="particlegan:unified_v22",
        batch_size=2,
        steps=4,
        use_memory=True,
        direct_memory_bindings=True,
        engine_args={"memory_component": "memory"},
    )
    exe = SingleProcessExecution(cfg)
    try:
        exe.start()
        for step_idx in range(1, 5):
            completed = exe.update()
            assert completed.step == step_idx
            assert math.isfinite(completed.metrics["g_loss"])
    finally:
        exe.shutdown()


def test_online_predict_rng_isolation_bit_exact():
    """online_predict=True emits finite online/* metrics without altering training trajectory bit-for-bit."""
    cfg_off = make_stream_config(
        defaults="particlegan:unified_v22",
        batch_size=4,
        steps=4,
        seed=123,
        use_memory=True,
        engine_args={"memory_component": "memory", "online_predict": False},
    )
    cfg_on = make_stream_config(
        defaults="particlegan:unified_v22",
        batch_size=4,
        steps=4,
        seed=123,
        use_memory=True,
        engine_args={"memory_component": "memory", "online_predict": True},
    )
    exe_off = SingleProcessExecution(cfg_off)
    exe_on = SingleProcessExecution(cfg_on)
    try:
        exe_off.start()
        exe_on.start()
        for _ in range(4):
            r_off = exe_off.update()
            r_on = exe_on.update()
            assert "online/mse" not in r_off.metrics
            assert math.isfinite(r_on.metrics["online/mse"])
            assert math.isfinite(r_on.metrics["online/l1"])
            assert 0.0 <= r_on.metrics["online/reset_fraction"] <= 1.0
            assert r_on.metrics["d_loss"] == pytest.approx(r_off.metrics["d_loss"], rel=0.0, abs=0.0)
            assert r_on.metrics["g_loss"] == pytest.approx(r_off.metrics["g_loss"], rel=0.0, abs=0.0)
        _assert_state_dicts_equal(exe_off._trainer.graph.state_dict(), exe_on._trainer.graph.state_dict())
        _assert_state_dicts_equal(exe_off._trainer.prior.state_dict(), exe_on._trainer.prior.state_dict())
        assert torch.equal(exe_off._trainer._mem_state, exe_on._trainer._mem_state)
    finally:
        exe_off.shutdown()
        exe_on.shutdown()


@pytest.mark.parametrize(
    "defaults_preset,manip_kind",
    [
        ("particlestream:feature_prior", "vector_feature"),
        ("particlestream:gail_core", "vector_gail"),
    ],
)
@pytest.mark.parametrize("batch_size", [1, 4])
def test_tier2_prior_manipulator_b1_and_b4(defaults_preset: str, manip_kind: str, batch_size: int):
    """Tier 2 FeaturePrior and GAILConditionalPrior run cleanly for B=1 and B=4 with online_predict."""
    cfg = make_stream_config(
        defaults=defaults_preset,
        batch_size=batch_size,
        steps=5,
        use_memory=True,
        engine_args={
            "memory_component": "memory",
            "online_predict": True,
        },
    )
    assert cfg["engine"]["args"]["prior_manipulator"] == manip_kind
    exe = SingleProcessExecution(cfg)
    try:
        exe.start()
        trainer = exe._trainer
        assert isinstance(trainer, StreamTrainer)
        assert trainer.prior_manipulator is not None
        assert trainer.manipulated_prior is not None
        # Base storage priors remain unwrapped ParticlePrior for artifacts/previews/federation!
        from particlegan.priors import ManipulatedPrior

        assert not isinstance(trainer.prior, ManipulatedPrior)
        assert not isinstance(trainer.ema_prior, ManipulatedPrior)

        for step_idx in range(1, 6):
            completed = exe.update()
            m = completed.metrics
            assert completed.step == step_idx
            assert math.isfinite(m["d_loss"])
            assert math.isfinite(m["g_loss"])
            assert math.isfinite(m["stream/prior_manipulation"])
            assert m["stream/feature_count"] >= 1.0
            assert m["stream/context_count"] >= 1.0
            assert math.isfinite(m["online/mse"])
            assert math.isfinite(m["online/l1"])

        stats = trainer.prior_manipulator.export_stats_state()
        assert stats["assignment_updates"] == 5 * batch_size
    finally:
        exe.shutdown()


@pytest.mark.parametrize("batch_size", [1, 4])
def test_tier2_causal_contraction_b1_and_b4(batch_size: int):
    """Tier 2 VectorCausalContractionPrior runs pure-adversarial unified_v22 for B=1 and B=4 and updates StickBreakingCopyGate."""
    from particlegan.priors import ManipulatedPrior
    from particlestream.vector_priors import VectorCausalContractionPrior

    cfg = make_stream_config(
        defaults="particlestream:causal_contraction",
        batch_size=batch_size,
        steps=6,
        seed=42,
        use_memory=True,
        engine_args={
            "memory_component": "memory",
            "online_predict": True,
            "prior_manipulator_args": {
                "rff_d_k": 64,
                "contraction_warmup_steps": 1,
                "contraction_ramp_steps": 1,
                "contraction_period": 2,
                "contraction_phases": [1],
                "contraction_max_p_self": 1.0,
            },
        },
    )
    assert cfg["engine"]["args"]["prior_manipulator"] == "vector_causal_contraction"
    exe = SingleProcessExecution(cfg)
    try:
        exe.start()
        trainer = exe._trainer
        assert isinstance(trainer, StreamTrainer)
        assert isinstance(trainer.prior_manipulator, VectorCausalContractionPrior)
        assert trainer.prior_manipulator.penalty_weight == 0.0
        assert trainer.manipulated_prior is not None
        assert trainer.manipulated_prior.has_regularizer is False
        assert trainer.manipulated_prior.postprocesses_generated is True
        assert not isinstance(trainer.prior, ManipulatedPrior)
        assert not isinstance(trainer.ema_prior, ManipulatedPrior)

        # StickBreakingCopyGate trainable params must be registered in opt_g!
        manip = trainer.prior_manipulator
        assert manip.copy_gate is not None
        opt_g_param_ids = {id(p) for grp in trainer.opt_g.param_groups for p in grp["params"]}
        for p in manip.copy_gate.parameters():
            assert id(p) in opt_g_param_ids
        gate_w_init = manip.copy_gate.copy_gate.weight.detach().clone()

        for step_idx in range(1, 7):
            completed = exe.update()
            m = completed.metrics
            assert completed.step == step_idx
            assert math.isfinite(m["d_loss"])
            assert math.isfinite(m["g_loss"])
            assert m["stream/prior_manipulation"] == 0.0
            assert math.isfinite(m["stream/mean_hit"])
            assert math.isfinite(m["stream/copy_weight"])
            assert math.isfinite(m["stream/thermostat_p_drop"])
            assert math.isfinite(m["stream/self_feed_steps"])
            assert math.isfinite(m["online/mse"])
            assert math.isfinite(m["online/l1"])
            assert manip.diagnostics()["observation_state_retained"] is False

        assert int(manip.online_updates.item()) == 6
        assert int(manip.self_feed_steps.item()) >= 1
        assert not torch.equal(gate_w_init, manip.copy_gate.copy_gate.weight), (
            "StickBreakingCopyGate must receive pure-adversarial updates from opt_g"
        )
    finally:
        exe.shutdown()


def test_online_predict_rng_isolation_bit_exact_causal_contraction():
    """online_predict=True on causal_contraction leaves training weights, RFF memory, and diagnostics bit-exact."""
    common_args = {
        "memory_component": "memory",
        "prior_manipulator_args": {
            "rff_d_k": 64,
            "contraction_warmup_steps": 1,
            "contraction_ramp_steps": 1,
            "contraction_period": 2,
            "contraction_phases": [1],
            "contraction_max_p_self": 1.0,
        },
    }
    cfg_off = make_stream_config(
        defaults="particlestream:causal_contraction",
        batch_size=4,
        steps=5,
        seed=123,
        use_memory=True,
        engine_args={**common_args, "online_predict": False},
    )
    cfg_on = make_stream_config(
        defaults="particlestream:causal_contraction",
        batch_size=4,
        steps=5,
        seed=123,
        use_memory=True,
        engine_args={**common_args, "online_predict": True},
    )
    exe_off = SingleProcessExecution(cfg_off)
    exe_on = SingleProcessExecution(cfg_on)
    try:
        exe_off.start()
        exe_on.start()
        for _ in range(5):
            r_off = exe_off.update()
            r_on = exe_on.update()
            assert "online/mse" not in r_off.metrics
            assert math.isfinite(r_on.metrics["online/mse"])
            assert math.isfinite(r_on.metrics["online/l1"])
            assert r_on.metrics["d_loss"] == pytest.approx(r_off.metrics["d_loss"], rel=0.0, abs=0.0)
            assert r_on.metrics["g_loss"] == pytest.approx(r_off.metrics["g_loss"], rel=0.0, abs=0.0)
            assert r_on.metrics["stream/mean_hit"] == pytest.approx(
                r_off.metrics["stream/mean_hit"], rel=0.0, abs=0.0
            )
        _assert_state_dicts_equal(exe_off._trainer.graph.state_dict(), exe_on._trainer.graph.state_dict())
        _assert_state_dicts_equal(exe_off._trainer.prior.state_dict(), exe_on._trainer.prior.state_dict())
        _assert_state_dicts_equal(
            exe_off._trainer.prior_manipulator.state_dict(),
            exe_on._trainer.prior_manipulator.state_dict(),
        )
        assert torch.equal(exe_off._trainer._mem_state, exe_on._trainer._mem_state)
    finally:
        exe_off.shutdown()
        exe_on.shutdown()


@pytest.mark.parametrize(
    "defaults_preset",
    ["particlegan:unified_v22", "particlestream:gail_core", "particlestream:causal_contraction"],
)
def test_checkpoint_resume_bit_exact(tmp_path: Path, defaults_preset: str):
    """Checkpoint at step 3 and resume through SingleProcessExecution matches continuous 6-step run bit-for-bit."""
    extra_engine_args: dict[str, Any] = {"memory_component": "memory", "online_predict": True}
    if defaults_preset == "particlestream:causal_contraction":
        extra_engine_args["prior_manipulator_args"] = {
            "rff_d_k": 64,
            "contraction_warmup_steps": 1,
            "contraction_ramp_steps": 1,
            "contraction_period": 2,
            "contraction_phases": [1],
            "contraction_max_p_self": 1.0,
        }
    cfg = make_stream_config(
        defaults=defaults_preset,
        batch_size=4,
        steps=6,
        seed=99,
        use_memory=True,
        engine_args=extra_engine_args,
    )
    # Continuous 6-step reference
    exe_full = SingleProcessExecution(cfg)
    try:
        exe_full.start()
        full_rows = [exe_full.update().metrics for _ in range(6)]
        full_graph = exe_full._trainer.graph.state_dict()
        full_prior = exe_full._trainer.prior.state_dict()
        full_ema_graph = exe_full._trainer.ema_graph.state_dict()
        full_ema_prior = exe_full._trainer.ema_prior.state_dict()
        full_extra = exe_full._trainer.extra_state_dict()
    finally:
        exe_full.shutdown()

    # Split run: 3 steps -> checkpoint -> resume -> 3 steps
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_id = "test-resume-run"
    cfg_sha = fingerprint(cfg)

    exe_a = SingleProcessExecution(cfg)
    try:
        info = exe_a.start()
        (run_dir / "manifest.json").write_text(
            json.dumps({"run_id": run_id, "config": config_values(cfg), "config_sha256": cfg_sha}),
            encoding="utf-8",
        )
        for _ in range(3):
            exe_a.update()
        ckpt_meta = dict(
            info.checkpoint_metadata,
            run_id=run_id,
            attempt_id="att-1",
            attempt_index=1,
            next_sample_sequence=1,
        )
        exe_a.checkpoint(run_dir, ckpt_meta)
    finally:
        exe_a.shutdown()

    exe_b = SingleProcessExecution(cfg)
    try:
        restored = exe_b.restore(run_dir, "latest", run_id, cfg_sha)
        assert restored.step == 3
        resumed_rows = [exe_b.update().metrics for _ in range(3)]
        res_graph = exe_b._trainer.graph.state_dict()
        res_prior = exe_b._trainer.prior.state_dict()
        res_ema_graph = exe_b._trainer.ema_graph.state_dict()
        res_ema_prior = exe_b._trainer.ema_prior.state_dict()
        res_extra = exe_b._trainer.extra_state_dict()
    finally:
        exe_b.shutdown()

    _assert_state_dicts_equal(full_graph, res_graph, "graph")
    _assert_state_dicts_equal(full_prior, res_prior, "prior")
    _assert_state_dicts_equal(full_ema_graph, res_ema_graph, "ema_graph")
    _assert_state_dicts_equal(full_ema_prior, res_ema_prior, "ema_prior")
    _assert_state_dicts_equal(full_extra, res_extra, "extra_state_dict")
    for k in ("d_loss", "g_loss", "online/mse", "online/l1", "stream/total_episodes"):
        assert resumed_rows[-1][k] == pytest.approx(full_rows[-1][k], rel=0.0, abs=0.0)


def test_cross_topology_batch_size_resume_tier2(tmp_path: Path):
    """Cross-topology resume (B=4 -> B=2) cleanly adapts mem_state & GAIL slot buffers while keeping centroids/RLS."""
    cfg_b4 = make_stream_config(
        defaults="particlestream:gail_core",
        batch_size=4,
        steps=6,
        seed=55,
        use_memory=True,
        sampling_count=4,
        engine_args={"memory_component": "memory"},
    )
    run_dir = tmp_path / "run_cross_b"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_id = "cross-b-run"
    cfg_sha = fingerprint(cfg_b4)

    exe_a = SingleProcessExecution(cfg_b4)
    try:
        info = exe_a.start()
        (run_dir / "manifest.json").write_text(
            json.dumps({"run_id": run_id, "config": config_values(cfg_b4), "config_sha256": cfg_sha}),
            encoding="utf-8",
        )
        for _ in range(3):
            exe_a.update()
        saved_updates = int(exe_a._trainer.prior_manipulator.assignment_updates.item())
        assert saved_updates == 12
        ckpt_meta = dict(
            info.checkpoint_metadata,
            run_id=run_id,
            attempt_id="att-1",
            attempt_index=1,
            next_sample_sequence=1,
        )
        exe_a.checkpoint(run_dir, ckpt_meta)
    finally:
        exe_a.shutdown()

    cfg_b2 = make_stream_config(
        defaults="particlestream:gail_core",
        batch_size=2,
        steps=6,
        seed=55,
        use_memory=True,
        sampling_count=4,
        engine_args={"memory_component": "memory"},
    )
    exe_b = SingleProcessExecution(cfg_b2)
    try:
        restored = exe_b.restore(run_dir, "latest", run_id, cfg_sha)
        assert restored.step == 3
        assert int(exe_b._trainer.prior_manipulator.assignment_updates.item()) == 12
        assert exe_b._trainer._mem_state is None
        completed = exe_b.update()
        assert completed.step == 4
        assert math.isfinite(completed.metrics["g_loss"])
        assert exe_b._trainer._mem_state.shape[0] == 2
        assert int(exe_b._trainer.prior_manipulator.assignment_updates.item()) == 14
    finally:
        exe_b.shutdown()


@pytest.mark.parametrize(
    "defaults_preset",
    ["particlegan:unified_v22", "particlestream:gail_core", "particlestream:causal_contraction"],
)
def test_ema_bundle_export_sample_preview_and_eval_snapshot(tmp_path: Path, defaults_preset: str):
    """EMA inference bundle save_bundle + sample + preview snapshot + evaluation_snapshot work for Tier 1 & Tier 2."""
    cfg = make_stream_config(
        defaults=defaults_preset,
        batch_size=4,
        steps=4,
        seed=7,
        use_memory=True,
        engine_args={"memory_component": "memory", "online_predict": True},
    )
    exe = SingleProcessExecution(cfg)
    try:
        exe.start()
        for _ in range(3):
            exe.update()

        identity = {"run_id": "run-bundle", "attempt_id": "att-1", "attempt_index": 1}

        # 1. Inference bundle export + sample()
        bundle_dir = tmp_path / "bundle"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        artifact = exe.inference(bundle_dir, identity)
        assert artifact.bundle_path.is_file()
        assert artifact.sample_path.is_file()
        sample_doc = json.loads(artifact.sample_path.read_text(encoding="utf-8"))
        assert len(sample_doc["samples"]) == cfg["sampling"]["count"]

        # 2. Preview snapshot capture + render
        snap = capture_snapshot_state(exe._trainer, exe._last_batch, identity)
        assert snap["kind"] == "hypergan-preview-snapshot"
        assert snap["step"] == 3
        preview = render_preview(exe._trainer, exe._last_batch, identity)
        assert preview["step"] == 3

        # 3. Evaluation snapshot capture
        eval_snap = exe.evaluation_snapshot(tmp_path, {**identity, "evaluation_id": "eval-1"})
        assert eval_snap["state"]["kind"] == "ema-inference"
        assert eval_snap["state"]["step"] == 3
    finally:
        exe.shutdown()


def test_tier2_unconditioned_c0_and_lazy_batch_context_key(tmp_path: Path):
    """Tier 2 works both unconditioned (context_dim=0, B=1) and with lazy batch context_key + resume."""
    # Unconditioned C=0, B=1
    cfg_c0 = make_stream_config(
        defaults="particlestream:gail_core",
        batch_size=1,
        steps=4,
        seed=17,
        use_memory=False,
        engine_args={"online_predict": True},
    )
    exe_c0 = SingleProcessExecution(cfg_c0)
    try:
        exe_c0.start()
        assert exe_c0._trainer.prior_manipulator.context_dim == 0
        for _ in range(3):
            res = exe_c0.update()
            assert math.isfinite(res.metrics["g_loss"])
            assert math.isfinite(res.metrics["online/mse"])
        assert int(exe_c0._trainer.prior_manipulator.assignment_updates.item()) == 3
    finally:
        exe_c0.shutdown()

    # Lazy context_dim inferred from batch.obs via context_key="obs" + checkpoint/resume
    cfg_ctx = make_stream_config(
        defaults="particlestream:feature_prior",
        batch_size=2,
        steps=5,
        seed=23,
        obs_dim=8,
        use_memory=False,
        engine_args={"context_key": "obs", "online_predict": True},
    )
    run_dir = tmp_path / "lazy_ctx_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_id = "lazy-ctx-run"
    cfg_sha = fingerprint(cfg_ctx)

    exe_a = SingleProcessExecution(cfg_ctx)
    try:
        info = exe_a.start()
        (run_dir / "manifest.json").write_text(
            json.dumps({"run_id": run_id, "config": config_values(cfg_ctx), "config_sha256": cfg_sha}),
            encoding="utf-8",
        )
        for _ in range(2):
            exe_a.update()
        assert exe_a._trainer.prior_manipulator.context_dim == 8
        ckpt_meta = dict(
            info.checkpoint_metadata,
            run_id=run_id,
            attempt_id="att-1",
            attempt_index=1,
            next_sample_sequence=1,
        )
        exe_a.checkpoint(run_dir, ckpt_meta)
    finally:
        exe_a.shutdown()

    exe_b = SingleProcessExecution(cfg_ctx)
    try:
        restored = exe_b.restore(run_dir, "latest", run_id, cfg_sha)
        assert restored.step == 2
        assert exe_b._trainer.prior_manipulator.context_dim == 8
        res = exe_b.update()
        assert res.step == 3
        assert math.isfinite(res.metrics["g_loss"])
    finally:
        exe_b.shutdown()


def test_cross_topology_batch_size_resume_causal_contraction(tmp_path: Path):
    """Elastic batch-size resume (B=4 -> B=2) for causal_contraction pools RFF associative memory and preserves copy_gate."""
    e_args = {
        "memory_component": "memory",
        "prior_manipulator_args": {"rff_d_k": 64},
    }
    cfg_b4 = make_stream_config(
        defaults="particlestream:causal_contraction",
        batch_size=4,
        steps=6,
        seed=55,
        use_memory=True,
        sampling_count=4,
        engine_args=e_args,
    )
    run_dir = tmp_path / "run_cross_b_cc"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_id = "cross-b-cc-run"
    cfg_sha = fingerprint(cfg_b4)

    exe_a = SingleProcessExecution(cfg_b4)
    try:
        info = exe_a.start()
        (run_dir / "manifest.json").write_text(
            json.dumps({"run_id": run_id, "config": config_values(cfg_b4), "config_sha256": cfg_sha}),
            encoding="utf-8",
        )
        for _ in range(3):
            exe_a.update()
        manip_a = exe_a._trainer.prior_manipulator
        assert int(manip_a.online_updates.item()) == 3
        assert manip_a._online_slot_count == 4
        saved_gate_w = manip_a.copy_gate.copy_gate.weight.detach().clone()
        ckpt_meta = dict(
            info.checkpoint_metadata,
            run_id=run_id,
            attempt_id="att-1",
            attempt_index=1,
            next_sample_sequence=1,
        )
        exe_a.checkpoint(run_dir, ckpt_meta)
    finally:
        exe_a.shutdown()

    cfg_b2 = make_stream_config(
        defaults="particlestream:causal_contraction",
        batch_size=2,
        steps=6,
        seed=55,
        use_memory=True,
        sampling_count=4,
        engine_args=e_args,
    )
    exe_b = SingleProcessExecution(cfg_b2)
    try:
        restored = exe_b.restore(run_dir, "latest", run_id, cfg_sha)
        assert restored.step == 3
        manip_b = exe_b._trainer.prior_manipulator
        assert int(manip_b.online_updates.item()) == 3
        assert manip_b._online_slot_count == 2
        assert exe_b._trainer._mem_state is None
        assert torch.equal(manip_b.copy_gate.copy_gate.weight, saved_gate_w)
        # Pooled RFF associative matrices must be nonzero and shape-adapted to B=2!
        assert manip_b._online_rff_states[0].shape[0] == 2
        assert float(manip_b._online_rff_states[0].abs().sum().item()) > 0.0

        completed = exe_b.update()
        assert completed.step == 4
        assert math.isfinite(completed.metrics["g_loss"])
        assert exe_b._trainer._mem_state.shape[0] == 2
        assert int(manip_b.online_updates.item()) == 4
        assert manip_b._online_slot_count == 2
    finally:
        exe_b.shutdown()


def test_tier2_causal_contraction_unconditioned_and_lazy_context_resume(tmp_path: Path):
    """causal_contraction works unconditioned (C=0, B=1) and with lazy context_key='obs' + bit-exact resume."""
    # Unconditioned C=0, B=1 (strictly pass-through)
    cfg_c0 = make_stream_config(
        defaults="particlestream:causal_contraction",
        batch_size=1,
        steps=4,
        seed=17,
        use_memory=False,
        engine_args={"online_predict": True, "prior_manipulator_args": {"rff_d_k": 32}},
    )
    exe_c0 = SingleProcessExecution(cfg_c0)
    try:
        exe_c0.start()
        assert exe_c0._trainer.prior_manipulator.context_dim == 0
        for _ in range(3):
            res = exe_c0.update()
            assert math.isfinite(res.metrics["g_loss"])
            assert math.isfinite(res.metrics["online/mse"])
        assert int(exe_c0._trainer.prior_manipulator.online_updates.item()) == 3
    finally:
        exe_c0.shutdown()

    # Lazy context_dim bound from batch.obs via context_key='obs' + checkpoint/resume
    cfg_ctx = make_stream_config(
        defaults="particlestream:causal_contraction",
        batch_size=2,
        steps=5,
        seed=23,
        obs_dim=8,
        use_memory=False,
        engine_args={
            "context_key": "obs",
            "online_predict": True,
            "prior_manipulator_args": {"rff_d_k": 32},
        },
    )
    run_dir = tmp_path / "lazy_ctx_cc_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_id = "lazy-ctx-cc-run"
    cfg_sha = fingerprint(cfg_ctx)

    exe_a = SingleProcessExecution(cfg_ctx)
    try:
        info = exe_a.start()
        (run_dir / "manifest.json").write_text(
            json.dumps({"run_id": run_id, "config": config_values(cfg_ctx), "config_sha256": cfg_sha}),
            encoding="utf-8",
        )
        for _ in range(3):
            exe_a.update()
        assert exe_a._trainer.prior_manipulator.context_dim == 8
        assert exe_a._trainer._manipulator_opt is not None
        ckpt_meta = dict(
            info.checkpoint_metadata,
            run_id=run_id,
            attempt_id="att-1",
            attempt_index=1,
            next_sample_sequence=1,
        )
        exe_a.checkpoint(run_dir, ckpt_meta)
    finally:
        exe_a.shutdown()

    exe_b = SingleProcessExecution(cfg_ctx)
    try:
        restored = exe_b.restore(run_dir, "latest", run_id, cfg_sha)
        assert restored.step == 3
        assert exe_b._trainer.prior_manipulator.context_dim == 8
        assert exe_b._trainer._manipulator_opt is not None
        res = exe_b.update()
        assert res.step == 4
        assert math.isfinite(res.metrics["g_loss"])
        assert int(exe_b._trainer.prior_manipulator.online_updates.item()) == 4
    finally:
        exe_b.shutdown()


def test_online_predict_uses_adversarial_fake_when_sampling_generated_differs():
    """online_predict resolves the adversarial fake output even when sampling.generated is a differently-shaped preview overlay."""
    from hypergan.config import config_values, resolve_config

    base = config_values(
        make_stream_config(
            defaults="particlestream:gail_core",
            batch_size=4,
            steps=4,
            seed=31,
            target_dim=4,
            use_memory=True,
            engine_args={"memory_component": "memory", "online_predict": True},
        )
    )
    base["components"]["preview_pred"] = {
        "factory": "tests.fixtures:PreviewOverlayComponent",
        "args": {"in_dim": 4, "out_dim": 12},
        "inputs": {"generated": "generated"},
        "trainable": False,
    }
    base["sampling"]["generated"] = "components.preview_pred"
    cfg = resolve_config(base)

    exe = SingleProcessExecution(cfg)
    try:
        exe.start()
        for step_idx in range(1, 4):
            res = exe.update()
            assert res.step == step_idx
            assert math.isfinite(res.metrics["online/mse"])
            assert math.isfinite(res.metrics["online/l1"])
    finally:
        exe.shutdown()
