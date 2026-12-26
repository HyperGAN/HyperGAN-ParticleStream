"""Federated SingleDeviceIsland and 2-rank Gloo ReplicatedStreamTrainer CPU tests."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from hypergan.config import config_values
from hypergan.distributed_checkpoints import (
    restore_distributed_checkpoint,
    save_distributed_checkpoint,
)
from hypergan.federated.island import SingleDeviceIsland
from hypergan.federated.state import TrainableState
from hypergan.federated.transport import pack_payload, unpack_payload
from hypergan.replicated_worker import create_worker, handle_command
from hypergan_particlestream import ReplicatedStreamTrainer, StreamEngine

from tests.fixtures import make_stream_config


def _roundtrip_wire(ts: TrainableState) -> TrainableState:
    meta, blob = pack_payload(ts.to_wire_dict())
    unpacked = unpack_payload(meta["payload"], meta["tensors"], blob)
    return TrainableState.from_wire_dict(unpacked)


@pytest.mark.parametrize("sync_mode", ["merge", "master", "local"])
def test_federated_single_device_island_sync_modes(sync_mode: str):
    """SingleDeviceIsland federation respects sync_prior_stats in ('merge', 'master', 'local') and keeps mem_state island-local."""
    cfg = make_stream_config(
        defaults="particlestream:gail_core",
        batch_size=4,
        steps=10,
        seed=42,
        use_memory=True,
        engine_args={
            "memory_component": "memory",
            "sync_prior_stats": sync_mode,
        },
    )

    master = SingleDeviceIsland.from_config(cfg)
    worker = SingleDeviceIsland.from_config(cfg)
    try:
        master.start()
        worker.start()
        master.seed_island(0)
        worker.seed_island(1)

        # Handshake metadata must match between Master and Worker.
        m_info = master.federated_info()
        w_info = worker.federated_info()
        assert m_info["config_sha256"] == w_info["config_sha256"]
        assert m_info["model_contract_sha256"] == w_info["model_contract_sha256"]
        assert m_info["frozen_sha256"] == w_info["frozen_sha256"]

        # Master runs 3 local steps (12 obs); Worker runs 2 local steps (8 obs).
        for _ in range(3):
            master.update()
        for _ in range(2):
            worker.update()

        master_mem_before = master.trainer._mem_state.detach().clone()
        worker_mem_before = worker.trainer._mem_state.detach().clone()
        assert not torch.equal(master_mem_before, worker_mem_before)

        master_updates_before = int(master.trainer.prior_manipulator.assignment_updates.item())
        worker_updates_before = int(worker.trainer.prior_manipulator.assignment_updates.item())
        assert master_updates_before == 12
        assert worker_updates_before == 8

        # Extract TrainableState over zero-pickle binary wire codec.
        worker_ts = _roundtrip_wire(worker.extract_trainable_state(include_optimizer=True, include_ema=False))
        if sync_mode == "local":
            assert worker_ts.engine_state is None
            assert worker.extract_engine_sync_state() is None
        else:
            assert isinstance(worker_ts.engine_state, dict)
            # mem_state must NEVER leak into federated sync payloads!
            assert "mem_state" not in worker_ts.engine_state
            assert "mem_state" not in worker_ts.engine_state.get("stats", {})

        # Master accepts Worker's engine sync state (role="master").
        if worker_ts.engine_state is not None:
            master.apply_engine_sync_state(worker_ts.engine_state, role="master", weight=0.5)

        # Master re-extracts reply snapshot and Worker applies it (role="worker").
        master_reply_ts = _roundtrip_wire(master.extract_trainable_state(include_optimizer=True, include_ema=True))
        worker.apply_trainable_state(
            master_reply_ts,
            sync_step=master.step,
            sync_optimizer_mode="master",
            apply_ema=True,
            engine_sync_role="worker",
        )

        # Island-local mem_state MUST remain completely untouched on both islands!
        assert torch.equal(master.trainer._mem_state, master_mem_before)
        assert torch.equal(worker.trainer._mem_state, worker_mem_before)

        m_stats = master.trainer.prior_manipulator.export_stats_state()
        w_stats = worker.trainer.prior_manipulator.export_stats_state()

        if sync_mode == "merge":
            # Master merged Worker (12 + 8 = 20); Worker adopted Master's merged snapshot (20).
            assert m_stats["assignment_updates"] == 20
            assert w_stats["assignment_updates"] == 20
            assert m_stats["feature_count"] == w_stats["feature_count"]
            assert torch.equal(m_stats["feature_centroids"], w_stats["feature_centroids"])
            assert torch.equal(m_stats["assoc_weights"], w_stats["assoc_weights"])
        elif sync_mode == "master":
            # Master kept Master-only stats (12); Worker adopted Master's stats (12).
            assert m_stats["assignment_updates"] == 12
            assert w_stats["assignment_updates"] == 12
            assert torch.equal(m_stats["feature_centroids"], w_stats["feature_centroids"])
            assert torch.equal(m_stats["assoc_weights"], w_stats["assoc_weights"])
        else:
            # Local mode: both kept their own untouched stats (12 and 8).
            assert m_stats["assignment_updates"] == 12
            assert w_stats["assignment_updates"] == 8

        # Both islands continue training cleanly after federated sync!
        assert math.isfinite(master.update().metrics["g_loss"])
        assert math.isfinite(worker.update().metrics["g_loss"])
    finally:
        master.shutdown()
        worker.shutdown()


def test_federated_multi_round_merge_no_double_counting():
    """Multi-round federation (bootstrap + 3 sync rounds) in 'merge' mode has exact visit & RLS counts (zero 2^R double-counting)."""
    cfg = make_stream_config(
        defaults="particlestream:gail_core",
        batch_size=4,
        steps=20,
        seed=42,
        use_memory=True,
        engine_args={
            "memory_component": "memory",
            "sync_prior_stats": "merge",
        },
    )

    master = SingleDeviceIsland.from_config(cfg)
    worker = SingleDeviceIsland.from_config(cfg)
    try:
        master.start()
        worker.start()
        master.seed_island(0)
        worker.seed_island(1)

        # Master warms up for 2 steps (8 obs), then late-joining Worker bootstraps Master's state.
        for _ in range(2):
            master.update()
        bootstrap_ts = _roundtrip_wire(master.extract_trainable_state(include_optimizer=True, include_ema=True))
        worker.apply_trainable_state(
            bootstrap_ts,
            sync_step=master.step,
            sync_optimizer_mode="master",
            apply_ema=True,
            engine_sync_role="worker",
        )
        assert int(worker.trainer.prior_manipulator.assignment_updates.item()) == 8
        assert int(worker.trainer._sync_delta_manipulator.assignment_updates.item()) == 0

        expected_total = 8
        # Run 3 consecutive federated sync rounds (Master 2 steps = 8 obs, Worker 3 steps = 12 obs each round).
        for round_idx in range(1, 4):
            for _ in range(2):
                master.update()
            for _ in range(3):
                worker.update()
            expected_total += 8 + 12  # +20 per round, NEVER doubling previous rounds!

            worker_mem_before = worker.trainer._mem_state.detach().clone()
            master_mem_before = master.trainer._mem_state.detach().clone()

            worker_ts = _roundtrip_wire(worker.extract_trainable_state(include_optimizer=True, include_ema=False))
            assert worker_ts.engine_state["delta_stats"]["assignment_updates"] == 12
            master.apply_engine_sync_state(worker_ts.engine_state, role="master", weight=0.5)

            master_reply = _roundtrip_wire(master.extract_trainable_state(include_optimizer=True, include_ema=True))
            worker.apply_trainable_state(
                master_reply,
                sync_step=master.step,
                sync_optimizer_mode="master",
                apply_ema=True,
                engine_sync_role="worker",
            )

            m_stats = master.trainer.prior_manipulator.export_stats_state()
            w_stats = worker.trainer.prior_manipulator.export_stats_state()
            assert m_stats["assignment_updates"] == expected_total, f"round {round_idx}"
            assert w_stats["assignment_updates"] == expected_total, f"round {round_idx}"
            assert m_stats["assoc_updates"] == expected_total, f"round {round_idx}"
            assert w_stats["assoc_updates"] == expected_total, f"round {round_idx}"
            assert int(m_stats["feature_visits"].sum().item()) == expected_total
            assert int(w_stats["feature_visits"].sum().item()) == expected_total
            assert torch.equal(m_stats["feature_centroids"], w_stats["feature_centroids"])
            assert torch.equal(m_stats["assoc_weights"], w_stats["assoc_weights"])
            assert int(worker.trainer._sync_delta_manipulator.assignment_updates.item()) == 0
            # Island-local mem_state never mutated by sync!
            assert torch.equal(master.trainer._mem_state, master_mem_before)
            assert torch.equal(worker.trainer._mem_state, worker_mem_before)
    finally:
        master.shutdown()
        worker.shutdown()


@pytest.mark.parametrize("sync_mode", ["merge", "master"])
@pytest.mark.parametrize("defaults_preset", ["particlestream:feature_prior", "particlestream:causal_contraction"])
def test_federated_untouched_peer_lazy_context_dim_sync(sync_mode: str, defaults_preset: str):
    """An untouched Master or Worker with lazy context_dim=0 cleanly adopts peer context_dim on sync."""
    e_args: dict[str, Any] = {
        "context_key": "batch.obs",
        "sync_prior_stats": sync_mode,
    }
    if defaults_preset == "particlestream:causal_contraction":
        e_args["prior_manipulator_args"] = {"rff_d_k": 32}
    cfg = make_stream_config(
        defaults=defaults_preset,
        batch_size=4,
        steps=6,
        seed=42,
        obs_dim=8,
        use_memory=False,
        engine_args=e_args,
    )
    is_cc = defaults_preset == "particlestream:causal_contraction"
    expected_one_step_updates = 1 if is_cc else 4

    def _updates(trainer: Any) -> int:
        manip = trainer.prior_manipulator
        if is_cc:
            return int(manip.online_updates.item())
        return int(manip.assignment_updates.item())

    master = SingleDeviceIsland.from_config(cfg)
    worker = SingleDeviceIsland.from_config(cfg)
    try:
        master.start()
        worker.start()
        assert master.trainer.prior_manipulator.context_dim == 0
        assert worker.trainer.prior_manipulator.context_dim == 0

        # Worker steps first -> lazily binds context_dim=8; Master is still untouched at context_dim=0.
        worker.update()
        assert worker.trainer.prior_manipulator.context_dim == 8
        assert master.trainer.prior_manipulator.context_dim == 0

        w_sync = worker.extract_engine_sync_state()
        assert w_sync is not None
        master.apply_engine_sync_state(w_sync, role="master", weight=1.0)
        if sync_mode == "merge":
            assert master.trainer.prior_manipulator.context_dim == 8
            assert _updates(master.trainer) == expected_one_step_updates
        else:
            # In master mode, untouched Master ignores worker sync and lazily binds on its own first step.
            master.update()
            assert master.trainer.prior_manipulator.context_dim == 8

        # Now test an untouched Worker bootstrapping from Master with lazy context_dim=8!
        worker2 = SingleDeviceIsland.from_config(cfg)
        try:
            worker2.start()
            assert worker2.trainer.prior_manipulator.context_dim == 0
            m_sync = master.extract_engine_sync_state()
            assert m_sync is not None
            worker2.apply_engine_sync_state(m_sync, role="worker", weight=1.0)
            assert worker2.trainer.prior_manipulator.context_dim == 8
            assert _updates(worker2.trainer) == expected_one_step_updates
            assert math.isfinite(worker2.update().metrics["g_loss"])
        finally:
            worker2.shutdown()
    finally:
        master.shutdown()
        worker.shutdown()


@pytest.mark.parametrize("sync_mode", ["merge", "master", "local"])
def test_federated_single_device_island_causal_contraction_sync_modes(sync_mode: str):
    """SingleDeviceIsland federation supports causal_contraction in ('merge', 'master', 'local') with synced copy_gate & island-local mem_state."""
    cfg = make_stream_config(
        defaults="particlestream:causal_contraction",
        batch_size=4,
        steps=10,
        seed=42,
        use_memory=True,
        engine_args={
            "memory_component": "memory",
            "sync_prior_stats": sync_mode,
            "prior_manipulator_args": {"rff_d_k": 64},
        },
    )

    master = SingleDeviceIsland.from_config(cfg)
    worker = SingleDeviceIsland.from_config(cfg)
    try:
        master.start()
        worker.start()
        master.seed_island(0)
        worker.seed_island(1)

        m_info = master.federated_info()
        w_info = worker.federated_info()
        assert m_info["config_sha256"] == w_info["config_sha256"]
        assert m_info["model_contract_sha256"] == w_info["model_contract_sha256"]

        # Master runs 3 steps; Worker runs 2 steps.
        for _ in range(3):
            master.update()
        for _ in range(2):
            worker.update()

        master_mem_before = master.trainer._mem_state.detach().clone()
        worker_mem_before = worker.trainer._mem_state.detach().clone()
        assert not torch.equal(master_mem_before, worker_mem_before)

        assert int(master.trainer.prior_manipulator.online_updates.item()) == 3
        assert int(worker.trainer.prior_manipulator.online_updates.item()) == 2

        worker_ts = _roundtrip_wire(worker.extract_trainable_state(include_optimizer=True, include_ema=False))
        if sync_mode == "local":
            assert worker_ts.engine_state is None
            assert worker.extract_engine_sync_state() is None
        else:
            assert isinstance(worker_ts.engine_state, dict)
            assert "mem_state" not in worker_ts.engine_state
            assert "trainable_params" in worker_ts.engine_state

        if worker_ts.engine_state is not None:
            master.apply_engine_sync_state(worker_ts.engine_state, role="master", weight=0.5)

        master_reply_ts = _roundtrip_wire(master.extract_trainable_state(include_optimizer=True, include_ema=True))
        worker.apply_trainable_state(
            master_reply_ts,
            sync_step=master.step,
            sync_optimizer_mode="master",
            apply_ema=True,
            engine_sync_role="worker",
        )

        # Island-local mem_state remains completely untouched on both islands!
        assert torch.equal(master.trainer._mem_state, master_mem_before)
        assert torch.equal(worker.trainer._mem_state, worker_mem_before)

        m_stats = master.trainer.prior_manipulator.export_stats_state()
        w_stats = worker.trainer.prior_manipulator.export_stats_state()
        m_gate = master.trainer.prior_manipulator.copy_gate.copy_gate.weight
        w_gate = worker.trainer.prior_manipulator.copy_gate.copy_gate.weight

        if sync_mode == "merge":
            assert m_stats["online_updates"] == 5
            assert w_stats["online_updates"] == 5
            for ms, ws in zip(m_stats["online_rff_states"], w_stats["online_rff_states"]):
                assert torch.equal(ms, ws)
            assert torch.equal(m_gate, w_gate)
        elif sync_mode == "master":
            assert m_stats["online_updates"] == 3
            assert w_stats["online_updates"] == 3
            for ms, ws in zip(m_stats["online_rff_states"], w_stats["online_rff_states"]):
                assert torch.equal(ms, ws)
            assert torch.equal(m_gate, w_gate)
        else:
            assert m_stats["online_updates"] == 3
            assert w_stats["online_updates"] == 2

        assert math.isfinite(master.update().metrics["g_loss"])
        assert math.isfinite(worker.update().metrics["g_loss"])
    finally:
        master.shutdown()
        worker.shutdown()


def test_federated_multi_round_merge_causal_contraction_no_double_counting():
    """Multi-round federation in 'merge' mode tracks exact online_updates without double-counting for causal_contraction."""
    cfg = make_stream_config(
        defaults="particlestream:causal_contraction",
        batch_size=4,
        steps=20,
        seed=42,
        use_memory=True,
        engine_args={
            "memory_component": "memory",
            "sync_prior_stats": "merge",
            "prior_manipulator_args": {"rff_d_k": 64},
        },
    )
    master = SingleDeviceIsland.from_config(cfg)
    worker = SingleDeviceIsland.from_config(cfg)
    try:
        master.start()
        worker.start()
        master.seed_island(0)
        worker.seed_island(1)

        for _ in range(2):
            master.update()
        bootstrap_ts = _roundtrip_wire(master.extract_trainable_state(include_optimizer=True, include_ema=True))
        worker.apply_trainable_state(
            bootstrap_ts,
            sync_step=master.step,
            sync_optimizer_mode="master",
            apply_ema=True,
            engine_sync_role="worker",
        )
        assert int(worker.trainer.prior_manipulator.online_updates.item()) == 2
        assert int(worker.trainer._sync_delta_manipulator.online_updates.item()) == 0

        expected_total = 2
        for round_idx in range(1, 4):
            for _ in range(2):
                master.update()
            for _ in range(3):
                worker.update()
            expected_total += 2 + 3

            worker_mem_before = worker.trainer._mem_state.detach().clone()
            master_mem_before = master.trainer._mem_state.detach().clone()

            worker_ts = _roundtrip_wire(worker.extract_trainable_state(include_optimizer=True, include_ema=False))
            assert worker_ts.engine_state["delta_stats"]["online_updates"] == 3
            master.apply_engine_sync_state(worker_ts.engine_state, role="master", weight=0.5)

            master_reply = _roundtrip_wire(master.extract_trainable_state(include_optimizer=True, include_ema=True))
            worker.apply_trainable_state(
                master_reply,
                sync_step=master.step,
                sync_optimizer_mode="master",
                apply_ema=True,
                engine_sync_role="worker",
            )

            m_stats = master.trainer.prior_manipulator.export_stats_state()
            w_stats = worker.trainer.prior_manipulator.export_stats_state()
            assert m_stats["online_updates"] == expected_total, f"round {round_idx}"
            assert w_stats["online_updates"] == expected_total, f"round {round_idx}"
            for ms, ws in zip(m_stats["online_rff_states"], w_stats["online_rff_states"]):
                assert torch.equal(ms, ws)
            assert torch.equal(
                master.trainer.prior_manipulator.copy_gate.copy_gate.weight,
                worker.trainer.prior_manipulator.copy_gate.copy_gate.weight,
            )
            assert int(worker.trainer._sync_delta_manipulator.online_updates.item()) == 0
            assert torch.equal(master.trainer._mem_state, master_mem_before)
            assert torch.equal(worker.trainer._mem_state, worker_mem_before)
    finally:
        master.shutdown()
        worker.shutdown()


def _gloo_worker(rank: int, world_size: int, init_file: str, mode: str, out_dir: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        out_path = Path(out_dir)
        execution = {
            "name": "cpu-replicated-gloo",
            "world_size": world_size,
            "nodes": 1,
            "node_rank": 0,
            "ranks_per_node": world_size,
            "rendezvous": "file://",
            "accumulation_steps": 1,
            "global_batch_size": 4,
            "local_batch_size": 2,
            "microbatch_size": 2,
            "aggregation": {
                "strategy": "gradient_allreduce",
                "sync_every_steps": 1,
                "outer_lr": 1.0,
                "outer_momentum": 0.0,
            },
        }

        if mode == "tier1":
            cfg = make_stream_config(
                defaults="particlegan:unified_v22",
                batch_size=4,
                steps=6,
                seed=42,
                use_memory=True,
                engine_args={
                    "stream_recipe": "stateful_unified_v22",
                    "memory_component": "memory",
                    "online_predict": True,
                },
            )
            eng = StreamEngine()
            trainer = eng.create_replicated_trainer(
                cfg,
                world_size=world_size,
                accumulation_steps=1,
                execution=execution,
            )
            assert isinstance(trainer, ReplicatedStreamTrainer)
            rows = []
            for _ in range(3):
                row, _batch = trainer.update()
                assert math.isfinite(row["d_loss"])
                assert math.isfinite(row["g_loss"])
                assert math.isfinite(row["online/mse"])
                assert math.isfinite(row["stream/reset_fraction"])
                rows.append(row)
            assert trainer._mem_state.shape[0] == 2
            torch.save(
                {
                    "replica_digest": trainer._replica_digest(),
                    "mem_state": trainer._mem_state.detach().cpu(),
                    "row": rows[-1],
                },
                out_path / f"rank-{rank}.pt",
            )
        elif mode == "tier2_gathered":
            cfg = make_stream_config(
                defaults="particlestream:gail_core",
                batch_size=4,
                steps=6,
                seed=77,
                use_memory=True,
                engine_args={
                    "memory_component": "memory",
                    "online_predict": True,
                    "all_gather_prior_stats": True,
                },
            )
            run_dir = out_path / "run"
            attempt_dir = run_dir / "attempts" / "att-1"
            if rank == 0:
                attempt_dir.mkdir(parents=True, exist_ok=True)
            dist.barrier()
            context = {
                "run_id": "gloo-stream-run",
                "run_dir": str(run_dir),
                "attempt_id": "att-1",
                "attempt_index": 1,
                "attempt_dir": str(attempt_dir),
            }
            worker_state = create_worker(rank, world_size, config_values(cfg), execution, context)
            trainer = worker_state["trainer"]
            assert isinstance(trainer, ReplicatedStreamTrainer)
            # Run 3 steps through real replicated_worker.handle_command!
            last_res = None
            for _ in range(3):
                last_res = handle_command(worker_state, "update", {})
                assert math.isfinite(last_res["metrics"]["g_loss"])
                assert math.isfinite(last_res["metrics"]["online/mse"])
                assert math.isfinite(last_res["metrics"]["stream/prior_manipulation"])

            # Verify bit-exact replica parity (including manipulator stats!) across ranks.
            trainer._assert_replicas("tier2 post-update")
            stats = trainer.prior_manipulator.export_stats_state()
            assert stats["assignment_updates"] == 12  # 3 steps * global_batch_size 4

            # Verify distributed checkpoint save + restore round-trip!
            ckpt_meta = {
                "run_id": "gloo-stream-run",
                "attempt_id": "att-1",
                "next_sample_sequence": 1,
            }
            ckpt_path = save_distributed_checkpoint(
                run_dir,
                trainer,
                worker_state["batch"],
                ckpt_meta,
            )
            saved_mem = trainer._mem_state.detach().clone()
            saved_updates = int(trainer.prior_manipulator.assignment_updates.item())

            # Take 1 more step, then restore back to step 3 and verify bit-exact recovery!
            trainer.update()
            assert trainer.step == 4
            assert int(trainer.prior_manipulator.assignment_updates.item()) == 16

            restore_distributed_checkpoint(
                run_dir,
                trainer,
                {"run_id": "gloo-stream-run"},
                checkpoint=ckpt_path,
            )
            assert trainer.step == 3
            assert int(trainer.prior_manipulator.assignment_updates.item()) == saved_updates
            assert torch.equal(trainer._mem_state, saved_mem)

            torch.save(
                {
                    "replica_digest": trainer._replica_digest(),
                    "mem_state": trainer._mem_state.detach().cpu(),
                    "stats": stats,
                    "row": last_res["metrics"],
                },
                out_path / f"rank-{rank}.pt",
            )
        elif mode == "tier2_local_only":
            cfg = make_stream_config(
                defaults="particlestream:feature_prior",
                batch_size=4,
                steps=5,
                seed=88,
                use_memory=True,
                engine_args={
                    "memory_component": "memory",
                    "all_gather_prior_stats": False,
                },
            )
            trainer = StreamEngine().create_replicated_trainer(
                cfg,
                world_size=world_size,
                accumulation_steps=1,
                execution=execution,
            )
            for _ in range(2):
                trainer.update()
            stats = trainer.prior_manipulator.export_stats_state()
            assert stats["assignment_updates"] == 4  # 2 steps * B_local=2 (not gathered)
            torch.save({"stats": stats}, out_path / f"rank-{rank}.pt")
        elif mode == "tier2_contraction_gathered":
            cfg = make_stream_config(
                defaults="particlestream:causal_contraction",
                batch_size=4,
                steps=6,
                seed=77,
                use_memory=True,
                engine_args={
                    "memory_component": "memory",
                    "online_predict": True,
                    "all_gather_prior_stats": True,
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
            run_dir = out_path / "run"
            attempt_dir = run_dir / "attempts" / "att-1"
            if rank == 0:
                attempt_dir.mkdir(parents=True, exist_ok=True)
            dist.barrier()
            context = {
                "run_id": "gloo-cc-stream-run",
                "run_dir": str(run_dir),
                "attempt_id": "att-1",
                "attempt_index": 1,
                "attempt_dir": str(attempt_dir),
            }
            worker_state = create_worker(rank, world_size, config_values(cfg), execution, context)
            trainer = worker_state["trainer"]
            assert isinstance(trainer, ReplicatedStreamTrainer)
            gate_w_init = trainer.prior_manipulator.copy_gate.copy_gate.weight.detach().clone()

            last_res = None
            for _ in range(3):
                last_res = handle_command(worker_state, "update", {})
                assert math.isfinite(last_res["metrics"]["g_loss"])
                assert math.isfinite(last_res["metrics"]["online/mse"])
                assert last_res["metrics"]["stream/prior_manipulation"] == 0.0
                assert math.isfinite(last_res["metrics"]["stream/mean_hit"])

            # Verify bit-exact replica parity (shared weights, copy_gate, opt_g, shared RFF S matrices).
            trainer._assert_replicas("tier2 causal_contraction post-update")
            manip = trainer.prior_manipulator
            assert int(manip.online_updates.item()) == 3
            assert manip._online_slot_count == 2  # local_batch_size preserved, never wiped!
            assert not torch.equal(gate_w_init, manip.copy_gate.copy_gate.weight)

            ckpt_meta = {
                "run_id": "gloo-cc-stream-run",
                "attempt_id": "att-1",
                "next_sample_sequence": 1,
            }
            ckpt_path = save_distributed_checkpoint(
                run_dir,
                trainer,
                worker_state["batch"],
                ckpt_meta,
            )
            saved_mem = trainer._mem_state.detach().clone()
            saved_gate = manip.copy_gate.copy_gate.weight.detach().clone()
            saved_rff = [st.detach().clone() for st in manip._online_rff_states]

            trainer.update()
            assert trainer.step == 4
            assert int(manip.online_updates.item()) == 4

            restore_distributed_checkpoint(
                run_dir,
                trainer,
                {"run_id": "gloo-cc-stream-run"},
                checkpoint=ckpt_path,
            )
            assert trainer.step == 3
            assert int(manip.online_updates.item()) == 3
            assert torch.equal(trainer._mem_state, saved_mem)
            assert torch.equal(manip.copy_gate.copy_gate.weight, saved_gate)
            for s_exp, s_act in zip(saved_rff, manip._online_rff_states):
                assert torch.equal(s_exp, s_act)

            shared_rff_s = [
                mem.unpack_state(st)[0].detach().cpu()
                for mem, st in zip(manip.rff_bank, manip._online_rff_states)
            ]
            torch.save(
                {
                    "replica_digest": trainer._replica_digest(),
                    "mem_state": trainer._mem_state.detach().cpu(),
                    "scan_state": manip._online_scan_state.detach().cpu(),
                    "gate_weight": manip.copy_gate.copy_gate.weight.detach().cpu(),
                    "shared_rff_s": shared_rff_s,
                    "online_updates": int(manip.online_updates.item()),
                },
                out_path / f"rank-{rank}.pt",
            )
        elif mode == "tier2_contraction_local_only":
            cfg = make_stream_config(
                defaults="particlestream:causal_contraction",
                batch_size=4,
                steps=5,
                seed=88,
                use_memory=True,
                engine_args={
                    "memory_component": "memory",
                    "all_gather_prior_stats": False,
                    "prior_manipulator_args": {"rff_d_k": 64},
                },
            )
            trainer = StreamEngine().create_replicated_trainer(
                cfg,
                world_size=world_size,
                accumulation_steps=1,
                execution=execution,
            )
            for _ in range(3):
                trainer.update()
            trainer._assert_replicas("tier2 causal_contraction local_only")
            manip = trainer.prior_manipulator
            shared_rff_s = [
                mem.unpack_state(st)[0].detach().cpu()
                for mem, st in zip(manip.rff_bank, manip._online_rff_states)
            ]
            torch.save(
                {
                    "replica_digest": trainer._replica_digest(),
                    "gate_weight": manip.copy_gate.copy_gate.weight.detach().cpu(),
                    "shared_rff_s": shared_rff_s,
                    "online_updates": int(manip.online_updates.item()),
                },
                out_path / f"rank-{rank}.pt",
            )
        else:
            raise ValueError(f"Unknown mode {mode!r}")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize(
    "mode",
    [
        "tier1",
        "tier2_gathered",
        "tier2_local_only",
        "tier2_contraction_gathered",
        "tier2_contraction_local_only",
    ],
)
def test_replicated_stream_trainer_gloo_2rank(tmp_path: Path, mode: str):
    """2-rank Gloo ReplicatedStreamTrainer verifies gradient sync, rank-local mem_state, all_gather_prior_stats, and distributed checkpoint/resume."""
    init_file = tmp_path / f"gloo_{mode}.init"
    out_dir = tmp_path / f"out_{mode}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tests_parent = str(Path(__file__).resolve().parent.parent)
    added_sys_path = tests_parent not in sys.path
    if added_sys_path:
        sys.path.insert(0, tests_parent)
    try:
        mp.spawn(
            _gloo_worker,
            args=(2, str(init_file), mode, str(out_dir)),
            nprocs=2,
            join=True,
        )
    finally:
        if added_sys_path and tests_parent in sys.path:
            sys.path.remove(tests_parent)

    r0 = torch.load(out_dir / "rank-0.pt", map_location="cpu", weights_only=False)
    r1 = torch.load(out_dir / "rank-1.pt", map_location="cpu", weights_only=False)

    if mode == "tier1":
        assert r0["replica_digest"] == r1["replica_digest"]
        assert r0["mem_state"].shape == (2, r0["mem_state"].shape[1])
        assert not torch.equal(r0["mem_state"], r1["mem_state"])
    elif mode == "tier2_gathered":
        # Shared weights + GAIL manipulator stats must be BIT-IDENTICAL across ranks!
        assert r0["replica_digest"] == r1["replica_digest"]
        assert r0["stats"]["assignment_updates"] == 12
        assert r1["stats"]["assignment_updates"] == 12
        assert torch.equal(r0["stats"]["feature_centroids"], r1["stats"]["feature_centroids"])
        assert torch.equal(r0["stats"]["context_keys"], r1["stats"]["context_keys"])
        assert torch.equal(r0["stats"]["assoc_weights"], r1["stats"]["assoc_weights"])
        # Rank-local episode memory states remain distinct per rank!
        assert not torch.equal(r0["mem_state"], r1["mem_state"])
    elif mode == "tier2_local_only":
        assert r0["stats"]["assignment_updates"] == 4
        assert r1["stats"]["assignment_updates"] == 4
    elif mode == "tier2_contraction_gathered":
        assert r0["replica_digest"] == r1["replica_digest"]
        assert r0["online_updates"] == 3 and r1["online_updates"] == 3
        assert torch.equal(r0["gate_weight"], r1["gate_weight"])
        for s0, s1 in zip(r0["shared_rff_s"], r1["shared_rff_s"]):
            assert torch.equal(s0, s1)
            assert float(s0.abs().sum().item()) > 0.0
        # Rank-local episode states remain distinct per rank!
        assert not torch.equal(r0["mem_state"], r1["mem_state"])
        assert not torch.equal(r0["scan_state"], r1["scan_state"])
    elif mode == "tier2_contraction_local_only":
        # Shared copy_gate weights remain bit-identical via opt_g gradient all-reduce,
        # while rank-local RFF S matrices diverge when all_gather_prior_stats=False.
        assert r0["replica_digest"] == r1["replica_digest"]
        assert r0["online_updates"] == 3 and r1["online_updates"] == 3
        assert torch.equal(r0["gate_weight"], r1["gate_weight"])
        assert not torch.equal(r0["shared_rff_s"][0], r1["shared_rff_s"][0])
