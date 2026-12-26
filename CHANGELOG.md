# Changelog

All notable changes to `hypergan-particlestream` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-26

### Added
- Full support for `ParticleStream 0.5.0`'s strictly pure-adversarial `VectorCausalContractionPrior` and `causal_contraction` recipe preset (`defaults = "particlestream:causal_contraction"` and `prior_manipulator = "causal_contraction"` / `"vector_causal_contraction"`):
  - Strictly Torch-free config resolution, validation (rejecting nonzero `reconstruction_weight`, non-`"none"` `reconstruction_loss`, and unsafe `contraction_mode` values at `hypergan validate` time), and Observatory metric definitions (`stream/mean_hit`, `stream/copy_weight`, `stream/thermostat_p_drop`, `stream/self_feed_steps`).
  - Automatic registration of `StickBreakingCopyGate` trainable parameters in `opt_g` (`role = "router"`, using HyperGAN/ParticleGAN's Law 5 single-backward `backward_with_protected` fast path when `has_regularizer` is `False`) plus a dedicated fallback optimizer for lazily bound `context_dim` runs so checkpoint and federated optimizer schemas stay invariant.
  - Full `episode_reset` and `fake_d` propagation to `VectorCausalContractionPrior.commit_observations(...)`, RNG-isolated `online_predict=True` without diagnostic buffer side effects, bit-exact checkpoint/resume (preserving `_routing_gen` and `_thermostat_gen` RNG streams), and elastic cross-topology batch-size resume (`B=4 -> B=2`) that pools learned RFF associative matrices across slots while resetting per-slot episode traces.
  - Federated `SingleDeviceIsland` synchronization (`merge`, `master`, `local`) with multi-round delta tracking (`online_updates` + `trainable_params` sync, zero double-counting, island-local `mem_state`) and 2-rank Gloo `ReplicatedStreamTrainer` parity (cross-rank `StickBreakingCopyGate` gradient AllReduce and per-bank RFF `S`-matrix averaging with rank-local episode traces).
- Expanded CPU test suite covering Torch-free `causal_contraction` defaults/validation, `StreamTrainer` training (`B=1` and `B=4`), `StickBreakingCopyGate` pure-adversarial updates, `online_predict` bit-exact RNG isolation, bit-exact checkpoint/resume, elastic cross-topology batch-size adaptation, lazy `context_dim` binding, EMA bundle/preview/eval snapshots, federated multi-round sync (`merge`/`master`/`local`), and 2-rank Gloo `ReplicatedStreamTrainer` parity.

### Changed
- Upgraded package dependency pins to `hypergan>=2.10.1,<3` and `particlestream>=0.5.0`, targeting `ParticleGAN 0.20.1` (`unified_v22`).

## [0.1.0] - 2026-12-23

### Added
- `StreamEngine` (`hypergan_particlestream.engine`) implementing HyperGAN's `hypergan.engine.Engine` protocol and registered under the `hypergan.engines` entry-point group as `particlestream = "hypergan_particlestream:StreamEngine"`.
  - Strictly Torch-free `resolve_defaults(preset)`, `validate_engine_args(args, config)`, and `metric_definitions(config)` supporting both `defaults = "particlestream[:<preset>]"` (defaulting to `stateful_unified_v22`, plus `fast_weight_unified_v22`, `feature_prior`, `gail_core`, `stateful_unified_v21`, `stateful_unified_v20`, `stateful_bcap_adam`) and orthogonal `defaults = "particlegan:<preset>"` + `[engine] name = "particlestream"`.
- `StreamTrainer` (`hypergan_particlestream.trainer`) supporting any `batch_size = B >= 1` concurrent episode slots:
  - Detached per-slot functional memory state (`mem_state[B, ...]`) management with selective `episode_reset[B]` and `episode_id`-transition reset detection (zero mutable buffers on memory modules).
  - Tier 1 stateful sequential GAN training on top of any HyperGAN/ParticleGAN recipe (`unified_v22`, `unified_v21`, `unified_v20`, `bcap_adam`, etc., including `stateful_unified_v22` and `fast_weight_unified_v22`) and Tier 2 `ManipulatedPrior` wrapping for `VectorFeatureConditionalPrior` (`feature_prior`) and `VectorGAILConditionalPrior` (`gail_core`) while keeping `prior` / `ema_prior` as clean base storage priors compatible with `artifacts.save_bundle`, `preview_worker`, and `evaluation_snapshot`.
  - RNG-isolated, strictly detached pre-update `online_predict=True` resolving the primary adversarial fake output and emitting `online/mse`, `online/l1`, and `online/reset_fraction` metrics.
  - Portable `extra_state_dict()` / `load_extra_state_dict()` for bit-exact checkpoint/resume and elastic cross-topology batch-size adaptation.
  - Federated `extract_engine_sync_state()` / `apply_engine_sync_state()` supporting `sync_prior_stats` in `("merge", "master", "local")` with incremental delta tracking (zero multi-round double-counting), lazy `context_dim` binding on untouched peers, and strictly island-local `mem_state`.
- `ReplicatedStreamTrainer` (`hypergan_particlestream.replicated`) for synchronized multi-GPU / multi-node stream training compatible with HyperGAN's `replicated_worker`, `distributed_checkpoints`, and `ReplicatedIsland`, with rank-local `mem_state[B_local, ...]`, gradient AllReduce on shared parameters, and `all_gather_prior_stats=True` for bit-exact multi-rank manipulator parity.
- Package dependency pins `hypergan>=2.9.0,<3` and `particlestream>=0.4.0` targeting ParticleGAN `0.20.0` (`unified_v22`).
- Comprehensive CPU test suite (`tests/test_engine_config.py`, `tests/test_stream_trainer.py`, `tests/test_federated_and_replicated.py`, 30 tests) covering Torch-free CLI `hypergan validate`, `B=1` and `B=4` staggered resets, Tier 1 (`unified_v22` + `unified_v20`/`unified_v21` backward compatibility) & Tier 2 (`feature_prior`, `gail_core`) recipes, `online_predict` with preview overlays, checkpoint/resume, EMA bundle export/preview/eval snapshots, multi-round & lazy-context `SingleDeviceIsland` federation, and 2-rank Gloo `ReplicatedStreamTrainer`.
