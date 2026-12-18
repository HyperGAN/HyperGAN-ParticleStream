# Changelog

All notable changes to `hypergan-particlestream` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `StreamEngine` (`hypergan_particlestream.engine`) implementing HyperGAN's `hypergan.engine.Engine` protocol and registered under the `hypergan.engines` entry-point group as `particlestream = "hypergan_particlestream:StreamEngine"`.
  - Strictly Torch-free `resolve_defaults(preset)`, `validate_engine_args(args, config)`, and `metric_definitions(config)` supporting both `defaults = "particlestream[:<preset>]"` and orthogonal `defaults = "particlegan:<preset>"` + `[engine] name = "particlestream"`.
- `StreamTrainer` (`hypergan_particlestream.trainer`) supporting any `batch_size = B >= 1` concurrent episode slots:
  - Detached per-slot functional memory state (`mem_state[B, ...]`) management with selective `episode_reset[B]` and `episode_id`-transition reset detection (zero mutable buffers on memory modules).
  - Tier 1 stateful sequential GAN training on top of any HyperGAN/ParticleGAN recipe (`unified_v20`, `bcap_adam`, etc.) and Tier 2 `ManipulatedPrior` wrapping for `VectorFeatureConditionalPrior` and `VectorGAILConditionalPrior` while keeping `prior` / `ema_prior` as clean base storage priors compatible with `artifacts.save_bundle`, `preview_worker`, and `evaluation_snapshot`.
  - RNG-isolated, strictly detached pre-update `online_predict=True` resolving the primary adversarial fake output and emitting `online/mse`, `online/l1`, and `online/reset_fraction` metrics.
  - Portable `extra_state_dict()` / `load_extra_state_dict()` for bit-exact checkpoint/resume and elastic cross-topology batch-size adaptation.
  - Federated `extract_engine_sync_state()` / `apply_engine_sync_state()` supporting `sync_prior_stats` in `("merge", "master", "local")` with incremental delta tracking (zero multi-round double-counting), lazy `context_dim` binding on untouched peers, and strictly island-local `mem_state`.
- `ReplicatedStreamTrainer` (`hypergan_particlestream.replicated`) for synchronized multi-GPU / multi-node stream training compatible with HyperGAN's `replicated_worker`, `distributed_checkpoints`, and `ReplicatedIsland`, with rank-local `mem_state[B_local, ...]`, gradient AllReduce on shared parameters, and `all_gather_prior_stats=True` for bit-exact multi-rank manipulator parity.
- Package dependency pins `hypergan>=2.7.0,<3` and `particlestream>=0.2.0`.
- Comprehensive CPU test suite (`tests/test_engine_config.py`, `tests/test_stream_trainer.py`, `tests/test_federated_and_replicated.py`, 28 tests) covering Torch-free CLI `hypergan validate`, `B=1` and `B=4` staggered resets, Tier 1 & Tier 2 recipes, `online_predict` with preview overlays, checkpoint/resume, EMA bundle export/preview/eval snapshots, multi-round & lazy-context `SingleDeviceIsland` federation, and 2-rank Gloo `ReplicatedStreamTrainer`.
