# HyperGAN-ParticleStream

HyperGAN trainer-level engine plugin (`particlestream`) bringing ParticleStream's stateful sequential episode memory, pre-update online prediction metrics, and domain-agnostic conditional prior manipulators to HyperGAN workflows without leaking episode or memory semantics into HyperGAN core.

## Installation

```bash
pip install hypergan-particlestream
```

Installing `hypergan-particlestream` registers the `particlestream` engine under the `hypergan.engines` entry-point group (`particlestream = "hypergan_particlestream:StreamEngine"`). Requires `hypergan>=2.10.1,<3` and `particlestream>=0.5.0` (targeting ParticleGAN `0.20.1` / `unified_v22`).

## Features

- **Strictly Torch-free CLI & Config Validation**: `StreamEngine.resolve_defaults`, `validate_engine_args`, and `metric_definitions` never import PyTorch so `hypergan validate` remains fast and lightweight.
- **Any Batch Size (`B >= 1`) Lockstep Episode Slots**: Single-stream (`B=1`) and vectorized parallel-episode (`B>1`) training with detached per-slot `mem_state[B, ...]` and selective per-slot `episode_reset[B]` (or `episode_id` transition) resets.
- **Tier 1 & Tier 2 Recipes**:
  - **Tier 1**: Run any ParticleGAN recipe (`unified_v22`, `unified_v21`, `unified_v20`, `bcap_adam`, etc.) with functional episode memory and pre-update `online_predict` metrics.
  - **Tier 2**: Activate `VectorFeatureConditionalPrior` (`feature_prior`), `VectorGAILConditionalPrior` (`gail_core`), or the strictly pure-adversarial `VectorCausalContractionPrior` (`causal_contraction`, combining causal decay-reset scans, multi-scale zero-norm RFF Delta-Rule memory, `StickBreakingCopyGate`, self-regulating Dirac thermostat, and `clean_d_self_g` rollout contraction) via `ManipulatedPrior` (defaulting to `unified_v22`) while preserving unwrapped base storage priors for HyperGAN EMA bundles, previews, and interval evaluations.
- **Bit-Exact Checkpointing & Elastic Resume**: Persists detached `mem_state`, episode tracking, online-prediction RNG, and prior manipulator state under HyperGAN's `engine_state` hook.
- **Federated & Synchronized Multi-GPU**:
  - Federated islands (`SingleDeviceIsland` / `ReplicatedIsland`) support `sync_prior_stats` in `("merge", "master", "local")` with incremental multi-round delta tracking and strictly island-local `mem_state`.
  - Synchronized multi-GPU (`ReplicatedStreamTrainer`) keeps rank-local `mem_state[B_local, ...]`, reduces gradients on shared parameters, and `all_gather`s `(contexts, features)` when `all_gather_prior_stats = true` for bit-exact manipulator parity across ranks.

## Usage

Orthogonal combination (`particlegan:unified_v22` defaults + `particlestream` engine):

```toml
format = "hypergan-model/1"
defaults = "particlegan:unified_v22"

[engine]
name = "particlestream"

[engine.args]
stream_recipe = "stateful_unified_v22"
memory_component = "memory"
episode_reset_key = "episode_reset"
online_predict = true
sync_prior_stats = "merge"
all_gather_prior_stats = true
```

Or resolve a full ParticleStream preset directly (for example `gail_core` or `causal_contraction`):

```toml
format = "hypergan-model/1"
defaults = "particlestream:causal_contraction"

[engine]
name = "particlestream"

[engine.args]
memory_component = "memory"
online_predict = true
sync_prior_stats = "merge"
all_gather_prior_stats = true
```

## Engine Arguments (`[engine.args]`)

| Key | Default | Description |
| --- | --- | --- |
| `stream_recipe` | `null` | Named preset from `particlestream.list_stream_recipes()` (default `stateful_unified_v22`, plus `fast_weight_unified_v22`, `feature_prior`, `gail_core`, `causal_contraction`, `stateful_unified_v21`, `stateful_unified_v20`, `stateful_bcap_adam`, etc.) |
| `prior_manipulator` | inherited / `"none"` | `"none"`, `"feature"` / `"vector_feature"`, `"gail"` / `"vector_gail"`, or `"causal_contraction"` / `"vector_causal_contraction"` |
| `prior_manipulator_args` | `{}` | Optional keyword overrides forwarded to `Vector*ConditionalPrior` / `VectorCausalContractionPrior` |
| `memory_component` | `null` | Component name in `[networks]`/`[components]` implementing functional memory |
| `mem_state_key` | `"mem_state"` | Batch key injected with detached packed `Tensor[B, state_dim]` |
| `episode_reset_key` | `"episode_reset"` | Batch key for `BoolTensor[B]` per-slot episode resets |
| `episode_id_key` | `"episode_id"` | Fallback batch key for automatic per-slot episode transition detection |
| `target_key` | `"real"` | Batch key holding the target tensor for prior manipulation / `online_predict` |
| `context_key` | `null` | Optional batch key or `components.<name>[.<field>]` path for Tier 2 conditioning context |
| `online_predict` | `false` | Run detached, RNG-isolated pre-update prediction emitting `online/*` metrics |
| `online_predict_use_ema` | `false` | Use `ema_graph` / `ema_prior` instead of live modules for `online_predict` |
| `sync_prior_stats` | `"merge"` | Federated sync mode: `"merge"`, `"master"`, or `"local"` |
| `all_gather_prior_stats` | `true` | All-gather `(contexts, features)` across ranks in `ReplicatedStreamTrainer` |
| `reconstruction_weight` | `null` | Optional shorthand override for `PriorManipulator` reconstruction weight |
| `reconstruction_loss` | `null` | Optional shorthand override: `"mse"`, `"l1"`, `"binary_cross_entropy"`, `"none"` |
