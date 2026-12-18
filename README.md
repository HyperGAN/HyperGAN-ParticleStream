# HyperGAN-ParticleStream

HyperGAN trainer-level engine plugin (`particlestream`) bringing ParticleStream's stateful sequential episode memory, online prediction metrics, and domain-agnostic conditional prior manipulators to HyperGAN workflows without leaking episode or memory semantics into HyperGAN core.

## Installation

```bash
pip install hypergan-particlestream
```

Installing `hypergan-particlestream` registers the `particlestream` engine under the `hypergan.engines` entry point group.

## Usage

In a `hypergan-model/1` TOML config:

```toml
schema = "hypergan-model/1"
defaults = "particlegan:unified_v20"

[engine]
name = "particlestream"

[engine.args]
stream_recipe = "stateful_unified_v20"
memory_component = "memory"
episode_reset_key = "episode_reset"
online_predict = true
sync_prior_stats = "merge"
all_gather_prior_stats = true
```

Or resolve stream defaults directly:

```toml
schema = "hypergan-model/1"
defaults = "particlestream:gail_core"

[engine]
name = "particlestream"
```
