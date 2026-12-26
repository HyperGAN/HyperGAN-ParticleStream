"""HyperGAN engine plugin for ParticleStream stateful sequential and online training.

Top-level imports are strictly Torch-free so HyperGAN's CLI entry-point
discovery and ``hypergan validate`` never load PyTorch.
"""
from __future__ import annotations

from typing import Any

from .engine import StreamEngine

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "StreamEngine",
    "StreamTrainer",
    "ReplicatedStreamTrainer",
]


def __getattr__(name: str) -> Any:
    if name == "StreamTrainer":
        from .trainer import StreamTrainer

        return StreamTrainer
    if name == "ReplicatedStreamTrainer":
        from .replicated import ReplicatedStreamTrainer

        return ReplicatedStreamTrainer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
