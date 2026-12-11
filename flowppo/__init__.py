"""FlowPPO: PPO-Inspired Coordinatewise Alignment for Deterministic Flows."""

from __future__ import annotations

from flowppo.core.checkpoints import DEFAULT_HF_REPO, DEFAULT_LOCAL_CKPT_DIR, RELEASED_CHECKPOINTS

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_HF_REPO",
    "DEFAULT_LOCAL_CKPT_DIR",
    "RELEASED_CHECKPOINTS",
    "__version__",
]
