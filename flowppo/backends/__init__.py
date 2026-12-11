"""FlowPPO model backends (`toy`, `sd35m`, `zimage`)."""

from __future__ import annotations

import torch
from flowppo.backends.base import FlowPPOBackend
from flowppo.backends.toy import ToyFlowBackend
from flowppo.core.config import FlowPPOConfig


def build_backend(config: FlowPPOConfig, device: str | torch.device | None = None) -> FlowPPOBackend:
    if config.model.backbone == "toy":
        return ToyFlowBackend(config, device=device or "cpu")
    target = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if config.model.backbone == "sd35m":
        from flowppo.backends.sd35_diffusers import SD35DiffusersBackend

        return SD35DiffusersBackend(config, device=target)
    if config.model.backbone == "zimage":
        from flowppo.backends.zimage_diffusers import ZImageDiffusersBackend

        return ZImageDiffusersBackend(config, device=target)
    raise ValueError(f"Unknown FlowPPO backbone {config.model.backbone!r}")


__all__ = ["FlowPPOBackend", "ToyFlowBackend", "build_backend"]
