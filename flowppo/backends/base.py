"""Abstract deterministic rectified-flow backend interface for FlowPPO."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
import torch


class FlowPPOBackend(ABC):
    """Backend contract decoupling FlowPPO's core algorithm from specific DiT architectures."""

    @abstractmethod
    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        """Return trainable LoRA or policy parameters."""

    @abstractmethod
    def rollout_with_anchor(self, prompts: list[str], *, anchor_step: int, seed: int) -> dict[str, Any]:
        """Execute deterministic ODE rollout and cache `(x_k, mu_ref, x_next_ref, z_end, sigma_k, sigma_next, conditioning)`."""

    @abstractmethod
    def continue_from_next(self, x_next: torch.Tensor, next_step: int, conditioning: Any) -> torch.Tensor:
        """Integrate remaining deterministic Euler steps `next_step ... K-1` from `x^a_{k+1}` without gradients."""

    @abstractmethod
    def clean_prediction(self, x_k: torch.Tensor, sigma_k: float, conditioning: Any) -> torch.Tensor:
        """Evaluate differentiable clean-latent prediction `mu_theta(x_k, sigma_k, c)` during local PPO steps."""

    @abstractmethod
    def terminal_reward_and_grad(self, z_end: torch.Tensor, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode `z_end` and differentiate only through frozen VAE + reward model to obtain `(R, dR/dz)`."""

    @abstractmethod
    def forward_reward(self, z_end: torch.Tensor, prompts: list[str]) -> torch.Tensor:
        """Decode `z_end` and evaluate forward-only terminal reward `R(z_end, c)` without autograd."""

    @abstractmethod
    def save_checkpoint(self, output_dir: Path) -> None:
        """Persist trainable adapter weights to `output_dir`."""
