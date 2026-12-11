"""Lightweight deterministic rectified-flow toy backend for CPU/GPU smoke testing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import torch

from flowppo.backends.base import FlowPPOBackend
from flowppo.core.config import FlowPPOConfig
from flowppo.core.surrogate import clean_prediction, euler_action_step
from flowppo.rewards.evaluators import RewardEvaluator


class _ToyVelocityNet(torch.nn.Module):
    def __init__(self, channels: int = 4, cond_dim: int = 8) -> None:
        super().__init__()
        self.cond_proj = torch.nn.Linear(cond_dim, channels, bias=False)
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(channels + 1, 16, kernel_size=3, padding=1),
            torch.nn.SiLU(),
            torch.nn.Conv2d(16, channels, kernel_size=3, padding=1),
        )
        # LoRA-style low-rank residual adapter on clean velocity output
        self.lora_down = torch.nn.Conv2d(channels, 4, kernel_size=1, bias=False)
        self.lora_up = torch.nn.Conv2d(4, channels, kernel_size=1, bias=False)
        torch.nn.init.zeros_(self.lora_up.weight)
        for p in self.cond_proj.parameters():
            p.requires_grad_(False)
        for p in self.net.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor, sigma: float, cond: torch.Tensor) -> torch.Tensor:
        sigma_plane = torch.full((x.shape[0], 1, x.shape[2], x.shape[3]), float(sigma), device=x.device, dtype=x.dtype)
        bias = self.cond_proj(cond).unsqueeze(-1).unsqueeze(-1)
        base_v = self.net(torch.cat([x + bias, sigma_plane], dim=1))
        return base_v + self.lora_up(self.lora_down(x + bias))


class ToyFlowBackend(FlowPPOBackend):
    """Self-contained rectified-flow toy model for instant verification of Algorithm 1."""

    def __init__(self, config: FlowPPOConfig, device: str | torch.device = "cpu") -> None:
        self.config = config
        self.device = torch.device(device)
        torch.manual_seed(config.schedule.seed)
        self.model = _ToyVelocityNet().to(self.device)
        self.evaluator = RewardEvaluator(config.data.reward, device=self.device)
        steps = config.model.num_inference_steps
        self.sigmas = torch.linspace(1.0, 0.0, steps + 1).tolist()

    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]

    def _encode_prompts(self, prompts: list[str]) -> torch.Tensor:
        rows = []
        for p in prompts:
            vals = [((ord(ch) * (idx + 1)) % 97) / 97.0 - 0.5 for idx, ch in enumerate((p + "flowppo")[:8])]
            rows.append(vals)
        return torch.tensor(rows, device=self.device, dtype=torch.float32)

    def _decode_rgb(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(z[:, :3])

    @torch.no_grad()
    def rollout_with_anchor(self, prompts: list[str], *, anchor_step: int, seed: int) -> dict[str, Any]:
        self.model.eval()
        cond = self._encode_prompts(prompts)
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        side = max(8, int(self.config.model.resolution))
        state = torch.randn((len(prompts), 4, side, side), generator=gen, device=self.device, dtype=torch.float32)

        x_k = mu_ref = x_next_ref = None
        for step in range(self.config.model.num_inference_steps):
            sigma = float(self.sigmas[step])
            sigma_next = float(self.sigmas[step + 1])
            vel = self.model(state, sigma, cond)
            mu = clean_prediction(state, sigma, vel)
            next_state = euler_action_step(state, sigma, sigma_next, mu) if sigma_next > 0.0 else mu
            if step == anchor_step:
                x_k = state.clone()
                mu_ref = mu.clone()
                x_next_ref = next_state.clone()
            state = next_state

        assert x_k is not None and mu_ref is not None and x_next_ref is not None
        return {
            "x_k": x_k,
            "mu_ref": mu_ref,
            "x_next_ref": x_next_ref,
            "z_end": state,
            "sigma_k": float(self.sigmas[anchor_step]),
            "sigma_next": float(self.sigmas[anchor_step + 1]),
            "conditioning": cond,
        }

    @torch.no_grad()
    def continue_from_next(self, x_next: torch.Tensor, next_step: int, conditioning: Any) -> torch.Tensor:
        state = x_next
        for step in range(next_step, self.config.model.num_inference_steps):
            sigma = float(self.sigmas[step])
            sigma_next = float(self.sigmas[step + 1])
            vel = self.model(state, sigma, conditioning)
            mu = clean_prediction(state, sigma, vel)
            state = euler_action_step(state, sigma, sigma_next, mu) if sigma_next > 0.0 else mu
        return state

    def clean_prediction(self, x_k: torch.Tensor, sigma_k: float, conditioning: Any) -> torch.Tensor:
        vel = self.model(x_k, float(sigma_k), conditioning)
        return clean_prediction(x_k, float(sigma_k), vel)

    def terminal_reward_and_grad(self, z_end: torch.Tensor, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        z_req = z_end.detach().float().requires_grad_(True)
        with torch.enable_grad():
            images = self._decode_rgb(z_req)
            rewards = self.evaluator.score(images, prompts, training_scale=True)
            grad_z = torch.autograd.grad(rewards.sum(), z_req, create_graph=False)[0]
        return rewards.detach(), grad_z.detach()

    @torch.no_grad()
    def forward_reward(self, z_end: torch.Tensor, prompts: list[str]) -> torch.Tensor:
        images = self._decode_rgb(z_end.float())
        return self.evaluator.score(images, prompts, training_scale=True)

    def save_checkpoint(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().cpu() for k, v in self.model.state_dict().items() if "lora_" in k}
        torch.save(state, output_dir / "toy_lora.pt")
        (output_dir / "adapter_config.json").write_text(
            json.dumps({"backbone": "toy", "peft_type": "LORA", "r": 4}, indent=2) + "\n",
            encoding="utf-8",
        )
