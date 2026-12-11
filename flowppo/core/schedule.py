"""Online micro-group synchronization, EMA warmup, and Algorithm 1 training loop."""

from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path
import time
import torch

from flowppo.core.config import FlowPPOConfig
from flowppo.core.objective import coordinatewise_dual_clip_loss
from flowppo.core.probing import (
    antithetic_actions,
    continuation_reward_gap,
    probe_radius,
    rms_advantages,
    unit_terminal_direction,
)
from flowppo.core.surrogate import (
    DEFAULT_CALIBRATED_VARIANCE,
    anchored_next_state,
    calibrate_tweedie_scale,
    hutchinson_trace_variance,
)


def ema_decay_at_step(optimizer_step: int, max_decay: float = 0.9) -> float:
    """Paper EMA warmup schedule min((1 + t) / (10 + t), 0.9) (Appendix B)."""
    if optimizer_step < 0:
        raise ValueError(f"optimizer_step must be >= 0, got {optimizer_step}")
    return min((1.0 + float(optimizer_step)) / (10.0 + float(optimizer_step)), float(max_decay))


class EMAWeights:
    """Float32 exponential moving average over trainable parameters."""

    def __init__(self, parameters: Iterable[torch.nn.Parameter], max_decay: float = 0.9) -> None:
        self._params = [p for p in parameters if p.requires_grad]
        if not self._params:
            raise ValueError("EMAWeights requires at least one trainable parameter")
        self.max_decay = float(max_decay)
        self.step_count = 0
        self.shadow = [p.detach().float().clone() for p in self._params]

    @torch.no_grad()
    def update(self) -> float:
        decay = ema_decay_at_step(self.step_count, self.max_decay)
        for s, p in zip(self.shadow, self._params):
            s.mul_(decay).add_(p.detach().float(), alpha=1.0 - decay)
        self.step_count += 1
        return decay

    @torch.no_grad()
    def copy_to_model(self) -> list[torch.Tensor]:
        backup = [p.detach().clone() for p in self._params]
        for s, p in zip(self.shadow, self._params):
            p.copy_(s.to(dtype=p.dtype, device=p.device))
        return backup

    @torch.no_grad()
    def restore(self, backup: list[torch.Tensor]) -> None:
        for b, p in zip(backup, self._params):
            p.copy_(b.to(dtype=p.dtype, device=p.device))


def load_prompt_pool(path: str | Path) -> list[str]:
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Prompt file {path} is empty")
    return lines


class FlowPPOTrainer:
    """Algorithm 1: Online micro-group synchronized FlowPPO trainer."""

    def __init__(self, config: FlowPPOConfig, backend) -> None:
        self.config = config
        self.backend = backend
        self.optimizer = torch.optim.AdamW(
            self.backend.trainable_parameters(),
            lr=config.schedule.learning_rate,
            betas=config.schedule.adam_betas,
            weight_decay=config.schedule.weight_decay,
            eps=1e-8,
        )
        self.ema = EMAWeights(self.backend.trainable_parameters(), max_decay=config.schedule.ema_max_decay)

    def resolve_variance(self, prompts: list[str]) -> float:
        if self.config.surrogate.calibrated_variance is not None:
            return float(self.config.surrogate.calibrated_variance)
        defaults = DEFAULT_CALIBRATED_VARIANCE.get(self.config.model.backbone, {})
        if self.config.model.anchor_step in defaults and self.config.surrogate.hutchinson_samples <= 0:
            return float(defaults[self.config.model.anchor_step])

        m = max(1, int(self.config.surrogate.hutchinson_samples))
        cal_prompts = [prompts[i % len(prompts)] for i in range(m)]
        gen = torch.Generator(device="cpu").manual_seed(self.config.schedule.seed)
        cache = self.backend.rollout_with_anchor(
            cal_prompts,
            anchor_step=self.config.model.anchor_step,
            seed=self.config.schedule.seed,
        )
        estimates = hutchinson_trace_variance(
            lambda x_in: self.backend.clean_prediction(x_in, cache["sigma_k"], cache["conditioning"]),
            cache["x_k"],
            cache["sigma_k"],
            generator=gen.to(cache["x_k"].device) if cache["x_k"].is_cuda else gen,
        )
        return calibrate_tweedie_scale(estimates)

    def train(self) -> list[dict]:
        prompts = load_prompt_pool(self.config.data.train_prompts)
        out_dir = Path(self.config.data.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        variance = self.resolve_variance(prompts)

        group_size = self.config.group_size
        num_groups = self.config.schedule.num_micro_groups
        local_steps = self.config.schedule.local_steps_per_group
        history: list[dict] = []
        cursor = 0

        for iteration in range(1, self.config.schedule.iterations + 1):
            t0 = time.perf_counter()
            iter_rewards: list[float] = []
            iter_gaps: list[float] = []
            iter_kls: list[float] = []
            iter_losses: list[float] = []

            for group_idx in range(num_groups):
                batch_prompts = [prompts[(cursor + i) % len(prompts)] for i in range(group_size)]
                cursor += group_size
                rollout_seed = self.config.schedule.seed * 100_000 + iteration * 100 + group_idx

                # 1. Online reference rollout (Algorithm 1, lines 6-8)
                cache = self.backend.rollout_with_anchor(
                    batch_prompts,
                    anchor_step=self.config.model.anchor_step,
                    seed=rollout_seed,
                )
                x_k = cache["x_k"].detach()
                mu_ref = cache["mu_ref"].detach()
                x_next_ref = cache["x_next_ref"].detach()
                z_end = cache["z_end"].detach()
                sigma_k = float(cache["sigma_k"])
                sigma_next = float(cache["sigma_next"])
                cond = cache["conditioning"]

                # 2. Terminal reward gradient & symmetric forward continuations (Section 3.2)
                base_rewards, grad_z = self.backend.terminal_reward_and_grad(z_end, batch_prompts)
                unit_u = unit_terminal_direction(grad_z)
                radius = probe_radius(mu_ref, rho=self.config.surrogate.probe_radius_ratio)
                action_plus, action_minus = antithetic_actions(mu_ref, unit_u, radius)

                x_next_plus = anchored_next_state(x_next_ref, sigma_k, sigma_next, action_plus, mu_ref)
                x_next_minus = anchored_next_state(x_next_ref, sigma_k, sigma_next, action_minus, mu_ref)
                z_plus = self.backend.continue_from_next(x_next_plus, self.config.model.anchor_step + 1, cond)
                z_minus = self.backend.continue_from_next(x_next_minus, self.config.model.anchor_step + 1, cond)

                r_plus = self.backend.forward_reward(z_plus, batch_prompts)
                r_minus = self.backend.forward_reward(z_minus, batch_prompts)
                gaps = continuation_reward_gap(r_plus, r_minus)
                adv_plus, adv_minus, _ = rms_advantages(gaps, eps_rms=self.config.surrogate.rms_eps)

                iter_rewards.append(float(base_rewards.detach().mean().item()))
                iter_gaps.append(float(gaps.detach().abs().mean().item()))

                # 3. Local coordinatewise dual-clipped updates + EMA commits (Algorithm 1, lines 11-14)
                for _ in range(local_steps):
                    self.optimizer.zero_grad(set_to_none=True)
                    mu_theta = self.backend.clean_prediction(x_k, sigma_k, cond)
                    loss, diag = coordinatewise_dual_clip_loss(
                        mu_theta=mu_theta,
                        mu_ref=mu_ref,
                        action_plus=action_plus,
                        action_minus=action_minus,
                        adv_plus=adv_plus,
                        adv_minus=adv_minus,
                        variance=variance,
                        clip_eps=self.config.surrogate.clip_eps,
                        dual_clip=self.config.surrogate.dual_clip,
                        objective=self.config.surrogate.objective,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.backend.trainable_parameters(), self.config.schedule.max_grad_norm
                    )
                    self.optimizer.step()
                    self.ema.update()
                    iter_losses.append(diag["loss"])
                    iter_kls.append(diag["marginal_kl"])

            row = {
                "iteration": iteration,
                "optimizer_commits": self.ema.step_count,
                "calibrated_variance": variance,
                "mean_base_reward": sum(iter_rewards) / len(iter_rewards),
                "mean_abs_continuation_gap": sum(iter_gaps) / len(iter_gaps),
                "mean_loss": sum(iter_losses) / len(iter_losses),
                "mean_marginal_kl": sum(iter_kls) / len(iter_kls),
                "wall_seconds": time.perf_counter() - t0,
            }
            history.append(row)
            with (out_dir / "progress.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")

            if iteration % self.config.data.save_every == 0 or iteration == self.config.schedule.iterations:
                ckpt_dir = out_dir / "checkpoints" / f"iter-{iteration:04d}"
                backup = self.ema.copy_to_model()
                try:
                    self.backend.save_checkpoint(ckpt_dir / "ema_lora")
                finally:
                    self.ema.restore(backup)

        return history
