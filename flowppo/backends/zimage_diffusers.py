"""9-step Z-Image-Turbo (`1024x1024`, anchor `k = 8`, `guidance = 0`) Diffusers + PEFT LoRA backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import torch

from flowppo.backends.base import FlowPPOBackend
from flowppo.core.checkpoints import ZIMAGE_LORA_TARGET_MODULES
from flowppo.core.config import FlowPPOConfig
from flowppo.core.surrogate import clean_prediction, euler_action_step
from flowppo.rewards.evaluators import RewardEvaluator


class ZImageDiffusersBackend(FlowPPOBackend):
    """Deterministic 9-step FlowMatchEuler backend for `Tongyi-MAI/Z-Image-Turbo`."""

    def __init__(self, config: FlowPPOConfig, device: str | torch.device = "cuda") -> None:
        from diffusers import ZImagePipeline
        from peft import LoraConfig, get_peft_model

        self.config = config
        self.device = torch.device(device)
        self.model_dtype = torch.bfloat16

        self.pipe = ZImagePipeline.from_pretrained(
            config.model.pretrained_model,
            torch_dtype=self.model_dtype,
        )
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.vae.requires_grad_(False).to(self.device, dtype=torch.float32).eval()
        self.pipe.text_encoder.requires_grad_(False).to(self.device, dtype=self.model_dtype).eval()

        self.pipe.transformer.requires_grad_(False)
        lora_cfg = LoraConfig(
            r=config.model.lora_rank,
            lora_alpha=config.model.lora_alpha,
            init_lora_weights="gaussian",
            target_modules=list(ZIMAGE_LORA_TARGET_MODULES),
        )
        self.pipe.transformer = get_peft_model(self.pipe.transformer, lora_cfg).to(self.device)
        self.evaluator = RewardEvaluator(config.data.reward, device=self.device)

    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        return [p for p in self.pipe.transformer.parameters() if p.requires_grad]

    def _velocity(self, x: torch.Tensor, sigma: float, cap_feats: list[torch.Tensor]) -> torch.Tensor:
        # ZImagePipeline convention: t_model = 1 - sigma, list-based 5D inputs, and noise_pred = -v_raw.
        t_model = torch.full((x.shape[0],), 1.0 - float(sigma), device=self.device, dtype=self.model_dtype)
        x_list = list(x.to(self.model_dtype).unsqueeze(2).unbind(0))
        with torch.autocast(device_type=self.device.type, dtype=self.model_dtype):
            raw_list = self.pipe.transformer(x_list, t_model, cap_feats, return_dict=False)[0]
        v_raw = torch.stack([item.squeeze(1) for item in raw_list], dim=0).float()
        return -v_raw

    def _decode_rgb(self, z: torch.Tensor) -> torch.Tensor:
        shift = getattr(self.pipe.vae.config, "shift_factor", 0.1159) or 0.0
        scale = getattr(self.pipe.vae.config, "scaling_factor", 0.3611)
        latents = (z.float() / float(scale)) + float(shift)
        decoded = self.pipe.vae.decode(latents, return_dict=False)[0]
        return ((decoded.float() + 1.0) * 0.5).clamp(0.0, 1.0)

    @torch.no_grad()
    def rollout_with_anchor(self, prompts: list[str], *, anchor_step: int, seed: int) -> dict[str, Any]:
        self.pipe.transformer.eval()
        prompt_embeds, _ = self.pipe.encode_prompt(
            prompt=prompts,
            device=self.device,
            do_classifier_free_guidance=False,
            max_sequence_length=512,
        )
        cap_feats = [feat.detach().to(self.device, dtype=self.model_dtype) for feat in prompt_embeds]

        steps = self.config.model.num_inference_steps
        latent_side = self.config.model.resolution // self.pipe.vae_scale_factor
        image_seq_len = (latent_side // 2) * (latent_side // 2)
        mu_shift = self.pipe.scheduler.config.get("base_shift", 0.5)
        self.pipe.scheduler.set_timesteps(steps, device=self.device, mu=mu_shift if image_seq_len <= 0 else None)
        sigmas = self.pipe.scheduler.sigmas.to(device=self.device, dtype=torch.float32)

        channels = self.pipe.transformer.config.in_channels
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        state = torch.randn((len(prompts), channels, latent_side, latent_side), generator=gen, device=self.device, dtype=torch.float32)

        x_k = mu_ref = x_next_ref = None
        for idx in range(steps):
            sigma = float(sigmas[idx].item())
            sigma_next = float(sigmas[idx + 1].item())
            vel = self._velocity(state, sigma, cap_feats)
            mu = clean_prediction(state, sigma, vel)
            next_state = euler_action_step(state, sigma, sigma_next, mu) if sigma_next > 0.0 else mu
            if idx == anchor_step:
                x_k, mu_ref, x_next_ref = state.clone(), mu.clone(), next_state.clone()
            state = next_state

        assert x_k is not None and mu_ref is not None and x_next_ref is not None
        return {
            "x_k": x_k,
            "mu_ref": mu_ref,
            "x_next_ref": x_next_ref,
            "z_end": state,
            "sigma_k": float(sigmas[anchor_step].item()),
            "sigma_next": float(sigmas[anchor_step + 1].item()),
            "conditioning": {"cap_feats": cap_feats, "sigmas": sigmas},
        }

    @torch.no_grad()
    def continue_from_next(self, x_next: torch.Tensor, next_step: int, conditioning: Any) -> torch.Tensor:
        sigmas = conditioning["sigmas"]
        cap_feats = conditioning["cap_feats"]
        state = x_next.float()
        for idx in range(next_step, self.config.model.num_inference_steps):
            sigma = float(sigmas[idx].item())
            sigma_next = float(sigmas[idx + 1].item())
            vel = self._velocity(state, sigma, cap_feats)
            mu = clean_prediction(state, sigma, vel)
            state = euler_action_step(state, sigma, sigma_next, mu) if sigma_next > 0.0 else mu
        return state

    def clean_prediction(self, x_k: torch.Tensor, sigma_k: float, conditioning: Any) -> torch.Tensor:
        self.pipe.transformer.train()
        vel = self._velocity(x_k.float(), float(sigma_k), conditioning["cap_feats"])
        return clean_prediction(x_k.float(), float(sigma_k), vel)

    def terminal_reward_and_grad(self, z_end: torch.Tensor, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        z_req = z_end.detach().float().requires_grad_(True)
        with torch.enable_grad():
            images = self._decode_rgb(z_req)
            rewards = self.evaluator.score(images, prompts, training_scale=True)
            grad_z = torch.autograd.grad(rewards.sum(), z_req, create_graph=False)[0]
        return rewards.detach(), grad_z.detach()

    @torch.no_grad()
    def forward_reward(self, z_end: torch.Tensor, prompts: list[str]) -> torch.Tensor:
        return self.evaluator.score(self._decode_rgb(z_end), prompts, training_scale=True)

    def save_checkpoint(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        self.pipe.transformer.save_pretrained(output_dir)
