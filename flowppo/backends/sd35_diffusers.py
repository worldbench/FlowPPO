"""40-step Stable Diffusion 3.5 Medium (`512x512`, anchor `k = 35`) Diffusers + PEFT LoRA backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import torch

from flowppo.backends.base import FlowPPOBackend
from flowppo.core.checkpoints import SD35_LORA_TARGET_MODULES
from flowppo.core.config import FlowPPOConfig
from flowppo.core.surrogate import clean_prediction, euler_action_step
from flowppo.rewards.evaluators import RewardEvaluator


class SD35DiffusersBackend(FlowPPOBackend):
    """Deterministic 40-step FlowMatchEuler backend for `stabilityai/stable-diffusion-3.5-medium`."""

    def __init__(self, config: FlowPPOConfig, device: str | torch.device = "cuda") -> None:
        from diffusers import StableDiffusion3Pipeline
        from peft import LoraConfig, get_peft_model

        self.config = config
        self.device = torch.device(device)
        model_dtype = torch.bfloat16 if config.model.dtype == "bfloat16" else torch.float16

        self.pipe = StableDiffusion3Pipeline.from_pretrained(
            config.model.pretrained_model,
            torch_dtype=model_dtype,
        )
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.vae.requires_grad_(False).to(self.device, dtype=torch.float32).eval()
        for name in ("text_encoder", "text_encoder_2", "text_encoder_3"):
            enc = getattr(self.pipe, name, None)
            if enc is not None:
                enc.requires_grad_(False).to(self.device, dtype=model_dtype).eval()

        self.pipe.transformer.requires_grad_(False)
        lora_cfg = LoraConfig(
            r=config.model.lora_rank,
            lora_alpha=config.model.lora_alpha,
            init_lora_weights="gaussian",
            target_modules=list(SD35_LORA_TARGET_MODULES),
        )
        self.pipe.transformer = get_peft_model(self.pipe.transformer, lora_cfg).to(self.device)
        self.evaluator = RewardEvaluator(config.data.reward, device=self.device)
        self.model_dtype = model_dtype

    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        return [p for p in self.pipe.transformer.parameters() if p.requires_grad]

    def _velocity(self, x: torch.Tensor, sigma: float, cond: dict[str, torch.Tensor]) -> torch.Tensor:
        timestep = torch.full((x.shape[0],), float(sigma) * 1000.0, device=self.device, dtype=torch.float32)
        with torch.autocast(device_type=self.device.type, dtype=self.model_dtype):
            vel = self.pipe.transformer(
                hidden_states=x.to(self.model_dtype),
                timestep=timestep,
                encoder_hidden_states=cond["prompt_embeds"],
                pooled_projections=cond["pooled_prompt_embeds"],
                return_dict=False,
            )[0]
        return vel.float()

    def _decode_rgb(self, z: torch.Tensor) -> torch.Tensor:
        shift = getattr(self.pipe.vae.config, "shift_factor", 0.0) or 0.0
        scale = getattr(self.pipe.vae.config, "scaling_factor", 1.5305)
        latents = (z.float() / float(scale)) + float(shift)
        decoded = self.pipe.vae.decode(latents, return_dict=False)[0]
        return ((decoded.float() + 1.0) * 0.5).clamp(0.0, 1.0)

    @torch.no_grad()
    def rollout_with_anchor(self, prompts: list[str], *, anchor_step: int, seed: int) -> dict[str, Any]:
        self.pipe.transformer.eval()
        prompt_embeds, _, pooled_embeds, _ = self.pipe.encode_prompt(
            prompt=prompts,
            prompt_2=prompts,
            prompt_3=prompts,
            device=self.device,
            do_classifier_free_guidance=False,
            max_sequence_length=128,
        )
        cond = {"prompt_embeds": prompt_embeds.detach(), "pooled_prompt_embeds": pooled_embeds.detach()}

        steps = self.config.model.num_inference_steps
        self.pipe.scheduler.set_timesteps(steps, device=self.device)
        sigmas = self.pipe.scheduler.sigmas.to(device=self.device, dtype=torch.float32)

        latent_side = self.config.model.resolution // self.pipe.vae_scale_factor
        channels = self.pipe.transformer.config.in_channels
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        state = torch.randn((len(prompts), channels, latent_side, latent_side), generator=gen, device=self.device, dtype=torch.float32)

        x_k = mu_ref = x_next_ref = None
        for idx in range(steps):
            sigma = float(sigmas[idx].item())
            sigma_next = float(sigmas[idx + 1].item())
            vel = self._velocity(state, sigma, cond)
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
            "conditioning": {**cond, "sigmas": sigmas},
        }

    @torch.no_grad()
    def continue_from_next(self, x_next: torch.Tensor, next_step: int, conditioning: Any) -> torch.Tensor:
        sigmas = conditioning["sigmas"]
        state = x_next.float()
        for idx in range(next_step, self.config.model.num_inference_steps):
            sigma = float(sigmas[idx].item())
            sigma_next = float(sigmas[idx + 1].item())
            vel = self._velocity(state, sigma, conditioning)
            mu = clean_prediction(state, sigma, vel)
            state = euler_action_step(state, sigma, sigma_next, mu) if sigma_next > 0.0 else mu
        return state

    def clean_prediction(self, x_k: torch.Tensor, sigma_k: float, conditioning: Any) -> torch.Tensor:
        self.pipe.transformer.train()
        vel = self._velocity(x_k.float(), float(sigma_k), conditioning)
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
