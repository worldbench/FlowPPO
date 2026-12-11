"""Differentiable and forward-only reward evaluators for FlowPPO (7 metrics + `open3` joint objective)."""

from __future__ import annotations

import os
from pathlib import Path
import torch


PUBLIC_EVALUATORS: tuple[str, ...] = (
    "pickscore",
    "clipscore",
    "hpsv2",
    "aesthetic",
    "imagereward",
    "hpsv3",
    "deqa",
)


def reward_ckpt_dir() -> Path:
    """Resolve local directory for auxiliary reward heads (`REWARD_CKPT_PATH` or `./ckpt/reward_ckpts`)."""
    return Path(os.environ.get("REWARD_CKPT_PATH", "ckpt/reward_ckpts")).resolve()


class RewardEvaluator:
    """Unified differentiable & forward-only reward scorer across the 7 paper metrics and `open3`."""

    def __init__(self, kind: str, device: torch.device | str = "cuda") -> None:
        self.kind = kind.strip().lower()
        self.device = torch.device(device)
        self._components: dict[str, RewardEvaluator] | None = None
        self._model = None
        self._processor = None

        if self.kind == "toy_quadratic":
            return
        if self.kind == "open3":
            self._components = {
                name: RewardEvaluator(name, device=self.device)
                for name in ("pickscore", "clipscore", "hpsv2")
            }
            return
        self._load_pretrained()

    def _load_pretrained(self) -> None:
        if self.kind == "pickscore":
            from transformers import AutoModel, AutoProcessor

            self._processor = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
            self._model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").eval().to(self.device)
        elif self.kind == "clipscore":
            from transformers import CLIPModel, CLIPProcessor

            self._processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
            self._model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").eval().to(self.device)
        elif self.kind == "aesthetic":
            from transformers import CLIPModel, CLIPProcessor

            self._processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
            clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").eval().to(self.device)
            head_path = reward_ckpt_dir() / "sac+logos+ava1-l14-linearMSE.pth"
            mlp = torch.nn.Sequential(
                torch.nn.Linear(768, 1024),
                torch.nn.Dropout(0.2),
                torch.nn.Linear(1024, 128),
                torch.nn.Dropout(0.2),
                torch.nn.Linear(128, 64),
                torch.nn.Dropout(0.1),
                torch.nn.Linear(64, 16),
                torch.nn.Linear(16, 1),
            )
            if head_path.is_file():
                state = torch.load(head_path, map_location="cpu", weights_only=True)
                mlp.load_state_dict(state)
            else:
                raise FileNotFoundError(
                    f"Aesthetic linear head not found at {head_path}. Place 'sac+logos+ava1-l14-linearMSE.pth' "
                    "under REWARD_CKPT_PATH (default: ./ckpt/reward_ckpts)."
                )
            self._model = torch.nn.ModuleDict({"clip": clip_model, "mlp": mlp.eval().to(self.device)})
        elif self.kind == "hpsv2":
            import open_clip

            model, _, preprocess_val = open_clip.create_model_and_transforms(
                "ViT-H-14",
                pretrained="laion2B-s32B-b79K",
                precision="fp32",
                device=self.device,
            )
            ckpt = reward_ckpt_dir() / "HPS_v2.1_compressed.pt"
            if ckpt.is_file():
                sd = torch.load(ckpt, map_location="cpu", weights_only=True)
                model.load_state_dict(sd.get("state_dict", sd))
            self._model = model.eval().to(self.device)
            self._processor = (open_clip.get_tokenizer("ViT-H-14"), preprocess_val)
        elif self.kind == "imagereward":
            import ImageReward as RM

            self._model = RM.load("ImageReward-v1.0", device=str(self.device))
            self._model.eval()
        elif self.kind == "hpsv3":
            from hpsv3 import HPSv3RewardInferencer

            self._model = HPSv3RewardInferencer(device=str(self.device))
            self._model.model.eval()
        elif self.kind == "deqa":
            from transformers import AutoModelForCausalLM

            model_id = os.environ.get("DEQA_MODEL_PATH", "zhiyuanyou/DeQA-Score-Mix3")
            self._model = AutoModelForCausalLM.from_pretrained(
                model_id, trust_remote_code=True, torch_dtype=torch.float16
            ).eval().to(self.device)
        else:
            raise ValueError(f"Unsupported evaluator {self.kind!r}; expected {(*PUBLIC_EVALUATORS, 'open3')}")

        if isinstance(self._model, torch.nn.Module):
            for param in self._model.parameters():
                param.requires_grad_(False)

    def _preprocess_clip(self, images01: torch.Tensor, size: int = 224) -> torch.Tensor:
        resized = torch.nn.functional.interpolate(
            images01.clamp(0.0, 1.0), size=(size, size), mode="bicubic", align_corners=False
        )
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=images01.device, dtype=images01.dtype).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=images01.device, dtype=images01.dtype).view(1, 3, 1, 1)
        return (resized - mean) / std

    def score(self, images01: torch.Tensor, prompts: list[str], *, training_scale: bool = False) -> torch.Tensor:
        """Score RGB tensor in [0, 1] of shape `(B, 3, H, W)` (retaining autograd wrt `images01` if needed)."""
        if self.kind == "toy_quadratic":
            target = torch.tensor(
                [[((sum( map(ord, p) ) % 19) - 9) / 10.0] for p in prompts],
                device=images01.device,
                dtype=images01.dtype,
            )
            while target.ndim < images01.ndim:
                target = target.unsqueeze(-1)
            return -(images01 - target).flatten(1).square().mean(dim=1)

        if self.kind == "open3":
            assert self._components is not None
            pick = self._components["pickscore"].score(images01, prompts, training_scale=True)
            clip = self._components["clipscore"].score(images01, prompts, training_scale=True)
            hps2 = self._components["hpsv2"].score(images01, prompts, training_scale=True)
            return (pick + clip + hps2).float()

        if self.kind == "pickscore":
            pixels = self._preprocess_clip(images01.float()).to(self.device)
            text = self._processor(
                text=list(prompts), padding=True, truncation=True, max_length=77, return_tensors="pt"
            ).to(self.device)
            img_feat = self._model.get_image_features(pixel_values=pixels)
            img_feat = img_feat / img_feat.norm(p=2, dim=-1, keepdim=True)
            txt_feat = self._model.get_text_features(**text)
            txt_feat = txt_feat / txt_feat.norm(p=2, dim=-1, keepdim=True)
            logits = (self._model.logit_scale.exp() * (txt_feat @ img_feat.T)).diagonal()
            return (logits / 26.0 if training_scale else logits).float()

        if self.kind == "clipscore":
            pixels = self._preprocess_clip(images01.float()).to(self.device)
            text = self._processor(
                text=list(prompts), padding="max_length", truncation=True, max_length=77, return_tensors="pt"
            ).to(self.device)
            out = self._model(pixel_values=pixels, input_ids=text.input_ids, attention_mask=text.attention_mask)
            return (out.logits_per_image.diagonal() / 100.0).float()

        if self.kind == "aesthetic":
            pixels = self._preprocess_clip(images01.float()).to(self.device)
            emb = self._model["clip"].get_image_features(pixel_values=pixels)
            emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
            return self._model["mlp"](emb).squeeze(-1).float()

        if self.kind == "hpsv2":
            tokenizer, _ = self._processor
            pixels = self._preprocess_clip(images01.float()).to(self.device)
            tokens = tokenizer(list(prompts)).to(self.device)
            out = self._model(pixels, tokens)
            if isinstance(out, dict):
                img_f, txt_f = out["image_features"], out["text_features"]
            else:
                img_f, txt_f = out[0], out[1]
            return (img_f * txt_f).sum(dim=-1).float()

        if self.kind == "imagereward":
            pixels = self._preprocess_clip(images01.float()).to(self.device)
            text = self._model.blip.tokenizer(
                list(prompts), padding="max_length", truncation=True, max_length=35, return_tensors="pt"
            ).to(self.device)
            return self._model.score_gard(text.input_ids, text.attention_mask, pixels).view(-1).float()

        if self.kind == "hpsv3":
            from torchvision.transforms import ToPILImage

            to_pil = ToPILImage()
            pil_imgs = [to_pil(img.detach().cpu().clamp(0.0, 1.0)) for img in images01]
            rewards = self._model.reward(pil_imgs, list(prompts))
            vals = [float(r[0] if isinstance(r, (list, tuple, torch.Tensor)) else r) for r in rewards]
            return torch.tensor(vals, device=self.device, dtype=torch.float32)

        if self.kind == "deqa":
            from torchvision.transforms import ToPILImage

            to_pil = ToPILImage()
            pil_imgs = [to_pil(img.detach().cpu().clamp(0.0, 1.0)) for img in images01]
            scores = self._model.score(pil_imgs)
            return torch.as_tensor(scores, device=self.device, dtype=torch.float32).view(-1)

        raise ValueError(f"Unhandled evaluator kind {self.kind!r}")
