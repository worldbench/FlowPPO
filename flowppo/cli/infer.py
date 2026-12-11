"""CLI image generator for released `WeiChow/FlowPPO` checkpoints and local `ckpt/` LoRAs."""

from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image
import torch

from flowppo.core.checkpoints import (
    DEFAULT_HF_REPO,
    DEFAULT_LOCAL_CKPT_DIR,
    RELEASED_CHECKPOINTS,
    SD35_BASE_MODEL,
    ZIMAGE_BASE_MODEL,
    resolve_lora_source,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate images with FlowPPO PEFT LoRA adapters.")
    parser.add_argument(
        "--ckpt",
        default="pickscore",
        help=(
            "Reward specialist name in WeiChow/FlowPPO (pickscore, clipscore, hpsv2, aesthetic, "
            "imagereward, hpsv3, deqa) or path to a local PEFT LoRA directory."
        ),
    )
    parser.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help="Hugging Face checkpoint repository.")
    parser.add_argument("--ckpt-root", default=DEFAULT_LOCAL_CKPT_DIR, help="Local mirror root for downloaded ckpts.")
    parser.add_argument("--backbone", choices=("zimage", "sd35m"), default="zimage")
    parser.add_argument("--base-model", default="", help="Optional base model repo/path override.")
    parser.add_argument("--prompt", required=True, help="Text prompt to render.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic ODE seed.")
    parser.add_argument("--compare", action="store_true", help="Save a locked-seed Base vs FlowPPO side-by-side strip.")
    parser.add_argument("--out", type=Path, default=Path("outputs/flowppo_sample.png"), help="Output PNG path.")
    args = parser.parse_args(argv)

    from peft import PeftModel

    repo_or_dir, subfolder = resolve_lora_source(
        args.ckpt, hf_repo=args.hf_repo, local_ckpt_root=args.ckpt_root
    )

    if args.backbone == "zimage":
        from diffusers import ZImagePipeline

        base_id = args.base_model or ZIMAGE_BASE_MODEL
        pipe = ZImagePipeline.from_pretrained(base_id, torch_dtype=torch.bfloat16).to("cuda")
        gen_kwargs = dict(
            prompt=args.prompt,
            height=1024,
            width=1024,
            num_inference_steps=9,
            guidance_scale=0.0,
            max_sequence_length=512,
        )
    else:
        from diffusers import StableDiffusion3Pipeline

        base_id = args.base_model or SD35_BASE_MODEL
        pipe = StableDiffusion3Pipeline.from_pretrained(base_id, torch_dtype=torch.bfloat16).to("cuda")
        gen_kwargs = dict(
            prompt=args.prompt,
            height=512,
            width=512,
            num_inference_steps=40,
            guidance_scale=1.0,
            max_sequence_length=128,
        )

    base_img = None
    if args.compare:
        base_img = pipe(**gen_kwargs, generator=torch.Generator("cuda").manual_seed(args.seed)).images[0]

    peft_kwargs = {"subfolder": subfolder} if subfolder else {}
    pipe.transformer = PeftModel.from_pretrained(pipe.transformer, repo_or_dir, **peft_kwargs)
    aligned_img = pipe(**gen_kwargs, generator=torch.Generator("cuda").manual_seed(args.seed)).images[0]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if base_img is not None:
        strip = Image.new("RGB", (base_img.width * 2, base_img.height))
        strip.paste(base_img, (0, 0))
        strip.paste(aligned_img, (base_img.width, 0))
        strip.save(args.out)
    else:
        aligned_img.save(args.out)

    label = f"{repo_or_dir} ({subfolder})" if subfolder else repo_or_dir
    if args.ckpt in RELEASED_CHECKPOINTS:
        score = RELEASED_CHECKPOINTS[args.ckpt].paper_drawbench_score
        print(f"Saved {args.out} using {label} [DrawBench target score: {score}]")
    else:
        print(f"Saved {args.out} using {label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
