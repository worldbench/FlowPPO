"""DrawBench benchmark evaluation for `WeiChow/FlowPPO` checkpoints and local `ckpt/` LoRAs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import torchvision.transforms.functional as TF
import torch

from flowppo.core.checkpoints import (
    DEFAULT_HF_REPO,
    DEFAULT_LOCAL_CKPT_DIR,
    SD35_BASE_MODEL,
    ZIMAGE_BASE_MODEL,
    resolve_lora_source,
)
from flowppo.rewards.evaluators import PUBLIC_EVALUATORS, RewardEvaluator


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate FlowPPO or base checkpoints on DrawBench prompts.")
    parser.add_argument(
        "--ckpt",
        default="",
        help="Reward name in WeiChow/FlowPPO (e.g. pickscore), local LoRA path, or empty for base model.",
    )
    parser.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help="Hugging Face checkpoint repository.")
    parser.add_argument("--ckpt-root", default=DEFAULT_LOCAL_CKPT_DIR, help="Local mirror root for downloaded ckpts.")
    parser.add_argument("--backbone", choices=("zimage", "sd35m"), default="zimage")
    parser.add_argument("--base-model", default="", help="Optional base model repo/path override.")
    parser.add_argument("--prompts", type=Path, default=Path("data/sample_prompts/drawbench_sample.txt"))
    parser.add_argument("--metrics", default="pickscore,clipscore,hpsv2,aesthetic,imagereward")
    parser.add_argument("--draws-per-prompt", type=int, default=5, help="Paper protocol: 5 draws x 200 prompts = 1,000.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/eval_drawbench.json"))
    args = parser.parse_args(argv)

    prompts = [line.strip() for line in args.prompts.read_text(encoding="utf-8").splitlines() if line.strip()]
    metric_names = [m.strip().lower() for m in args.metrics.split(",") if m.strip()]
    for m in metric_names:
        if m not in PUBLIC_EVALUATORS:
            raise ValueError(f"Unknown metric {m!r}; expected subset of {PUBLIC_EVALUATORS}")

    if args.backbone == "zimage":
        from diffusers import ZImagePipeline

        pipe = ZImagePipeline.from_pretrained(args.base_model or ZIMAGE_BASE_MODEL, torch_dtype=torch.bfloat16).to("cuda")
        gen_cfg = dict(height=1024, width=1024, num_inference_steps=9, guidance_scale=0.0, max_sequence_length=512)
    else:
        from diffusers import StableDiffusion3Pipeline

        pipe = StableDiffusion3Pipeline.from_pretrained(args.base_model or SD35_BASE_MODEL, torch_dtype=torch.bfloat16).to("cuda")
        gen_cfg = dict(height=512, width=512, num_inference_steps=40, guidance_scale=1.0, max_sequence_length=128)
    pipe.set_progress_bar_config(disable=True)

    resolved_source = "base"
    if args.ckpt:
        from peft import PeftModel

        repo_or_dir, subfolder = resolve_lora_source(
            args.ckpt, hf_repo=args.hf_repo, local_ckpt_root=args.ckpt_root
        )
        peft_kwargs = {"subfolder": subfolder} if subfolder else {}
        pipe.transformer = PeftModel.from_pretrained(pipe.transformer, repo_or_dir, **peft_kwargs)
        resolved_source = f"{repo_or_dir}:{subfolder}" if subfolder else repo_or_dir

    rendered_tensors: list[torch.Tensor] = []
    expanded_prompts: list[str] = []
    slot = 0
    for prompt in prompts:
        for draw in range(args.draws_per_prompt):
            img = pipe(
                prompt=prompt,
                **gen_cfg,
                generator=torch.Generator("cuda").manual_seed(args.seed * 10_000 + slot),
            ).images[0]
            rendered_tensors.append(TF.to_tensor(img))
            expanded_prompts.append(prompt)
            slot += 1

    scores_by_metric: dict[str, float] = {}
    for metric in metric_names:
        evaluator = RewardEvaluator(metric, device="cuda")
        vals: list[float] = []
        with torch.no_grad():
            for img_t, prompt in zip(rendered_tensors, expanded_prompts):
                val = evaluator.score(img_t.unsqueeze(0).to("cuda"), [prompt], training_scale=False)
                vals.append(float(val.item()))
        scores_by_metric[metric] = sum(vals) / len(vals)

    payload = {
        "backbone": args.backbone,
        "checkpoint": resolved_source,
        "num_prompts": len(prompts),
        "draws_per_prompt": args.draws_per_prompt,
        "total_images": len(expanded_prompts),
        "seed": args.seed,
        "scores": scores_by_metric,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
