"""Official Hugging Face (`WeiChow/FlowPPO`) and local `ckpt/` PEFT LoRA checkpoint registry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


DEFAULT_HF_REPO = "WeiChow/FlowPPO"
DEFAULT_LOCAL_CKPT_DIR = "ckpt"
ZIMAGE_BASE_MODEL = "Tongyi-MAI/Z-Image-Turbo"
SD35_BASE_MODEL = "stabilityai/stable-diffusion-3.5-medium"

ZIMAGE_LORA_TARGET_MODULES: tuple[str, ...] = (
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
    "w1",
    "w2",
    "w3",
)

SD35_LORA_TARGET_MODULES: tuple[str, ...] = (
    "attn.add_k_proj",
    "attn.add_q_proj",
    "attn.add_v_proj",
    "attn.to_add_out",
    "attn.to_k",
    "attn.to_out.0",
    "attn.to_q",
    "attn.to_v",
)


@dataclass(frozen=True)
class CheckpointSpec:
    reward: str
    evaluator_label: str
    backbone: str
    base_model: str
    subfolder: str
    paper_drawbench_score: float
    lora_rank: int = 32
    lora_alpha: int = 64
    iterations: int = 100
    optimizer_commits: int = 800
    training_seed: int = 260927


RELEASED_CHECKPOINTS: dict[str, CheckpointSpec] = {
    "pickscore": CheckpointSpec("pickscore", "PickScore", "zimage", ZIMAGE_BASE_MODEL, "checkpoints/pickscore", 27.19),
    "clipscore": CheckpointSpec("clipscore", "CLIPScore", "zimage", ZIMAGE_BASE_MODEL, "checkpoints/clipscore", 0.334),
    "hpsv2": CheckpointSpec("hpsv2", "HPSv2.1", "zimage", ZIMAGE_BASE_MODEL, "checkpoints/hpsv2", 0.411),
    "aesthetic": CheckpointSpec("aesthetic", "Aesthetic", "zimage", ZIMAGE_BASE_MODEL, "checkpoints/aesthetic", 14.12),
    "imagereward": CheckpointSpec("imagereward", "ImageReward", "zimage", ZIMAGE_BASE_MODEL, "checkpoints/imagereward", 1.88),
    "hpsv3": CheckpointSpec("hpsv3", "HPSv3", "zimage", ZIMAGE_BASE_MODEL, "checkpoints/hpsv3", 15.67),
    "deqa": CheckpointSpec("deqa", "DeQA", "zimage", ZIMAGE_BASE_MODEL, "checkpoints/deqa", 4.86),
}


def resolve_lora_source(
    ckpt_or_reward: str,
    *,
    hf_repo: str = DEFAULT_HF_REPO,
    local_ckpt_root: str | Path = DEFAULT_LOCAL_CKPT_DIR,
) -> tuple[str, str | None]:
    """Resolve a local PEFT adapter path or `(hf_repo, subfolder)` for `PeftModel.from_pretrained`.

    Resolution order:
    1. Direct local path containing `adapter_config.json`.
    2. Downloaded mirror under `<local_ckpt_root>/checkpoints/<reward>/adapter_config.json`
       or `<local_ckpt_root>/<reward>/adapter_config.json`.
    3. Remote Hugging Face repository (`WeiChow/FlowPPO`, `subfolder="checkpoints/<reward>"`).
    """
    candidate = Path(ckpt_or_reward)
    if (candidate / "adapter_config.json").is_file():
        return str(candidate.resolve()), None

    key = ckpt_or_reward.strip().lower()
    if key in RELEASED_CHECKPOINTS:
        spec = RELEASED_CHECKPOINTS[key]
        root = Path(local_ckpt_root)
        for local_dir in (root / spec.subfolder, root / key):
            if (local_dir / "adapter_config.json").is_file():
                return str(local_dir.resolve()), None
        return hf_repo, spec.subfolder

    raise FileNotFoundError(
        f"Could not resolve LoRA checkpoint {ckpt_or_reward!r}: neither a local directory with "
        f"adapter_config.json nor a registered reward in {sorted(RELEASED_CHECKPOINTS)} "
        f"(Hugging Face repo: https://huggingface.co/{hf_repo})."
    )
