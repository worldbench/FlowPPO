"""YAML configuration loader, CLI `--set` override parser, and protocol validator."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import yaml


SUPPORTED_BACKBONES = ("toy", "sd35m", "zimage")
SUPPORTED_REWARDS = (
    "toy_quadratic",
    "pickscore",
    "clipscore",
    "hpsv2",
    "aesthetic",
    "imagereward",
    "hpsv3",
    "deqa",
    "open3",
)
SUPPORTED_OBJECTIVES = ("ppo", "winner_mse", "linear_kl", "awr", "symmetric_cap")


@dataclass
class ModelConfig:
    backbone: str = "sd35m"
    pretrained_model: str = "stabilityai/stable-diffusion-3.5-medium"
    num_inference_steps: int = 40
    anchor_step: int = 35
    resolution: int = 512
    guidance_scale: float = 1.0
    lora_rank: int = 32
    lora_alpha: int = 64
    dtype: str = "bfloat16"


@dataclass
class SurrogateConfig:
    objective: str = "ppo"
    clip_eps: float = 0.25
    dual_clip: float = 3.0
    probe_radius_ratio: float = 0.10
    hutchinson_samples: int = 32
    calibrated_variance: float | None = None
    rms_eps: float = 1e-8


@dataclass
class ScheduleConfig:
    iterations: int = 100
    prompts_per_iteration: int = 128
    num_micro_groups: int = 4
    local_steps_per_group: int = 2
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    adam_betas: tuple[float, float] = (0.9, 0.999)
    max_grad_norm: float = 1.0
    ema_max_decay: float = 0.9
    seed: int = 260927


@dataclass
class DataConfig:
    reward: str = "pickscore"
    train_prompts: str = "data/sample_prompts/train.txt"
    eval_prompts: str = "data/sample_prompts/drawbench_sample.txt"
    output_dir: str = "outputs/flowppo_run"
    save_every: int = 20


@dataclass
class FlowPPOConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    surrogate: SurrogateConfig = field(default_factory=SurrogateConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def validate(self) -> None:
        if self.model.backbone not in SUPPORTED_BACKBONES:
            raise ValueError(f"Unsupported backbone {self.model.backbone!r}; expected {SUPPORTED_BACKBONES}")
        if self.data.reward not in SUPPORTED_REWARDS:
            raise ValueError(f"Unsupported reward {self.data.reward!r}; expected {SUPPORTED_REWARDS}")
        if self.surrogate.objective not in SUPPORTED_OBJECTIVES:
            raise ValueError(f"Unsupported objective {self.surrogate.objective!r}; expected {SUPPORTED_OBJECTIVES}")
        if not (0 <= self.model.anchor_step < self.model.num_inference_steps):
            raise ValueError(
                f"anchor_step ({self.model.anchor_step}) must be in [0, {self.model.num_inference_steps - 1}]"
            )
        if self.schedule.prompts_per_iteration % self.schedule.num_micro_groups != 0:
            raise ValueError("prompts_per_iteration must be divisible by num_micro_groups")
        if self.schedule.iterations <= 0 or self.schedule.local_steps_per_group <= 0:
            raise ValueError("iterations and local_steps_per_group must be positive")
        if self.surrogate.clip_eps <= 0.0 or self.surrogate.dual_clip <= 1.0:
            raise ValueError("clip_eps must be > 0 and dual_clip must be > 1")

    @property
    def group_size(self) -> int:
        return self.schedule.prompts_per_iteration // self.schedule.num_micro_groups

    @property
    def total_optimizer_commits(self) -> int:
        return self.schedule.iterations * self.schedule.num_micro_groups * self.schedule.local_steps_per_group

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce_value(raw: str, current: Any) -> Any:
    low = raw.strip().lower()
    if current is None:
        if low in ("none", "null"):
            return None
        try:
            return float(raw)
        except ValueError:
            return raw
    if isinstance(current, bool):
        if low in ("1", "true", "yes"):
            return True
        if low in ("0", "false", "no"):
            return False
        raise ValueError(f"Cannot parse boolean value {raw!r}")
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, tuple):
        parts = [p.strip() for p in raw.strip("()[]").split(",") if p.strip()]
        return tuple(float(p) for p in parts)
    return raw


def load_config(path: str | Path, overrides: list[str] | None = None) -> FlowPPOConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg = FlowPPOConfig(
        model=ModelConfig(**raw.get("model", {})),
        surrogate=SurrogateConfig(**raw.get("surrogate", {})),
        schedule=ScheduleConfig(
            **{
                k: (tuple(v) if k == "adam_betas" and isinstance(v, list) else v)
                for k, v in raw.get("schedule", {}).items()
            }
        ),
        data=DataConfig(**raw.get("data", {})),
    )
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must be 'section.key=value', got {item!r}")
        lhs, rhs = item.split("=", 1)
        parts = lhs.strip().split(".")
        if len(parts) != 2:
            raise ValueError(f"Override key must have form 'section.field', got {lhs!r}")
        section_name, field_name = parts
        section = getattr(cfg, section_name, None)
        if section is None or not hasattr(section, field_name):
            raise ValueError(f"Unknown config field {lhs!r}")
        setattr(section, field_name, _coerce_value(rhs, getattr(section, field_name)))
    cfg.validate()
    return cfg
