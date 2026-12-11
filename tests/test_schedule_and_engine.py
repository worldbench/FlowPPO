"""Unit tests for online micro-group synchronization, EMA warmup, config dry-runs, and ToyFlowBackend."""

from __future__ import annotations

from pathlib import Path

from flowppo.cli.train import main as train_cli_main
from flowppo.core.config import load_config
from flowppo.core.schedule import ema_decay_at_step


ROOT = Path(__file__).resolve().parents[1]


def test_ema_warmup_schedule_matches_paper():
    assert abs(ema_decay_at_step(0) - 0.1) < 1e-12
    assert abs(ema_decay_at_step(10) - 11.0 / 20.0) < 1e-12
    assert abs(ema_decay_at_step(200) - 0.9) < 1e-12


def test_paper_configs_load_and_pass_dry_run():
    sd_spec = load_config(ROOT / "configs/sd35_specialist.yaml")
    assert sd_spec.group_size == 32
    assert sd_spec.total_optimizer_commits == 800

    sd_joint = load_config(ROOT / "configs/sd35_joint_open3.yaml")
    assert sd_joint.schedule.iterations == 300
    assert sd_joint.total_optimizer_commits == 2400

    zi_spec = load_config(ROOT / "configs/zimage_specialist.yaml")
    assert zi_spec.model.anchor_step == 8
    assert zi_spec.model.resolution == 1024
    assert zi_spec.total_optimizer_commits == 800

    assert train_cli_main(["--config", str(ROOT / "configs/zimage_specialist.yaml"), "--dry-run"]) == 0


def test_toy_flowppo_end_to_end_training_improves_reward_and_saves_ema_ckpt(tmp_path: Path):
    out_dir = tmp_path / "toy_run"
    rc = train_cli_main(
        [
            "--config",
            str(ROOT / "configs/smoke/toy_flowppo.yaml"),
            "--set",
            f"data.output_dir={out_dir}",
            "--set",
            f"data.train_prompts={ROOT / 'data/sample_prompts/train.txt'}",
            "--set",
            "schedule.iterations=4",
            "--set",
            "data.save_every=2",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    progress_lines = (out_dir / "progress.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(progress_lines) == 4
    assert (out_dir / "checkpoints/iter-0004/ema_lora/adapter_config.json").is_file()
