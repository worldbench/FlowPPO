"""Unified FlowPPO training entrypoint supporting `--config`, `--set`, and `--dry-run`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flowppo.backends import build_backend
from flowppo.core.config import load_config
from flowppo.core.schedule import FlowPPOTrainer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train FlowPPO with online micro-group synchronization.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML configuration file.")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="Override 'section.key=value'.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config & schedule without loading GPU weights.")
    parser.add_argument("--device", default=None, help="Target device override (e.g., cpu, cuda, cuda:0).")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    summary = {
        "status": "dry_run_ok" if args.dry_run else "starting",
        "backbone": cfg.model.backbone,
        "pretrained_model": cfg.model.pretrained_model,
        "reward": cfg.data.reward,
        "objective": cfg.surrogate.objective,
        "iterations": cfg.schedule.iterations,
        "group_size": cfg.group_size,
        "num_micro_groups": cfg.schedule.num_micro_groups,
        "local_steps_per_group": cfg.schedule.local_steps_per_group,
        "total_optimizer_commits": cfg.total_optimizer_commits,
        "config": cfg.to_dict(),
    }
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return 0

    backend = build_backend(cfg, device=args.device)
    trainer = FlowPPOTrainer(cfg, backend)
    history = trainer.train()
    print(json.dumps({"status": "completed", "iterations": len(history), "last": history[-1]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
