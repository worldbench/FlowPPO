#!/usr/bin/env bash
# Instant CPU/GPU smoke test verifying config dry-runs and end-to-end ToyFlowBackend training
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"

python3 -m flowppo.cli.train --config configs/sd35_specialist.yaml --dry-run >/dev/null
python3 -m flowppo.cli.train --config configs/sd35_joint_open3.yaml --dry-run >/dev/null
python3 -m flowppo.cli.train --config configs/zimage_specialist.yaml --dry-run >/dev/null
python3 -m flowppo.cli.train --config configs/smoke/toy_flowppo.yaml "$@"
