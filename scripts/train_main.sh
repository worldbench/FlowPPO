#!/usr/bin/env bash
# Launch any of the 15 FlowPPO main alignment tasks (`sd35m` & `zimage`, 7 specialists + `open3`)
# Usage:
#   bash scripts/train_main.sh sd35m pickscore
#   bash scripts/train_main.sh sd35m open3
#   bash scripts/train_main.sh zimage hpsv3
set -euo pipefail

BACKBONE="${1:?Usage: bash scripts/train_main.sh <sd35m|zimage> <reward> [extra --set overrides...]}"
REWARD="${2:?Usage: bash scripts/train_main.sh <sd35m|zimage> <reward> [extra --set overrides...]}"
shift 2

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"

if [ "$BACKBONE" = "sd35m" ] && [ "$REWARD" = "open3" ]; then
  CONFIG="configs/sd35_joint_open3.yaml"
elif [ "$BACKBONE" = "sd35m" ]; then
  CONFIG="configs/sd35_specialist.yaml"
elif [ "$BACKBONE" = "zimage" ]; then
  CONFIG="configs/zimage_specialist.yaml"
else
  echo "Unsupported backbone: $BACKBONE (expected sd35m or zimage)" >&2
  exit 2
fi

exec python3 -m flowppo.cli.train \
  --config "$CONFIG" \
  --set "data.reward=$REWARD" \
  --set "data.output_dir=outputs/${BACKBONE}_${REWARD}" \
  "$@"
