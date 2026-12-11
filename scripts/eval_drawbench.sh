#!/usr/bin/env bash
# Evaluate released `WeiChow/FlowPPO` checkpoints or local `ckpt/` LoRAs on DrawBench
# Usage:
#   bash scripts/eval_drawbench.sh zimage pickscore
#   bash scripts/eval_drawbench.sh zimage hpsv3 WeiChow/FlowPPO
#   bash scripts/eval_drawbench.sh sd35m outputs/sd35m_pickscore/checkpoints/iter-0100/ema_lora
set -euo pipefail

BACKBONE="${1:-zimage}"
CKPT="${2:-pickscore}"
HF_REPO="${3:-WeiChow/FlowPPO}"
shift $(( $# >= 3 ? 3 : $# ))

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"

exec python3 -m flowppo.cli.evaluate \
  --backbone "$BACKBONE" \
  --ckpt "$CKPT" \
  --hf-repo "$HF_REPO" \
  "$@"
