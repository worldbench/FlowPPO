#!/usr/bin/env bash
# Download released FlowPPO PEFT LoRA checkpoints from Hugging Face into ./ckpt
set -euo pipefail

REPO_ID="${HF_REPO:-WeiChow/FlowPPO}"
TARGET_DIR="${1:-ckpt}"

if command -v hf >/dev/null 2>&1; then
  hf download "$REPO_ID" --local-dir "$TARGET_DIR"
elif command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "$REPO_ID" --local-dir "$TARGET_DIR"
else
  python3 - "$REPO_ID" "$TARGET_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2])
PY
fi

echo "Downloaded $REPO_ID into $TARGET_DIR"
