# Prompt Splits, Evaluators, and Checkpoint Layout

## 1. Bundled Sample Prompts (`data/sample_prompts/`)

For immediate `--dry-run`, CPU toy smoke verification (`bash scripts/smoke_toy.sh`), and quick inference/evaluation checks without external dataset preparation:
- `data/sample_prompts/train.txt` — 16 sample prompts covering text rendering, object counting, spatial relations, and fine detail.
- `data/sample_prompts/drawbench_sample.txt` — 10 representative DrawBench prompts.

## 2. Full Paper Training & Evaluation Splits

As documented in Section 4.1 and Appendix B of the paper:
- **Training Pool (`25,415` prompts)**: Deduplicated union of Pick-a-Pic v2 and HPDv2 training prompts after removing all DrawBench and HPDv2 test prompts. Supply via `--set data.train_prompts=data/train_25415.txt`.
- **Main DrawBench Evaluation (`1,000` images)**: `200` prompts from DrawBench (`5` fixed-seed draws per prompt, `seed = 42`), scored with EMA weights across all 7 evaluators (`PickScore`, `CLIPScore`, `HPSv2.1`, `Aesthetic`, `ImageReward`, `HPSv3`, `DeQA`).
- **Zero-Shot Transfer Suites**: `500` disjoint HPDv2 test prompts and `553` GenEval compositional prompts (`4` draws per prompt, official Mask2Former Swin-S detector).

## 3. Released FlowPPO Checkpoints (`ckpt/`)

Official rank-32 ($\alpha = 64$) EMA PEFT LoRA adapters are hosted at [`WeiChow/FlowPPO`](https://huggingface.co/WeiChow/FlowPPO). Download into `./ckpt` via:

```bash
bash scripts/download_ckpts.sh
```

This populates `ckpt/checkpoints/{pickscore,clipscore,hpsv2,aesthetic,imagereward,hpsv3,deqa}/adapter_{config.json,model.safetensors}`.

## 4. Auxiliary Evaluator Heads (`REWARD_CKPT_PATH`)

Most evaluators (`PickScore`, `CLIPScore`, `ImageReward`, `HPSv3`, `DeQA`) download weights automatically via Hugging Face Hub. For `Aesthetic` (`sac+logos+ava1-l14-linearMSE.pth`) and offline `HPSv2.1` (`HPS_v2.1_compressed.pt`), place the head weights under `ckpt/reward_ckpts/` or set `export REWARD_CKPT_PATH=./ckpt/reward_ckpts`.
