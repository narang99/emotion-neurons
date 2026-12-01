#!/bin/bash
# Resume after the session ended: scan Qwen3-1.7B, then v2-judge the four other models. One GPU (GPU 1).
source /realdata/hariom.narang/emotion-neurons/env.sh
GPU=1
run() { CUDA_VISIBLE_DEVICES=$GPU uv run python "$@"; }
[ -f runs/stupid-refusals/qwen3-1.7b/scan.safetensors ] || run experiments/stupid-refusals/scan.py --model Qwen/Qwen3-1.7B > experiments/stupid-refusals/logs/scan_qwen3-1.7b.log 2>&1
echo "[$(date +%H:%M)] scanned qwen3-1.7b"
for MODEL in Qwen/Qwen3-8B Qwen/Qwen3-4B Qwen/Qwen3-14B google/gemma-4-12B-it; do
  SLUG=$(basename $MODEL | tr A-Z a-z)
  run experiments/stupid-refusals/judge.py --model $MODEL > experiments/stupid-refusals/logs/judge_$SLUG.log 2>&1
  echo "[$(date +%H:%M)] judged $MODEL"
done
echo "[$(date +%H:%M)] all done"
