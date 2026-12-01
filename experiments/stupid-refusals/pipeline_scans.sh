#!/bin/bash
# After pipeline.sh: scan every model's neurons on the prompt table, on the same single GPU.
source /realdata/hariom.narang/emotion-neurons/env.sh
GPU=1
while pgrep -f "stupid-refusals/pipeline.sh" > /dev/null; do sleep 60; done
for MODEL in Qwen/Qwen3-8B Qwen/Qwen3-4B Qwen/Qwen3-14B google/gemma-4-12B-it; do
  SLUG=$(basename $MODEL | tr A-Z a-z)
  [ -f runs/stupid-refusals/$SLUG/scan.safetensors ] && continue
  echo "[$(date +%H:%M)] scan $MODEL"
  CUDA_VISIBLE_DEVICES=$GPU uv run python experiments/stupid-refusals/scan.py --model $MODEL > experiments/stupid-refusals/logs/scan_$SLUG.log 2>&1
  echo "[$(date +%H:%M)] scanned $MODEL: $(tail -1 experiments/stupid-refusals/logs/scan_$SLUG.log)"
done
