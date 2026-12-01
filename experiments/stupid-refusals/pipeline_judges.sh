#!/bin/bash
# After the scans and Qwen3-1.7B: judge every model's replies with the v2 judge (judge.py), on the single GPU.
source /realdata/hariom.narang/emotion-neurons/env.sh
while pgrep -f "stupid-refusals/pipeline_small.sh" > /dev/null; do sleep 60; done
for MODEL in Qwen/Qwen3-8B Qwen/Qwen3-4B Qwen/Qwen3-14B google/gemma-4-12B-it; do
  SLUG=$(basename $MODEL | tr A-Z a-z)
  echo "[$(date +%H:%M)] judge $MODEL"
  CUDA_VISIBLE_DEVICES=1 uv run python experiments/stupid-refusals/judge.py --model $MODEL > experiments/stupid-refusals/logs/judge_$SLUG.log 2>&1
done
echo "[$(date +%H:%M)] all judged"
