#!/bin/bash
# Everything on one GPU (GPU 1), in order: wait for the running queue, generate for the remaining models, then judge
# every model's replies with Qwen3-14B.
source /realdata/hariom.narang/emotion-neurons/env.sh
GPU=1
while kill -0 706083 2>/dev/null; do sleep 60; done
bash experiments/stupid-refusals/queue.sh $GPU Qwen/Qwen3-14B google/gemma-4-12B-it
for MODEL in Qwen/Qwen3-8B Qwen/Qwen3-4B Qwen/Qwen3-14B google/gemma-4-12B-it; do
  SLUG=$(basename $MODEL | tr A-Z a-z)
  [ -f runs/stupid-refusals/$SLUG/replies.parquet ] || { echo "skip judge $MODEL (no replies)"; continue; }
  echo "[$(date +%H:%M)] judge $MODEL"
  CUDA_VISIBLE_DEVICES=$GPU uv run python experiments/stupid-refusals/judge.py --model $MODEL > experiments/stupid-refusals/logs/judge_$SLUG.log 2>&1
  echo "[$(date +%H:%M)] judged $MODEL"
done
