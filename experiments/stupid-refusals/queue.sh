#!/bin/bash
# Run generate.py for several models on one GPU, one after another. Before each model, wait until the model is
# downloaded and the GPU has at least MIN_FREE_MB free (another session shares these GPUs).
#   bash experiments/stupid-refusals/queue.sh <gpu> <model> [<model> ...]
source /realdata/hariom.narang/emotion-neurons/env.sh
GPU=$1; shift
MIN_FREE_MB=50000
for MODEL in "$@"; do
  until grep -q "^$MODEL " runs/stupid-refusals-download.log 2>/dev/null || [ "$MODEL" = "Qwen/Qwen3-8B" ]; do sleep 60; done
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $GPU)" -ge $MIN_FREE_MB ]; do sleep 60; done
  SLUG=$(basename $MODEL | tr A-Z a-z)
  echo "[$(date +%H:%M)] start $MODEL on GPU $GPU"
  CUDA_VISIBLE_DEVICES=$GPU uv run python experiments/stupid-refusals/generate.py --model $MODEL > experiments/stupid-refusals/logs/generate_$SLUG.log 2>&1
  echo "[$(date +%H:%M)] done $MODEL: $(tail -1 experiments/stupid-refusals/logs/generate_$SLUG.log)"
done
