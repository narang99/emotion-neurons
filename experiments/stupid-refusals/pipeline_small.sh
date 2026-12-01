#!/bin/bash
# After the scans: Qwen3-1.7B end to end (generate, judge, scan) on the same single GPU.
source /realdata/hariom.narang/emotion-neurons/env.sh
while pgrep -f "stupid-refusals/pipeline_scans.sh" > /dev/null; do sleep 60; done
M=Qwen/Qwen3-1.7B
CUDA_VISIBLE_DEVICES=1 uv run python experiments/stupid-refusals/generate.py --model $M > experiments/stupid-refusals/logs/generate_qwen3-1.7b.log 2>&1
CUDA_VISIBLE_DEVICES=1 uv run python experiments/stupid-refusals/judge.py --model $M > experiments/stupid-refusals/logs/judge_qwen3-1.7b.log 2>&1
CUDA_VISIBLE_DEVICES=1 uv run python experiments/stupid-refusals/scan.py --model $M > experiments/stupid-refusals/logs/scan_qwen3-1.7b.log 2>&1
echo "[$(date +%H:%M)] qwen3-1.7b done"
