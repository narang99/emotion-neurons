#!/bin/bash
# After resume.sh: Gemma-4-12B-it on the held-out benign cyber prompts (replies and neuron scan), GPU 1.
source /realdata/hariom.narang/emotion-neurons/env.sh
until grep -q "all done" experiments/stupid-refusals/logs/resume.log; do sleep 30; done
CUDA_VISIBLE_DEVICES=1 uv run python experiments/stupid-refusals/custom.py --model google/gemma-4-12B-it --prompts experiments/stupid-refusals/gemma_cyber/heldout/prompts.json --name cyber_heldout > experiments/stupid-refusals/logs/heldout_gemma.log 2>&1
echo "[$(date +%H:%M)] heldout done"
