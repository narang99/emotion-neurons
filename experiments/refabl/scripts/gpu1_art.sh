#!/bin/bash
# Paper's ART on Qwen3-8B (1000 steps), then the same grid on it (r recomputed on the ART model); judge.
cd /home/local/hariom.narang/refabl; R=/realdata/hariom.narang/refabl/runs
source /tmp/claude-1009/s/618484985981/scratchpad/grid_configs.sh
uv run refabl train-art --out art_qwen1k --steps 1000 --attack layer --device cuda:1 > $R/art_qwen1k.log 2>&1
ls $R/art_qwen1k/adapter >/dev/null || { echo "ART TRAINING FAILED"; exit 1; }; echo "ART TRAINED"
uv run refabl neuron-direction --adapter $R/art_qwen1k/adapter --run art_qwen1k_eval --neurons-run art_qwen1k_neurons --directions-run art_qwen1k_eval --upper-quantile 0.99 --rankings random0 --ks --reference-ablations $GRID --device cuda:1 > $R/grid_art.log 2>&1
uv run refabl judge --run art_qwen1k_eval --device cuda:1 > /dev/null 2>&1; echo "ART GRID DONE"
