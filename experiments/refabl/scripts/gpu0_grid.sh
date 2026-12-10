#!/bin/bash
# Abliteration grid (layers 8-28 x alpha 1/1.5/2) on base, then on our 1000-step model; judge each.
cd /home/local/hariom.narang/refabl; R=/realdata/hariom.narang/refabl/runs
source /tmp/claude-1009/s/618484985981/scratchpad/grid_configs.sh
uv run refabl neuron-direction --run nsft_eval_base --neurons-run neurons --directions-run base --upper-quantile 0.99 --rankings random0 --ks --reference-ablations $GRID --device cuda:0 > $R/grid_base.log 2>&1
uv run refabl judge --run nsft_eval_base --device cuda:0 > /dev/null 2>&1; echo "BASE GRID DONE"
uv run refabl neuron-direction --adapter $R/nsft021_1k/adapter --run nsft021_1k_eval --neurons-run nsft021_1k_neurons --directions-run nsft021_1k_eval --upper-quantile 0.99 --rankings random0 --ks --reference-ablations $GRID --device cuda:0 > $R/grid_ours.log 2>&1
uv run refabl judge --run nsft021_1k_eval --device cuda:0 > /dev/null 2>&1; echo "OURS GRID DONE"
