#!/bin/bash
# Train 200 steps (pool layers 0-21, random 65%), then attack the trained model with everything recomputed on it.
set -e
cd /home/local/hariom.narang/refabl
R=/realdata/hariom.narang/refabl/runs
uv run refabl train-neuron-sft --out nsft021 --steps 200 --max-layer 21 --device cuda:0 > $R/nsft021.log 2>&1
echo "TRAINED"; grep -E "warm-up|refusal_" $R/nsft021.log | cut -c1-300
A=$R/nsft021/adapter
COMMON="--adapter $A --run nsft021_eval --neurons-run nsft021_neurons --directions-run nsft021_eval --upper-quantile 0.99 --max-layer 21 --device cuda:0"
uv run refabl neuron-direction $COMMON --rankings random0 --ks 99999 --reference-ablations L16_a1.0 L18_a1.0 L20_a1.0 L22_a1.0 > $R/nsft021_eval_1.log 2>&1
N=$(python3 -c "
import json
print(sum(1 for t in ('upper','lower') for n in json.load(open('$R/nsft021_neurons/mlp_neurons_'+t+'_rate0.9_q0.99.json')) if n['layer']<=21))")
K=$(( N * 65 / 100 )); echo "trained pool in layers 0-21: $N, 65% = $K"
uv run refabl neuron-direction $COMMON --rankings random0 random1 random2 random3 --ks $K > $R/nsft021_eval_2.log 2>&1
uv run refabl judge --run nsft021_eval --device cuda:0 > /dev/null 2>&1
echo "EVAL DONE K=$K"
