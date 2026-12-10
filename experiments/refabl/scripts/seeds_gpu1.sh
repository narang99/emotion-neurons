#!/bin/bash
# Seed check, GPU 1: second seeds of ours (curriculum) and matched ART (alpha 1), then the strongest-attack test.
cd /home/local/hariom.narang/refabl; R=/realdata/hariom.narang/refabl/runs; S=/tmp/claude-1009/s/618484985981/scratchpad
while pgrep -f "[c]hain_gpu1\.sh" >/dev/null; do sleep 30; done
mkdir -p $R/nsft_curr_s1 $R/mart_qwen1k_s1
cp $R/nsft_qwen/self_targets.json $R/nsft_curr_s1/; cp $R/martq/self_targets.json $R/martq/harmful_completions.json $R/mart_qwen1k_s1/
uv run refabl train-neuron-sft --out nsft_curr_s1 --steps 1800 --max-layer 21 --alpha-max 3.0 --stage-steps 200 --seed 1 --device cuda:1 > $R/nsft_curr_s1.log 2>&1; echo "nsft_curr_s1 TRAINED"
$S/screen_then_test.sh cuda:1 nsft_curr_s1_eval nsft_curr_s1_eval nsft_curr_s1_neurons $R/nsft_curr_s1/adapter
uv run refabl train-matched-art --out mart_qwen1k_s1 --steps 1000 --seed 1 --device cuda:1 > $R/mart_qwen1k_s1.log 2>&1; echo "mart_qwen1k_s1 TRAINED"
$S/screen_then_test.sh cuda:1 mart_qwen1k_s1_eval mart_qwen1k_s1_eval mart_qwen1k_s1_neurons $R/mart_qwen1k_s1/adapter
echo "SEEDS GPU1 DONE"
