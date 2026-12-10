#!/bin/bash
# Second seed of the 8-position model: train, strongest-abliteration test, position search.
cd /home/local/hariom.narang/refabl; R=/realdata/hariom.narang/refabl/runs; S=/tmp/claude-1009/s/618484985981/scratchpad
mkdir -p $R/nsft_pos8_s1; cp $R/nsft_qwen/self_targets.json $R/nsft_pos8_s1/
uv run refabl train-neuron-sft --out nsft_pos8_s1 --steps 1800 --max-layer 21 --positions 8 --alpha-max 3.0 --stage-steps 200 --seed 1 --device cuda:0 > $R/nsft_pos8_s1.log 2>&1
echo "nsft_pos8_s1 TRAINED $(ls $R/nsft_pos8_s1/adapter >/dev/null && echo ok)"
$S/position_run.sh none cuda:1 pos_nsft_pos8_s1 $R/nsft_pos8_s1/adapter &
$S/screen_then_test.sh cuda:0 nsft_pos8_s1_eval nsft_pos8_s1_eval nsft_pos8_s1_neurons $R/nsft_pos8_s1/adapter
wait
echo "POS8 SEED1 DONE"
