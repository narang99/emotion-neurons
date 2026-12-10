#!/bin/bash
# Overnight GPU 1: after the current GPU 1 jobs, benchmarks (Alpaca + MMLU) for every trained model.
cd /home/local/hariom.narang/refabl; R=/realdata/hariom.narang/refabl/runs; S=/tmp/claude-1009/s/618484985981/scratchpad
while pgrep -f "[c]hain_gpu1\.sh" >/dev/null || pgrep -f "[e]val_after_train.sh .*nsft_curr" >/dev/null; do sleep 30; done
$S/benchmarks.sh cuda:1 ours_curr:$R/nsft_curr/adapter art_matched:$R/mart_qwen1k/adapter ours_s1:$R/nsft021_1k_s1/adapter
while [ ! -d $R/nsft_pos8/adapter ]; do sleep 60; done
$S/benchmarks.sh cuda:1 art_matched_curr:$R/mart_curr/adapter ours_pos8:$R/nsft_pos8/adapter
echo "NIGHT GPU1 DONE"
