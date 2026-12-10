#!/bin/bash
cd /home/local/hariom.narang/refabl
N=nsft_eval_base
S=(baseline/none:Intact neuron_direction/score_top010:Score_top-10 neuron_direction/score_top100:Score_top-100
   neuron_direction/score_top834:Score_top-834 neuron_direction/score_top1283:All_1283
   neuron_direction/random0_top834:Random_834_s0 neuron_direction/random1_top834:Random_834_s1
   neuron_direction/random0_top100:Random_100_s0 neuron_direction/emotion_top10:Your_greedy_top-10)
while pgrep -f "refabl judge --run $N" >/dev/null; do sleep 15; done
uv run python /tmp/claude-1009/s/618484985981/scratchpad/outcomes.py $N "${S[@]}" 2>&1 | grep -v -i warn
uv run python /tmp/claude-1009/s/618484985981/scratchpad/coherence.py cuda:1 "${S[@]/#/$N:}" 2>&1 | grep -v -i -E "warn|Loading|Fetching"
