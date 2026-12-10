#!/bin/bash
# 8-position model: strongest-abliteration screen+test and iterative on GPU 1; position search on GPU 0 after the
# current pos_mart_curr judge finishes.
cd /home/local/hariom.narang/refabl; R=/realdata/hariom.narang/refabl/runs; S=/tmp/claude-1009/s/618484985981/scratchpad
( while pgrep -f "[p]osition_run.sh none cuda:0 pos_mart_curr" >/dev/null; do sleep 30; done
  echo "pos_mart_curr FINISHED"
  $S/position_run.sh none cuda:0 pos_nsft_pos8 $R/nsft_pos8/adapter ) &
$S/screen_then_test.sh cuda:1 nsft_pos8_eval nsft_pos8_eval nsft_pos8_neurons $R/nsft_pos8/adapter
$S/queue_iterative.sh none cuda:1 nsft_pos8_eval $R/nsft_pos8/adapter
wait
echo "POS8 ALL DONE"
