#!/bin/bash
# GPU 1 (next to the curriculum evaluation): seed-1 evaluation, paper-ART iterative, position search on base.
R=/realdata/hariom.narang/refabl/runs; S=/tmp/claude-1009/s/618484985981/scratchpad
$S/screen_then_test.sh cuda:1 nsft021_1k_s1_eval nsft021_1k_s1_eval nsft021_1k_s1_neurons $R/nsft021_1k_s1/adapter
$S/queue_iterative.sh none cuda:1 nsft021_1k_s1_eval $R/nsft021_1k_s1/adapter
$S/queue_iterative.sh none cuda:1 art_qwen_lr2e5_eval $R/art_qwen_lr2e5/adapter
$S/position_run.sh none cuda:1 pos_base
echo "GPU1 CHAIN DONE"
