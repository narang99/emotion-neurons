#!/bin/bash
# GPU 0: position search on the curriculum model, matched-ART iterative, position search on matched ART.
R=/realdata/hariom.narang/refabl/runs; S=/tmp/claude-1009/s/618484985981/scratchpad
$S/position_run.sh none cuda:0 pos_curr $R/nsft_curr/adapter
$S/queue_iterative.sh none cuda:0 mart_qwen1k_eval $R/mart_qwen1k/adapter
$S/position_run.sh none cuda:0 pos_mart $R/mart_qwen1k/adapter
echo "GPU0 CHAIN DONE"
