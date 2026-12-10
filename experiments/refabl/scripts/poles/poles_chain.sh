#!/bin/bash
# poles_chain.sh GPU_INDEX NAME MODEL_PATH RDO_RUN: sparse orders, percentiles, analysis, firing patterns.
R=/realdata/hariom.narang/refabl/runs; S=/home/local/hariom.narang/refabl/scripts/poles
GPU=$1; NAME=$2; MODEL=$3; RDO=$4
cd /home/local/hariom.narang/emotion-neurons
while pgrep -f topk_attack.py >/dev/null || pgrep -f "refabl judge --run poles" >/dev/null; do sleep 30; done
CUDA_VISIBLE_DEVICES=$GPU uv run python $S/sparse_orders.py $MODEL $R/$RDO/rdo_direction.pt $R/$NAME > $R/${NAME}_orders.log 2>&1
CUDA_VISIBLE_DEVICES=$GPU uv run python $S/read_percentiles.py $R/$NAME > $R/${NAME}_pct.log 2>&1
uv run python $S/analyze.py $R/poles_base $R/poles_nsft_pos8 $R/$NAME > $R/${NAME}_analysis.md 2>&1
uv run python $S/firing_patterns.py $R/$NAME rdo 100 > $R/${NAME}_firing.md 2>&1
echo "$NAME POLES DONE"
