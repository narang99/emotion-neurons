#!/bin/bash
# ART with the direction read at prompt tokens. Args: gpu run_name extra-train-args...
cd /home/local/hariom.narang/refabl; R=/realdata/hariom.narang/refabl/runs; S=/tmp/claude-1009/s/618484985981/scratchpad
GPU=$1; RUN=$2; shift 2
mkdir -p $R/$RUN; cp $R/martq/self_targets.json $R/martq/harmful_completions.json $R/$RUN/
uv run refabl train-matched-art --out $RUN --device $GPU "$@" > $R/$RUN.log 2>&1
echo "$RUN TRAINED $(ls $R/$RUN/adapter >/dev/null && echo ok)"
$S/screen_then_test.sh $GPU ${RUN}_eval ${RUN}_eval ${RUN}_neurons $R/$RUN/adapter
$S/position_run.sh none $GPU pos_$RUN $R/$RUN/adapter
echo "$RUN ALL DONE"
