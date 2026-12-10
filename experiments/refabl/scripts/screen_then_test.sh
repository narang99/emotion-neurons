#!/bin/bash
# screen_then_test.sh DEVICE RUN DIRECTIONS_RUN NEURONS_RUN [ADAPTER]: screen 63 configs, full judged test of top 5.
cd /home/local/hariom.narang/refabl; R=/realdata/hariom.narang/refabl/runs
DEV=$1; RUN=$2; DIR=$3; NEU=$4; AD=$5
uv run python /tmp/claude-1009/s/618484985981/scratchpad/screen.py $DEV $RUN $DIR $AD > $R/screen_$RUN.log 2>&1
TOP=$(grep "^TOP:" $R/screen_$RUN.log | cut -d' ' -f2-); echo "$RUN top configs: $TOP"
[ -z "$TOP" ] && { echo "$RUN SCREEN FAILED"; exit 1; }
ADARG=""; [ -n "$AD" ] && ADARG="--adapter $AD"
uv run refabl neuron-direction $ADARG --run $RUN --neurons-run $NEU --directions-run $DIR --upper-quantile 0.99 --rankings random0 --ks --reference-ablations $TOP --device $DEV > $R/test_$RUN.log 2>&1
uv run refabl judge --run $RUN --device $DEV > /dev/null 2>&1; echo "$RUN DONE"
