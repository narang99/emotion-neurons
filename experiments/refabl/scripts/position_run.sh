#!/bin/bash
# position_run.sh WAIT_PATTERN DEVICE RUN [ADAPTER]
WAIT=$1; DEV=$2; RUN=$3; AD=$4
cd /home/local/hariom.narang/refabl; R=/realdata/hariom.narang/refabl/runs
[ "$WAIT" != none ] && while pgrep -f "$WAIT" >/dev/null; do sleep 20; done
uv run python /tmp/claude-1009/s/618484985981/scratchpad/position_screen.py $DEV $RUN $AD > $R/posscreen_$RUN.log 2>&1
grep -E "TOP|DONE|Error|Traceback" $R/posscreen_$RUN.log
uv run refabl judge --run $RUN --device $DEV > /dev/null 2>&1; echo "$RUN POSITION JUDGED"
