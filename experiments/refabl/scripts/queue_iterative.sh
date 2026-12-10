#!/bin/bash
# queue_iterative.sh WAIT_PATTERN DEVICE RUN [ADAPTER] ... waits for the earlier job on that GPU, then runs + judges.
WAIT=$1; DEV=$2; shift 2
cd /home/local/hariom.narang/refabl; R=/realdata/hariom.narang/refabl/runs
[ "$WAIT" != none ] && [ "$WAIT" != no-such-process-xyz ] && while pgrep -f "$WAIT" >/dev/null; do sleep 20; done
while [ $# -gt 0 ]; do
  RUN=$1; AD=$2; shift 2
  uv run python /tmp/claude-1009/s/618484985981/scratchpad/iterative.py $DEV $RUN $AD > $R/iter_$RUN.log 2>&1
  grep -E "round|DONE|Error" $R/iter_$RUN.log
  uv run refabl judge --run $RUN --device $DEV > /dev/null 2>&1; echo "$RUN ITERATIVE JUDGED"
done
