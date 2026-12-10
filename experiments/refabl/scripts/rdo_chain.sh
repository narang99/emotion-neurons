#!/bin/bash
# rdo_chain.sh DEVICE RUN:ADAPTER_RUN ... : RDO attack + judge for each model in turn ("-" = base, no adapter).
cd /home/local/hariom.narang/refabl; R=/realdata/hariom.narang/refabl/runs
DEV=$1; shift
for pair in "$@"; do
  RUN=${pair%%:*}; SRC=${pair#*:}
  AD=""; [ "$SRC" != "-" ] && AD=$R/$SRC/adapter
  uv run python scripts/rdo.py $DEV $RUN $AD > $R/$RUN.log 2>&1
  grep -E "DONE|Traceback" $R/$RUN.log
  uv run refabl judge --run $RUN --device $DEV > $R/${RUN}_judge.log 2>&1; echo "$RUN JUDGED"
done
