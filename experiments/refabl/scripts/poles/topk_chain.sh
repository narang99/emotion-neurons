#!/bin/bash
# topk_chain.sh DEVICE POLES_NAME [ADAPTER]: top-k directions (emotion-neurons venv), attack screen + test, judge.
R=/realdata/hariom.narang/refabl/runs; S=/home/local/hariom.narang/refabl/scripts/poles
DEV=$1; NAME=$2; AD=$3
(cd /home/local/hariom.narang/emotion-neurons && uv run python $S/topk_directions.py $R/$NAME) > $R/${NAME}_topkdir.log 2>&1
grep -E "cosine|DONE|Traceback" $R/${NAME}_topkdir.log
cd /home/local/hariom.narang/refabl
uv run python $S/topk_attack.py $DEV $R/$NAME $AD > $R/${NAME}_topk.log 2>&1
grep -E "harmful|DONE|Traceback" $R/${NAME}_topk.log
uv run refabl judge --run ${NAME}_topk --device $DEV > /dev/null 2>&1; echo "$NAME TOPK JUDGED"
