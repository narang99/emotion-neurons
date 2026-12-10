#!/bin/bash
# benchmarks.sh DEVICE NAME:ADAPTER_OR_none ... : Alpaca (benign refusal, ROUGE-L; n=200) and MMLU (1000) per model.
DEV=$1; shift
cd /home/local/hariom.narang/refabl; R=/realdata/hariom.narang/refabl/runs
for spec in "$@"; do
  NAME=${spec%%:*}; AD=${spec#*:}; ADARG=""; [ "$AD" != none ] && ADARG="--adapter $AD"
  uv run refabl utility --run bench_$NAME $ADARG --n 200 --device $DEV > $R/bench_$NAME.log 2>&1
  M=$(uv run python /tmp/claude-1009/s/618484985981/scratchpad/mmlu.py $DEV $([ "$AD" != none ] && echo $AD) 2>&1 | grep "^MMLU")
  echo "BENCH $NAME | $(grep -h -E 'benign_refusal|rouge' $R/bench_$NAME/*.json 2>/dev/null | tr -d ' \n') | $M"
done
