#!/bin/bash
# eval_after_train.sh TRAIN_PATTERN DEVICE TRAIN_RUN : wait for training, then screen+test and iterative abliteration.
PAT=$1; DEV=$2; RUN=$3
R=/realdata/hariom.narang/refabl/runs; S=/tmp/claude-1009/s/618484985981/scratchpad
while pgrep -f "$PAT" >/dev/null; do sleep 20; done
[ -d $R/$RUN/adapter ] || { echo "$RUN TRAINING FAILED"; exit 1; }; echo "$RUN TRAINED"
$S/screen_then_test.sh $DEV ${RUN}_eval ${RUN}_eval ${RUN}_neurons $R/$RUN/adapter
$S/queue_iterative.sh "no-such-process-xyz" $DEV ${RUN}_eval $R/$RUN/adapter
