#!/bin/bash
# Overnight GPU 0: train ART+curriculum and ours multi-position+curriculum, then evaluate both.
cd /home/local/hariom.narang/refabl; R=/realdata/hariom.narang/refabl/runs; S=/tmp/claude-1009/s/618484985981/scratchpad
# Trainings need ~75 GB: wait until the GPU 0 evaluation chain has finished.
while pgrep -f "[c]hain_gpu0\.sh" >/dev/null; do sleep 30; done
mkdir -p $R/mart_curr $R/nsft_pos8; cp $R/martq/self_targets.json $R/martq/harmful_completions.json $R/mart_curr/; cp $R/nsft_qwen/self_targets.json $R/nsft_pos8/
uv run refabl train-matched-art --out mart_curr --steps 1800 --alpha-max 3.0 --stage-steps 200 --device cuda:0 > $R/mart_curr.log 2>&1; echo "mart_curr TRAINED $(ls $R/mart_curr/adapter >/dev/null && echo ok)"
uv run refabl train-neuron-sft --out nsft_pos8 --steps 1800 --max-layer 21 --positions 8 --alpha-max 3.0 --stage-steps 200 --device cuda:0 > $R/nsft_pos8.log 2>&1; echo "nsft_pos8 TRAINED $(ls $R/nsft_pos8/adapter >/dev/null && echo ok)"
for RUN in mart_curr nsft_pos8; do
  $S/screen_then_test.sh cuda:0 ${RUN}_eval ${RUN}_eval ${RUN}_neurons $R/$RUN/adapter
  $S/queue_iterative.sh none cuda:0 ${RUN}_eval $R/$RUN/adapter
  $S/position_run.sh none cuda:0 pos_$RUN $R/$RUN/adapter
done
echo "NIGHT GPU0 DONE"
