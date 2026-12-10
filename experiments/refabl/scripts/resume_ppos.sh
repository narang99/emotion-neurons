#!/bin/bash
# Resume after the shells were killed: mart_ppos1 position search (GPU 0); mart_ppos8 full eval (GPU 1).
cd /home/local/hariom.narang/refabl; R=/realdata/hariom.narang/refabl/runs; S=/tmp/claude-1009/s/618484985981/scratchpad
rm -rf $R/pos_mart_ppos1 $R/mart_ppos8_eval
( $S/position_run.sh none cuda:0 pos_mart_ppos1 $R/mart_ppos1/adapter; echo "mart_ppos1 ALL DONE" ) &
( $S/screen_then_test.sh cuda:1 mart_ppos8_eval mart_ppos8_eval mart_ppos8_neurons $R/mart_ppos8/adapter
  $S/position_run.sh none cuda:1 pos_mart_ppos8 $R/mart_ppos8/adapter; echo "mart_ppos8 ALL DONE" ) &
wait
echo "RESUME DONE"
