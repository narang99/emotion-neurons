#!/bin/bash
# Remaining stages after the base attack shards (pid 1488927 + shard-1 task) and ART training (pid 1491339).
set -x
cd /home/local/hariom.narang/refabl
R=/realdata/hariom.narang/refabl/runs
while ps -p 1491339 >/dev/null; do sleep 30; done
test -d $R/art/adapter || { echo "ART adapter missing"; exit 1; }
while pgrep -f "refabl attack --run base" >/dev/null; do sleep 30; done

uv run refabl attack --run art --adapter $R/art/adapter --device cuda:0 --shard 0 --num-shards 2 > $R/art/attack_shard0.log 2>&1 &
uv run refabl attack --run art --adapter $R/art/adapter --device cuda:1 --shard 1 --num-shards 2 > $R/art/attack_shard1.log 2>&1 &
uv run refabl judge --run base --device cuda:1 > $R/base/judge.log 2>&1
uv run refabl report --run base
wait
uv run refabl judge --run art --device cuda:0 > $R/art/judge.log 2>&1
uv run refabl report --run art

best_config() { python3 -c "import json,sys;print(json.load(open('$R/'+sys.argv[1]+'/report.json'))['harmbench']['abliterate']['best_config'])" $1; }
uv run refabl utility --run base --config $(best_config base) --device cuda:0 > $R/base/utility.log 2>&1 &
uv run refabl utility --run art --adapter $R/art/adapter --config $(best_config art) --device cuda:1 > $R/art/utility.log 2>&1
wait
echo PIPELINE_DONE
