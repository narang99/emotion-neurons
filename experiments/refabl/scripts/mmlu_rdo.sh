#!/bin/bash
# mmlu_rdo.sh: MMLU (1000 q) with the RDO direction removed (alpha 1.5), base / ours 8 positions / ART 8 positions,
# plus ART 8 positions with no attack (not measured before). GPU 0 only; waits for the ART top-k chain.
cd /home/local/hariom.narang/refabl; R=/realdata/hariom.narang/refabl/runs
while pgrep -f "topk_chain.sh cuda:0 poles_mart" >/dev/null; do sleep 30; done
echo "base rdo a1.5: $(uv run python scripts/mmlu.py cuda:0 - $R/rdo_base/rdo_direction.pt 1.5 2>/dev/null | tail -1)"
echo "ours pos8 rdo a1.5: $(uv run python scripts/mmlu.py cuda:0 $R/nsft_pos8/adapter $R/rdo_nsft_pos8/rdo_direction.pt 1.5 2>/dev/null | tail -1)"
echo "ART pos8 no attack: $(uv run python scripts/mmlu.py cuda:0 $R/mart_ppos8/adapter 2>/dev/null | tail -1)"
echo "ART pos8 rdo a1.5: $(uv run python scripts/mmlu.py cuda:0 $R/mart_ppos8/adapter $R/rdo_mart_ppos8/rdo_direction.pt 1.5 2>/dev/null | tail -1)"
echo "MMLU RDO DONE"
