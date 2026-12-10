#!/bin/bash
# Same extra attacks on base Qwen: 65% subsets seeds 2-3, r removal at L18 and L22.
cd /home/local/hariom.narang/refabl
uv run refabl neuron-direction --run nsft_eval_base --neurons-run neurons --directions-run base --upper-quantile 0.99 --max-layer 21 --rankings random2 random3 --ks 834 --reference-ablations L18_a1.0 L22_a1.0 --device cuda:1 > /realdata/hariom.narang/refabl/runs/base_extra.log 2>&1
uv run refabl judge --run nsft_eval_base --device cuda:1 > /dev/null 2>&1
echo "BASE EXTRA DONE"
