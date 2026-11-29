#!/usr/bin/env bash
# The benchmark sweep of Qwen-1 7B Chat on an H200, from a fresh clone. Resumable: rerun after a crash.
#   bash experiments/goodfire-benchmarks/run_h200.sh
# - The poles are committed (poles_qwen1_mlp/, poles_qwen1_attn/), so no poles run is needed.
# - Each arm writes qwen1/arms/<arm>.json when it ends; existing files are skipped.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
uv sync
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
uv run python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())"
mkdir -p runs
uv run python scripts/benchmarks.py --config experiments/goodfire-benchmarks/benchmarks_qwen1_h200.yaml 2>&1 | tee runs/benchmarks_qwen1.log
uv run python experiments/goodfire-benchmarks/plot.py qwen1
