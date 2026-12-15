#!/usr/bin/env bash
# Runs inside a Hugging Face job (started by scripts/launch_hf_job.sh).
# Clones this repo at $COMMIT, runs $SCRIPT once per step in $STEPS, and after each step uploads $PATHS as one
# tarball to $UPLOAD_URL (a presigned S3 PUT URL). It uploads again on exit, so a crash keeps the finished steps.
# $INPUT_URL (optional, a presigned S3 GET URL) is the tarball of an earlier job, unpacked into the clone first.
set -uo pipefail

upload() {
    local present=()
    for p in $PATHS; do [ -e "/repo/$p" ] && present+=("$p"); done
    [ ${#present[@]} -gt 0 ] || return 0
    tar czf /tmp/out.tgz -C /repo "${present[@]}" &&
        curl -sf -X PUT -T /tmp/out.tgz "$UPLOAD_URL" &&
        echo "[job] uploaded $(du -h /tmp/out.tgz | cut -f1): ${present[*]}"
}
trap upload EXIT
set -e

git clone -q https://github.com/narang99/emotion-neurons /repo
cd /repo
git checkout -q "$COMMIT"
echo "[job] commit $(git rev-parse HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ -n "${INPUT_URL:-}" ]; then curl -sf "$INPUT_URL" | tar xz -C /repo && echo "[job] input unpacked"; fi
git checkout -q -- "*.py" "*.sh"  # the input can hold older copies of the scripts
uv sync --frozen -q
uv run python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('[job] torch', torch.__version__)"
for step in $STEPS; do
    uv run python "$SCRIPT" --step "$step"
    upload
done
