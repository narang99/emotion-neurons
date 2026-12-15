#!/usr/bin/env bash
# Starts one experiment script as a Hugging Face GPU job, at the commit you have checked out (it must be pushed).
#
#   scripts/launch_hf_job.sh <flavor> <timeout> <name> <script> "<steps>" "<paths to upload>"
#
# Examples:
#   scripts/launch_hf_job.sh l4x1 5h qwen-refusal experiments/qwen/refusal.py \
#       "direction sparse generate" "experiments/qwen/refusal"
#   scripts/launch_hf_job.sh a100-large 10h qwen-defense experiments/qwen/defense.py \
#       "train attack" "experiments/qwen/defense runs/qwen/defense/adapter"
#   GATED=1 scripts/launch_hf_job.sh l4x1 3h llama-refusal experiments/llama/refusal.py \
#       "direction sparse medians hydra generate" "experiments/llama/refusal"
#
#   INPUT=qwen-wanda-masks scripts/launch_hf_job.sh l4x1 2h qwen-wanda-damage experiments/qwen-wanda/wanda.py \
#       "damage" "experiments/qwen-wanda"
#
# INPUT=<name> unpacks the outputs of the earlier job <name> into the clone before the first step.
# GATED=1 passes your Hugging Face token to the job as a secret. Only a gated model needs it.
# Needs: `hf auth login` with a token that can start Jobs; AWS credentials that can write to $S3_BUCKET.
# The job gets only a presigned upload URL for one object, never the AWS credentials.
# Outputs: s3://$S3_BUCKET/$S3_PREFIX/<name>/out.tgz. Fetch and unpack them from the repo root with
#   aws s3 cp s3://$S3_BUCKET/$S3_PREFIX/<name>/out.tgz - | tar xz
# The job releases its GPU when the script exits. Watch it with `hf jobs logs <id>`; stop it with `hf jobs cancel <id>`.
set -euo pipefail
[ $# -eq 6 ] || { sed -n 2,26p "$0"; exit 1; }
flavor=$1 timeout=$2 name=$3 script=$4 steps=$5 paths=$6
bucket=${S3_BUCKET:-narang99-private}
prefix=${S3_PREFIX:-emotion-neurons}

commit=$(git rev-parse HEAD)
git branch -r --contains "$commit" | grep -q . || { echo "commit $commit is not pushed"; exit 1; }

presigned() { # put_object|get_object, job name
    uvx --quiet --with boto3 python - "$bucket" "$prefix/$2/out.tgz" "$1" <<'PY'
import sys, boto3
bucket, key, action = sys.argv[1:]
region = boto3.client("s3").get_bucket_location(Bucket=bucket)["LocationConstraint"] or "us-east-1"
s3 = boto3.client("s3", region_name=region)
print(s3.generate_presigned_url(action, Params={"Bucket": bucket, "Key": key}, ExpiresIn=7 * 24 * 3600))
PY
}
url=$(presigned put_object "$name")
input_url=${INPUT:+$(presigned get_object "$INPUT")}

echo "commit $commit, outputs to s3://$bucket/$prefix/$name/out.tgz"
UPLOAD_URL=$url INPUT_URL=$input_url hf jobs run -d --flavor "$flavor" --timeout "$timeout" --secrets UPLOAD_URL ${INPUT:+--secrets INPUT_URL} ${GATED:+--secrets HF_TOKEN} \
    -e COMMIT="$commit" -e SCRIPT="$script" -e STEPS="$steps" -e PATHS="$paths" \
    ghcr.io/astral-sh/uv:python3.13-bookworm \
    bash -c 'curl -sfL "https://raw.githubusercontent.com/narang99/emotion-neurons/$COMMIT/scripts/hf_job.sh" -o /tmp/hf_job.sh && bash /tmp/hf_job.sh'
