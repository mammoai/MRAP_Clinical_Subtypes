#!/usr/bin/env bash
# Train one MRAP model with DDP (torchrun, gloo) on the GPUs in CUDA_VISIBLE_DEVICES (default 0,1,2,3).
#   scripts/train.sh configs/<config>.yaml [extra mrap.train args]
# Bit-for-bit reruns need the same number of GPUs (4 in the article) and deterministic: true
# (docs/REPLICATION.md).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
CONFIG="${1:?usage: scripts/train.sh <config.yaml> [args]}"; shift
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export DDP_BACKEND=gloo
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
NPROC=$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")
torchrun --nproc_per_node="$NPROC" \
    -m mrap.train --config "$CONFIG" "$@"
