#!/usr/bin/env bash
# Integrated Gradients + MRAP attention for 100 correctly predicted pairs of $MRAP_EXPLAIN_CSV,
# then one figure per pair.
#   scripts/ig.sh configs/<run>.yaml [--checkpoint path.pth]
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
CONFIG="${1:?usage: scripts/ig.sh <config.yaml> [args]}"; shift
NAME=$(basename "$CONFIG" .yaml)
OUT="results/ig/$NAME"
python -m mrap.explain.integrated_gradients --config "$CONFIG" --n 100 --out-dir "$OUT" "$@"
python -m mrap.explain.figures --npz-dir "$OUT/npz" --out-dir "$OUT/figures"
