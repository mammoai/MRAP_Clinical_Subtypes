#!/usr/bin/env bash
# Train the two configs one after the other.   scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
for cfg in \
    configs/bra__dinov3sp__1024x2048__att__sb.yaml \
    configs/bra__convnextv2n__1024x2048__att__sb.yaml; do
  name=$(basename "$cfg" .yaml)
  mkdir -p logs
  scripts/train.sh "$cfg" 2>&1 | tee "logs/$name.log"
done
