#!/usr/bin/env bash
# Download the S8-S11 rankings and reports from the Modal volume (not the embedding caches).
#   bash scripts/fetch_gpu_outputs.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/gpu
for tag in e5_frozen e5_ft; do
  mkdir -p "work/dense/$tag"
  for f in $(modal volume ls reteco-2a "a3/dense/$tag" | grep -E '\.(npz|json)$'); do
    modal volume get --force reteco-2a "$f" "work/dense/$tag/$(basename "$f")" > /dev/null
  done
  cp "work/dense/$tag/report.json" "results/gpu/dense_$tag.json"
done
for stage in select final; do
  modal volume get --force reteco-2a "a3/results/finetune/$stage.json" "results/gpu/finetune_$stage.json" > /dev/null
done
ls -la work/dense/e5_frozen work/dense/e5_ft results/gpu
