#!/usr/bin/env bash
# Run all benchmark and correctness workloads on one GPU.
set -euo pipefail
cd "$(dirname "$0")"
export RESULTS_DIR="${1:-replay}"
for model in qwen internvl; do
    bash run.sh "$model" base 1
    bash run.sh "$model" changed 2
    bash run.sh "$model" changed 3
    bash run.sh "$model" base 4
done
.venv/bin/python summarize.py "$RESULTS_DIR" > "$RESULTS_DIR/summary.json"
for model in qwen internvl; do
    bash run.sh "$model" changed invariant
    bash run.sh "$model" changed reload
done
