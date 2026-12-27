#!/bin/bash
# Copy the small result files of each graph from Hatteras into data/other_graphs/. Run from the repository root on the laptop.
set -euo pipefail
for graph in robokop hetionet ogbl_biokg optimuskg primekg fb15k237; do
  mkdir -p data/other_graphs/$graph
  rsync -a --include='*.json' --include='*.jsonl' --exclude='*' hatteras:cleangat/other-graphs/results/$graph/ data/other_graphs/$graph/ 2>/dev/null || echo "nothing for $graph"
done
