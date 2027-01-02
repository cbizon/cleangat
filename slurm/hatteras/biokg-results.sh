#!/bin/bash
# The result files behind docs/pilot/ogbl-biokg.md, from what candidate-support.sh and biokg-variants.sh left under $ROOT.
#
#   slurm/hatteras/biokg-results.sh [summary] [linked] [cuts] [variants] [composition]     (all by default)
#
# One job each, writing $ROOT/results/<name>.json. Copy those to data/biokg/ and draw the figures with `python -m cleangat.biokg_page`.
set -euo pipefail
ROOT=${ROOT:-/home/bizon/cleangat/biokg}
G=/home/bizon/cleangat
inputs() { case $1 in robokop) echo $G/other-models/inputs ;; primekg) echo $G/primekg/inputs/primekg ;; ogbl_biokg) echo $ROOT/inputs/ogbl_biokg ;; *) echo $G/other-graphs/inputs/$1 ;; esac; }
where="--variants-dir $ROOT/variants --runs-dir $ROOT/variant-runs"
kge=$ROOT/runs/ogbl_biokg
parts=("$@"); [ ${#parts[@]} -gt 0 ] || parts=(summary linked cuts variants composition)
for part in "${parts[@]}"; do
  cpus=8
  case $part in
    summary) args="--graph"; for g in robokop hetionet ogbl_biokg primekg fb15k237; do args+=" $g=$(inputs $g)=$ROOT/results/$g.npz"; done; cpus=1 ;;
    linked) args="--inputs-dir $(inputs ogbl_biokg) --runs rotate=$kge/rotate_lr0.001 distmult=$kge/distmult_lr0.001" ;;
    cuts) args="$where --workers 16"; cpus=16 ;;
    variants) args="$where" ;;
    # ROBOKOP's node types are in the copy of its inputs made for the comparison of graphs
    composition) args="--graph robokop=$G/other-graphs/inputs/robokop"; for g in hetionet ogbl_biokg primekg fb15k237; do args+=" $g=$(inputs $g)"; done; cpus=1 ;;
    *) echo "unknown part $part" >&2; exit 1 ;;
  esac
  threads=$cpus; [[ $part == cuts ]] && threads=1  # its workers are processes
  sbatch --parsable --job-name="biokg-$part" --partition=batch --cpus-per-task=$cpus --mem=64G --time=02:00:00 --output="$ROOT/logs/%x-%j.out" \
    --wrap="OMP_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads .venv/bin/python -u -m cleangat.biokg $part $args --output $ROOT/results/$part.json"
done
