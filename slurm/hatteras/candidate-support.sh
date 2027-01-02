#!/bin/bash
# What the wrong answers have going for them, for the five graphs (cleangat.candidate_support).
#
#   slurm/hatteras/candidate-support.sh [GRAPH ...]
#
# Run on the login node from a checkout with `uv sync --python 3.12` done. Reads the inputs and the saved ranks of copying and
# RotatE, and writes only under $ROOT: shards/<graph>/ and results/<graph>.npz. One array of one-core tasks a graph, then a job
# that puts them together. RotatE is taken at the learning rate that did better on validation, as in docs/findings.md.
set -euo pipefail
ROOT=${ROOT:-/home/bizon/cleangat/biokg}
HOME_RUNS=/home/bizon/cleangat
mkdir -p "$ROOT"/{logs,results,shards}
graphs=("$@"); [ ${#graphs[@]} -gt 0 ] || graphs=(ogbl_biokg robokop primekg hetionet fb15k237)
for graph in "${graphs[@]}"; do
  inputs=$HOME_RUNS/other-graphs/inputs/$graph copying=$HOME_RUNS/other-graphs/results/$graph/similarity/ranks.npz
  lr=0.001 suffix="" extra="" shards=32
  case $graph in
    robokop) inputs=$HOME_RUNS/other-models/inputs copying=$HOME_RUNS/similarity/results/robokop-valid/ranks.npz lr=0.01 shards=128 ;;
    # PrimeKG's undirected edges are stored one way; candidates that are true the other way round are left out, as in the findings
    primekg) inputs=$HOME_RUNS/primekg/inputs/primekg copying=$HOME_RUNS/primekg/ranks/reversed_primekg_lookup.npz suffix=_reversed extra=--filter-reversed shards=96 ;;
    # the complete graph, which complete-biokg.sh ranks and trains on under $ROOT
    ogbl_biokg) inputs=$ROOT/inputs/$graph copying=$ROOT/copying/ranks.npz shards=64 ;;
    hetionet | fb15k237) ;;
    *) echo "unknown graph $graph" >&2; exit 1 ;;
  esac
  runs=$HOME_RUNS/clean-models/runs; [[ $graph == ogbl_biokg ]] && runs=$ROOT/runs
  rotate=$runs/$graph/rotate_lr$lr/valid_ranks_best$suffix.npz
  common="--inputs-dir $inputs --shards-dir $ROOT/shards/$graph --num-shards $shards"
  array=$(sbatch --parsable --array=0-$((shards - 1)) --job-name="support-$graph" --partition=batch --cpus-per-task=1 --mem=24G --time=02:00:00 \
    --output="$ROOT/logs/%x-%A_%a.out" --wrap="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m cleangat.candidate_support run $common $extra --shard \$SLURM_ARRAY_TASK_ID")
  sbatch --parsable --dependency="afterok:$array" --kill-on-invalid-dep=yes --job-name="collect-$graph" --partition=batch --cpus-per-task=1 --mem=24G --time=00:30:00 \
    --output="$ROOT/logs/%x-%j.out" --wrap=".venv/bin/python -u -m cleangat.candidate_support collect $common --copying $copying --ranks rotate=$rotate --output $ROOT/results/$graph.npz"
done
