#!/bin/bash
# Copying and the main models on the complete ogbl-biokg, and its altered copies.
#
#   slurm/hatteras/complete-biokg.sh
#
# Run on the login node from a checkout with `uv sync --python 3.12` done, after
#   python -m cleangat.external_graphs ogbl_biokg --source-dir <unpacked biokg.zip, its parent> --output-dir $ROOT/inputs/ogbl_biokg
# Settings are those of every other graph (clean-models.sh, similarity-shards.sbatch). When it is done, candidate-support.sh and
# biokg-variants.sh, then biokg-results.sh, give the numbers of docs/pilot/ogbl-biokg.md.
set -euo pipefail
ROOT=${ROOT:-/home/bizon/cleangat/biokg}
HERE=$(cd "$(dirname "$0")" && pwd)
IN=$ROOT/inputs/ogbl_biokg SHARDS=64
mkdir -p "$ROOT"/{logs,copying}
array=$(sbatch --parsable --array=0-$((SHARDS - 1)) --output="$ROOT/logs/%x-%A_%a.out" --export=ALL,INPUTS="$IN",OUT="$ROOT/copying",SPLIT=valid,SHARDS=$SHARDS "$HERE/similarity-shards.sbatch")
sbatch --parsable --dependency="afterok:$array" --job-name=biokg-copying-merge --partition=batch --cpus-per-task=1 --mem=32G --time=01:00:00 --output="$ROOT/logs/%x-%j.out" \
  --wrap=".venv/bin/python -u -m cleangat.similarity merge --inputs-dir $IN --shards-dir $ROOT/copying/shards --split valid --num-shards $SHARDS --output $ROOT/copying/ranks.npz --summary $ROOT/copying/summary.json"
ROOT=$ROOT BIOKG=$ROOT/inputs "$HERE/clean-models.sh" 'ogbl_biokg-.*'
sbatch --parsable --job-name=biokg-variants-write --partition=batch --cpus-per-task=2 --mem=24G --time=01:00:00 --output="$ROOT/logs/%x-%j.out" \
  --wrap=".venv/bin/python -u -m cleangat.biokg_variants --inputs-dir $IN --output-dir $ROOT/variants"
