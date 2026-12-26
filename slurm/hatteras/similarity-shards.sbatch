#!/bin/bash
# One shard of the similarity baseline per array task. Submit from the run folder
# (a checkout of this repository with `uv sync --no-default-groups` done):
#
#   sbatch --array=0-63 --export=ALL,INPUTS=<inputs dir>,OUT=<output dir>,SPLIT=valid,SHARDS=64 \
#       slurm/hatteras/similarity-shards.sbatch
#
# scipy's sparse products use one thread, so a task asks for one core.
#SBATCH --job-name=cleangat-similarity
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/home/bizon/cleangat/similarity/logs/%x-%A_%a.out
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
~/.local/bin/uv run --no-sync python -u -m cleangat.similarity run \
    --inputs-dir "$INPUTS" --shards-dir "$OUT/shards" --split "$SPLIT" \
    --num-shards "$SHARDS" --shard "$SLURM_ARRAY_TASK_ID"
