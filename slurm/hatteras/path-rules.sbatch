#!/bin/bash
# One task of path-rules.sh: `python -m $MODULE <arguments>` (default cleangat.path_rules), with the array index, if any, as the shard.
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=12:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
exec "$HOME/.local/bin/uv" run --frozen --no-sync python -u -m "${MODULE:-cleangat.path_rules}" "$@" ${SLURM_ARRAY_TASK_ID:+--shard="$SLURM_ARRAY_TASK_ID"}
