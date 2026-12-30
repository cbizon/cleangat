#!/bin/bash
# One CPU job on Hatteras: runs `python -m <module> <arguments>` in the checkout it is submitted from.
# Submitted by submit.sh, which names the job and sets the dependencies; see its header for the layout.
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=2-00:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# torch otherwise starts a thread per core of the node, whatever the job was given.
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
# --frozen --no-sync: the environment was built once on the login node; compute nodes need no network.
exec "$HOME/.local/bin/uv" run --frozen --no-sync python -u -m "$@"
