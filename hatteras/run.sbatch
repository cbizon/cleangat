#!/bin/bash
# Run one module of this project on a Hatteras batch node.
#
#   sbatch --job-name=NAME --cpus-per-task=N --mem=XG --time=H:MM:SS hatteras/run.sbatch cleangat.MODULE ARGS...
#
# Expects the checkout at ~/cleangat/other-graphs/run with its environment built by `uv sync --python 3.12`
# on the login node (batch nodes are not relied on for internet). Torch takes its thread count from the allocation.
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/bizon/cleangat/other-graphs/logs/%x-%j.out
set -euo pipefail
cd /home/bizon/cleangat/other-graphs/run
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
exec .venv/bin/python -u -m "$@"
