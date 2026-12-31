#!/usr/bin/env bash
# Submit the CPU runs behind docs/pilot/distmult-vectors.md to Slurm on Hatteras. Run on the login node; it only submits jobs.
#
# Layout, all under /home/bizon/cleangat/distmult-vectors:
#   checkout/   a clone at the commit being run, with its .venv (uv sync --frozen --python 3.12, on the login node)
#   runs/       seed1/ and seed2/, DistMult retrained from other seeds; logs/ holds each job's output
# The inputs and the first seed's checkpoint are read where earlier sessions left them and are not written to.
#
#   cd ~/cleangat/distmult-vectors/checkout && slurm/hatteras/distmult-vectors.sh          # everything
#   cd ~/cleangat/distmult-vectors/checkout && slurm/hatteras/distmult-vectors.sh '^seed'  # the jobs whose name matches the regular expression
#
# Each `job` line is: a name, the jobs it waits for (comma-separated, or -), cores, memory, then the module and its arguments.
# tests/test_slurm_distmult_vectors.py checks every line against the command line it calls.
set -euo pipefail

ROOT=${ROOT:-/home/bizon/cleangat/distmult-vectors}
INPUTS=${INPUTS:-/home/bizon/cleangat/other-models/inputs}
FIRST=${FIRST:-/home/bizon/cleangat/other-models/runs/distmult_lr0.001}
RUNS=$ROOT/runs
ONLY=${1:-}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$RUNS/logs"
SUBMITTED=""

job() {
  local name=$1 after=$2 cpus=$3 mem=$4 wait_for="" other id
  shift 4
  if [[ -n $ONLY && ! $name =~ $ONLY ]]; then
    return
  fi
  if [[ $after != - ]]; then
    for other in ${after//,/ }; do
      for id in $SUBMITTED; do
        # a job left out by the name filter is taken to have finished already
        [[ $id == "$other="* ]] && wait_for="$wait_for:${id#*=}"
      done
    done
  fi
  id=$(sbatch --parsable --job-name="dv-$name" --cpus-per-task="$cpus" --mem="$mem" --output="$RUNS/logs/%x-%j.out" \
       ${wait_for:+--dependency="afterok$wait_for"} "$HERE/run.sbatch" "$@")
  SUBMITTED="$SUBMITTED $name=$id"
  echo "$name: job $id"
}

# DistMult again from two other seeds: everything else is the run every page reports (seed 0, other-models/runs/distmult_lr0.001).
for seed in 1 2; do
  job seed$seed - 16 24G cleangat.kge --inputs-dir="$INPUTS" --output-dir="$RUNS/seed$seed" --model=distmult --dim=256 --learning-rate=0.001 --epochs=50 --seed=$seed --device=cpu
done
