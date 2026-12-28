#!/usr/bin/env bash
# Experiment 1A of docs/pilot/graph-surgery.md: FB15k-237 with clones added, on Hatteras.
#
# Layout, all under /home/bizon/cleangat/graph-surgery:
#   repo.git, run/   a bare repository this branch is pushed to, and a worktree of it with its .venv
#                    (uv sync --frozen --python 3.12, on the login node)
#   inputs/          one inputs directory per variant, written by this script on the login node (seconds each)
#   runs/            one directory per training run; logs/ holds each job's output
#   ranks/           per-edge validation ranks of each run and of the similarity lookup
#   results/         one small JSON per variant (cleangat.graph_lookalikes); these are all that is copied back
#
# Run on the login node from the worktree:
#   slurm/hatteras/graph-surgery-clones.sh            # everything
#   slurm/hatteras/graph-surgery-clones.sh all_025    # the variants whose name contains "all_025"
#
# Each variant is trained like the original FB15k-237 GAT (residual + LayerNorm, fixed random vectors, validation every
# 5 epochs), validated and ranked on the original validation edges against the original graph's candidates: the clones
# are left out of what is ranked (--eval-exclude-nodes, --candidates-exclude-nodes) but not out of the graph.
set -euo pipefail

ROOT=${ROOT:-/home/bizon/cleangat/graph-surgery}
SOURCE=${SOURCE:-/home/bizon/cleangat/other-graphs/inputs/fb15k237}
ONLY=${1:-}
HERE=$(cd "$(dirname "$0")" && pwd)
EPOCHS=150
SHARDS=8
mkdir -p "$ROOT"/{inputs,runs,ranks,results,logs}

# submit NAME AFTER CPUS MEM MODULE ARGS...: prints the job id. AFTER is "-" or job ids joined by ":".
submit() {
  local name=$1 after=$2 cpus=$3 mem=$4
  shift 4
  local dependency=()
  [[ $after != - ]] && dependency=(--dependency="afterok:$after")
  sbatch --parsable --job-name="gs-$name" --output="$ROOT/logs/%x-%j.out" --cpus-per-task="$cpus" --mem="$mem" ${dependency[@]+"${dependency[@]}"} "$HERE/run.sbatch" "$@"
}

# pipeline NAME INPUTS SEED [CLONES]: train, rank, look up and analyse one graph.
pipeline() {
  local name=$1 inputs=$2 seed=$3 clones=${4:-}
  if [[ -n $ONLY && $name != *"$ONLY"* ]]; then
    return
  fi
  local run=$ROOT/runs/$name left_out=() eval_left_out=() lookup_left_out=()
  if [[ -n $clones ]]; then
    eval_left_out=(--eval-exclude-nodes="$clones")
    left_out=(--candidates-exclude-nodes="$clones")
    lookup_left_out=(--candidates-exclude-nodes "$clones")
  fi
  local trained ranked shard looked_up merged
  trained=$(submit "train-$name" - 32 48G cleangat.train --inputs-dir="$inputs" --output-dir="$run" --epochs=$EPOCHS --eval-every=5 --checkpoint-every=5 \
            --seed="$seed" --device=cpu ${eval_left_out[@]+"${eval_left_out[@]}"})
  ranked=$(submit "rank-$name" "$trained" 8 32G cleangat.evaluate --inputs-dir="$inputs" --best-of="$run" --split=valid --device=cpu \
           --output="$ROOT/ranks/$name.json" --ranks-output="$ROOT/ranks/$name.npz" ${left_out[@]+"${left_out[@]}"})
  looked_up=""
  for shard in $(seq 0 $((SHARDS - 1))); do
    looked_up="$looked_up:$(submit "lookup-$name-$shard" - 1 32G cleangat.similarity run --inputs-dir "$inputs" --shards-dir "$ROOT/ranks/$name-lookup-shards" \
                            --split valid --num-shards $SHARDS --shard "$shard" ${lookup_left_out[@]+"${lookup_left_out[@]}"})"
  done
  merged=$(submit "merge-$name" "${looked_up#:}" 1 16G cleangat.similarity merge --inputs-dir "$inputs" --shards-dir "$ROOT/ranks/$name-lookup-shards" \
           --split valid --num-shards $SHARDS --output "$ROOT/ranks/$name-lookup.npz" --summary "$ROOT/ranks/$name-lookup.json" ${lookup_left_out[@]+"${lookup_left_out[@]}"})
  submit "look-$name" "$ranked:$merged" 4 48G cleangat.graph_lookalikes --inputs-dir "$inputs" --ranks "gat=$ROOT/ranks/$name.npz" \
         --similarity "similarity=$ROOT/ranks/$name-lookup.npz" --output "$ROOT/results/$name.json" > /dev/null
  echo "$name: training job $trained"
}

# The original graph again, with the same schedule: seed 0 is the dose-zero point and seed 1 says how much a seed moves it.
pipeline fb15k237_seed0 "$SOURCE" 0
pipeline fb15k237_seed1 "$SOURCE" 1

# "all": a clone copies its source's held-out edges too, as training edges (twins). "train": training edges only (bystanders).
for copy in all train; do
  for share in 0.10 0.25 0.50 1.00; do
    name=fb15k237_${copy}_${share/./}
    if [[ -n $ONLY && $name != *"$ONLY"* ]]; then
      continue
    fi
    if [[ ! -d $ROOT/inputs/$name ]]; then
      "$HOME/.local/bin/uv" run --frozen --no-sync python -m cleangat.graph_surgery clone --inputs-dir "$SOURCE" --output-dir "$ROOT/inputs/$name" \
          --share "$share" --copy "$copy" > /dev/null
    fi
    pipeline "$name" "$ROOT/inputs/$name" 0 "$ROOT/inputs/$name/clones.npy"
  done
done
