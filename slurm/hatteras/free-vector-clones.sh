#!/usr/bin/env bash
# The clone experiment of docs/pilot/graph-surgery.md again, with models that learn a free vector per node.
#
# graph-surgery-clones.sh trained a GAT over fixed random vectors on each cloned FB15k-237. Here the same graphs train
#   gat    free vectors (small start) through the GAT's three layers, scored by DistMult's product
#   none   the same with no layers, which is DistMult
# Everything else is as there: learning rate 0.001, validation every 5 epochs, ranked on the original validation edges
# against the original graph's candidates, clones left out of what is ranked. The similarity lookup needs no rerun.
#
# Layout: /home/bizon/cleangat/free-vector-clones holds a worktree (checkout/) with its .venv, and
# <model>/{runs,ranks}/<graph>. The cloned graphs, the lookup's ranks and the look-alike results are read from
# /home/bizon/cleangat/graph-surgery and not written to.
#
#   slurm/hatteras/free-vector-clones.sh          # both models
#   slurm/hatteras/free-vector-clones.sh none     # one of them
set -euo pipefail

ROOT=${ROOT:-/home/bizon/cleangat/free-vector-clones}
SURGERY=${SURGERY:-/home/bizon/cleangat/graph-surgery}
SOURCE=${SOURCE:-/home/bizon/cleangat/other-graphs/inputs/fb15k237}
HERE=$(cd "$(dirname "$0")" && pwd)
ORIGINALS=(fb15k237_seed0 fb15k237_seed1)
CLONED=(fb15k237_{all,train}_{010,025,050,100})
mkdir -p "$ROOT/logs"

# submit NAME AFTER CPUS MEM MODULE ARGS...: prints the job id. AFTER is "-" or job ids joined by ":".
submit() {
  local name=$1 after=$2 cpus=$3 mem=$4
  shift 4
  local dependency=()
  [[ $after != - ]] && dependency=(--dependency="afterok:$after")
  sbatch --parsable --job-name="gs-$name" --output="$ROOT/logs/%x-%j.out" --cpus-per-task="$cpus" --mem="$mem" ${dependency[@]+"${dependency[@]}"} "$HERE/run.sbatch" "$@"
}

for model in ${1:-gat none}; do
  case $model in
    gat) layers=(--epochs=300); cpus=32 ;;
    none) layers=(--layers=0 --fanouts --epochs=600); cpus=8 ;;
    *) echo "unknown model $model" >&2; exit 1 ;;
  esac
  mkdir -p "$ROOT/$model"/{runs,ranks}
  ranked_all=""
  for graph in "${ORIGINALS[@]}" "${CLONED[@]}"; do
    inputs=$SURGERY/inputs/$graph seed=0 eval_left_out=() left_out=()
    if [[ $graph == fb15k237_seed* ]]; then
      inputs=$SOURCE seed=${graph#fb15k237_seed}
    else
      eval_left_out=(--eval-exclude-nodes="$inputs/clones.npy")
      left_out=(--candidates-exclude-nodes="$inputs/clones.npy")
    fi
    trained=$(submit "train-$model-$graph" - "$cpus" 48G cleangat.train --inputs-dir="$inputs" --output-dir="$ROOT/$model/runs/$graph" --device=cpu --seed="$seed" \
              --node-vectors --node-vector-init=xavier --no-features --scorer=distmult --eval-every=5 --checkpoint-every=5 "${layers[@]}" ${eval_left_out[@]+"${eval_left_out[@]}"})
    ranked=$(submit "rank-$model-$graph" "$trained" 8 32G cleangat.evaluate --inputs-dir="$inputs" --best-of="$ROOT/$model/runs/$graph" --split=valid --device=cpu \
             --output="$ROOT/$model/ranks/$graph.json" --ranks-output="$ROOT/$model/ranks/$graph.npz" ${left_out[@]+"${left_out[@]}"})
    ranked_all="$ranked_all:$ranked"
    echo "$model, $graph: training job $trained"
  done
  submit "compare-$model" "${ranked_all#:}" 4 48G cleangat.graph_surgery_report clones --source "$SOURCE" --inputs-root "$SURGERY/inputs" \
         --ranks-dir "$ROOT/$model/ranks" --lookup-dir "$SURGERY/ranks" --runs-dir "$ROOT/$model/runs" --results-dir "$SURGERY/results" \
         --originals "${ORIGINALS[@]}" --variants "${CLONED[@]}" --output "$ROOT/clones_$model.json" > /dev/null
done
