#!/usr/bin/env bash
# Which made-up edges training calls false, and what that does on FB15k-237 with bystander clones (docs/pilot/distmult-tracin.md).
#
# DistMult as in free-vector-clones.sh `none`: same settings, schedule, seed, ranked edges and candidates. Only the false edges change.
#   all      a made-up edge is redrawn if it is an edge of any split (what every earlier run did)
#   train    it is redrawn only if it is a training edge
# and, on the cloned graphs, on top of either:
#   heldout  the clones' versions of the held-out edges are never drawn either (a diagnostic: it uses the held-out edges)
#   copies   the clones' versions of the training edges are never drawn
#   pairs    a node is never swapped for its clone, nor a clone for its original
# scrambled_* are the cloned graphs with the clones made to resemble nobody (cleangat.graph_surgery scramble).
# Two more on the unchanged graph:
#   valid    validation edges are shielded and test edges are not; both are ranked
#   decoys   a graph whose "validation" edges are made up (cleangat.negatives decoys), with each filter: shielded under `all`, not under `train`
#
# Layout: ROOT holds the code (checkout/) with its .venv, inputs/ for the scrambled graphs, rules/ for the files of edges and pairs, and
# runs/ and ranks/ by <filter>_<rule>/<graph>. The cloned graphs are read from SURGERY and not written to. Preparing the inputs takes seconds.
set -euo pipefail

ROOT=${ROOT:-/home/bizon/cleangat/distmult-tracin}
SURGERY=${SURGERY:-/home/bizon/cleangat/graph-surgery}
SOURCE=${SOURCE:-/home/bizon/cleangat/other-graphs/inputs/fb15k237}
ONLY=${1:-}
HERE=$(cd "$(dirname "$0")" && pwd)
DOSES=(010 025 050 100)
mkdir -p "$ROOT"/{logs,inputs,rules,runs,ranks}

submit() {
  local name=$1 after=$2 cpus=$3 mem=$4 dependency=()
  shift 4
  [[ $after != - ]] && dependency=(--dependency="afterok:$after")
  sbatch --parsable --job-name="gs-$name" --output="$ROOT/logs/%x-%j.out" --cpus-per-task="$cpus" --mem="$mem" ${dependency[@]+"${dependency[@]}"} "$HERE/run.sbatch" "$@"
}

# run FILTER RULE GRAPH: train, then rank the best epoch on the original validation edges against the original candidates.
run() {
  local filter=$1 rule=$2 graph=$3 inputs seed=0 eval_left_out=() left_out=() avoid=() arm=$1_$2 dose=${3##*_}
  if [[ -n $ONLY && $arm-$graph != *"$ONLY"* ]]; then
    return
  fi
  case $graph in
    seed*) inputs=$SOURCE seed=${graph#seed} ;;
    decoys) inputs=$ROOT/inputs/fb15k237_decoys ;;
    train_*) inputs=$SURGERY/inputs/fb15k237_$graph ;;
    scrambled_*) inputs=$ROOT/inputs/fb15k237_$graph ;;
  esac
  if [[ $graph == train_* || $graph == scrambled_* ]]; then
    eval_left_out=(--eval-exclude-nodes="$inputs/clones.npy")
    left_out=(--candidates-exclude-nodes="$inputs/clones.npy")
  fi
  case $rule in
    plain) ;;
    heldout) avoid=(--never-false="$ROOT/rules/heldout_$dose.npz") ;;
    copies) avoid=(--never-false="$ROOT/rules/copies_$dose.npz") ;;
    valid) avoid=(--never-false="$ROOT/rules/valid.npz") ;;
    pairs) avoid=(--near-duplicates="$ROOT/rules/pairs_$dose.npy") ;;
  esac
  mkdir -p "$ROOT/runs/$arm" "$ROOT/ranks/$arm"
  local trained
  trained=$(submit "train-$arm-$graph" - 8 32G cleangat.train --inputs-dir="$inputs" --output-dir="$ROOT/runs/$arm/$graph" --device=cpu --seed="$seed" \
            --node-vectors --node-vector-init=xavier --no-features --scorer=distmult --eval-every=5 --checkpoint-every=5 --layers=0 --fanouts --epochs=600 \
            --negative-filter="$filter" ${avoid[@]+"${avoid[@]}"} ${eval_left_out[@]+"${eval_left_out[@]}"})
  submit "rank-$arm-$graph" "$trained" 8 32G cleangat.evaluate --inputs-dir="$inputs" --best-of="$ROOT/runs/$arm/$graph" --split=valid --device=cpu \
         --output="$ROOT/ranks/$arm/$graph.json" --ranks-output="$ROOT/ranks/$arm/$graph.npz" ${left_out[@]+"${left_out[@]}"} > /dev/null
  if [[ $rule == valid ]]; then
    submit "ranktest-$arm-$graph" "$trained" 8 32G cleangat.evaluate --inputs-dir="$inputs" --best-of="$ROOT/runs/$arm/$graph" --split=test --device=cpu \
           --output="$ROOT/ranks/$arm/$graph-test.json" --ranks-output="$ROOT/ranks/$arm/$graph-test.npz" > /dev/null
  fi
  echo "$arm, $graph: training job $trained"
}

python() { "$HOME/.local/bin/uv" run --frozen --no-sync python -m "$@"; }
if [[ -z ${PREPARED:-} ]]; then
  for dose in "${DOSES[@]}"; do
    graph=$SURGERY/inputs/fb15k237_train_$dose
    [[ -e $ROOT/rules/heldout_$dose.npz ]] || python cleangat.negatives clone-versions --of held-out --inputs-dir "$graph" --output "$ROOT/rules/heldout_$dose.npz"
    [[ -e $ROOT/rules/copies_$dose.npz ]] || python cleangat.negatives clone-versions --of train --inputs-dir "$graph" --output "$ROOT/rules/copies_$dose.npz"
    [[ -e $ROOT/rules/pairs_$dose.npy ]] || python cleangat.negatives clone-pairs --inputs-dir "$graph" --output "$ROOT/rules/pairs_$dose.npy"
    [[ -e $ROOT/inputs/fb15k237_scrambled_$dose ]] || python cleangat.graph_surgery scramble --inputs-dir "$graph" --output-dir "$ROOT/inputs/fb15k237_scrambled_$dose"
  done
  [[ -e $ROOT/rules/valid.npz ]] || python cleangat.negatives split-edges --split valid --inputs-dir "$SOURCE" --output "$ROOT/rules/valid.npz"
  [[ -e $ROOT/inputs/fb15k237_decoys ]] || python cleangat.negatives decoys --inputs-dir "$SOURCE" --output "$ROOT/inputs/fb15k237_decoys"
fi

run train valid seed0
for filter in all train; do run "$filter" plain decoys; done
for seed in 0 1; do run train plain "seed$seed"; done
for dose in "${DOSES[@]}"; do
  run train plain "train_$dose"
  for filter in all train; do run "$filter" plain "scrambled_$dose"; done
  run all heldout "train_$dose"
  for rule in copies pairs; do
    for filter in all train; do run "$filter" "$rule" "train_$dose"; done
  done
done
