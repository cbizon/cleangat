#!/usr/bin/env bash
# DistMult trained with every step traced (cleangat.tracin), and DistMult on ROBOKOP under different rules for false edges.
#
#   distmult-traces.sh fb        FB15k-237 unchanged and with bystander clones of 25% and 100% of its nodes, under each negative filter
#   distmult-traces.sh robokop   ROBOKOP: each filter, traced; each filter with near-duplicates never swapped for each other, not traced
#
# The runs that train on training edges alone peak early and then overfit, so on FB15k-237 they stop at 60 epochs; the others run 200.
# ROOT is laid out as in negative-rules.sh, with the traced runs under traces/.
set -euo pipefail

ROOT=${ROOT:-/home/bizon/cleangat/distmult-tracin}
SURGERY=${SURGERY:-/home/bizon/cleangat/graph-surgery}
SOURCE=${SOURCE:-/home/bizon/cleangat/other-graphs/inputs/fb15k237}
ROBOKOP=${ROBOKOP:-/home/bizon/cleangat/other-models/inputs}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$ROOT"/{logs,traces,rules,ranks/robokop}

submit() {
  local name=$1 after=$2 cpus=$3 mem=$4 dependency=()
  shift 4
  [[ $after != - ]] && dependency=(--dependency="afterok:$after")
  sbatch --parsable --job-name="gs-$name" --output="$ROOT/logs/%x-%j.out" --cpus-per-task="$cpus" --mem="$mem" ${dependency[@]+"${dependency[@]}"} "$HERE/run.sbatch" "$@"
}

case ${1:?fb or robokop} in
  fb)
    for filter in all train; do
      epochs=200
      [[ $filter == train ]] && epochs=60
      for graph in seed0 train_025 train_100; do
        inputs=$SOURCE left_out=()
        if [[ $graph != seed0 ]]; then
          inputs=$SURGERY/inputs/fb15k237_$graph
          left_out=(--eval-exclude-nodes="$inputs/clones.npy")
        fi
        submit "trace-fb-$filter-$graph" - 16 48G cleangat.tracin --inputs-dir="$inputs" --output-dir="$ROOT/traces/fb_${filter}_$graph" --node-init=xavier --epochs="$epochs" --device=cpu \
               --targets=1500 --keep-every=5 --negative-filter="$filter" ${left_out[@]+"${left_out[@]}"}
      done
    done ;;
  robokop)
    pairs=$(submit robokop-pairs - 8 120G cleangat.negatives overlap-pairs --threshold=0.5 --inputs-dir="$ROBOKOP" --output="$ROOT/rules/robokop_pairs_050.npy")
    for filter in all train; do
      submit "count-robokop-$filter" "$pairs" 8 120G cleangat.negatives count --inputs-dir="$ROBOKOP" --pairs="$ROOT/rules/robokop_pairs_050.npy" --negative-filter="$filter" \
             --output="$ROOT/ranks/robokop/count_$filter.json"
      plain=$(submit "trace-robokop-$filter" - 16 64G cleangat.tracin --inputs-dir="$ROBOKOP" --output-dir="$ROOT/traces/robokop_${filter}_plain" --epochs=50 --device=cpu \
              --targets=1500 --keep-every=5 --single-edges --negative-filter="$filter")
      spared=$(submit "train-robokop-$filter-pairs" "$pairs" 16 120G cleangat.kge --inputs-dir="$ROBOKOP" --output-dir="$ROOT/traces/robokop_${filter}_pairs" --model=distmult --epochs=50 --device=cpu \
               --negative-filter="$filter" --near-duplicates="$ROOT/rules/robokop_pairs_050.npy")
      for run in "plain:$plain" "pairs:$spared"; do
        for split in valid test; do
          submit "rank-robokop-$filter-${run%:*}-$split" "${run#*:}" 16 32G cleangat.evaluate --inputs-dir="$ROBOKOP" --best-of="$ROOT/traces/robokop_${filter}_${run%:*}" --split="$split" --device=cpu \
                 --output="$ROOT/ranks/robokop/${filter}_${run%:*}_$split.json" --ranks-output="$ROOT/ranks/robokop/${filter}_${run%:*}_$split.npz"
        done
      done
    done ;;
  *) echo "unknown graph $1" >&2; exit 1 ;;
esac
