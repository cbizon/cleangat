#!/usr/bin/env bash
# Experiment 1B of docs/pilot/graph-surgery.md: ROBOKOP with look-alikes thinned out, on Hatteras.
#
#   slurm/hatteras/graph-surgery-thinned.sh NAME lookup    # the similarity lookup only; the GAT ranks are already in ranks/
#   slurm/hatteras/graph-surgery-thinned.sh NAME train     # also train and rank the GAT, with text and with fixed random vectors
#
# NAME is a thinning: $ROOT/excluded/NAME.npy lists the nodes it leaves out (cleangat.twins or cleangat.graph_surgery thin).
# Run on the login node from the worktree; see graph-surgery-clones.sh for the layout.
#
# Four predictors are ranked on the same edges (the validation edges that touch no left-out node) against the same
# candidates (drawn from the training edges that touch none):
#   lookup_thinned, gat_*_thinned   look-alikes read from, or model trained on, the thinned graph
#   lookup_full, gat_*_full         the same read from, or trained on, the whole graph, and only ranked on the thinned one
set -euo pipefail

ROOT=${ROOT:-/home/bizon/cleangat/graph-surgery}
TEXT=${TEXT:-/home/bizon/cleangat/other-models/inputs}                        # ROBOKOP with its SapBERT text embeddings
RANDOM_VECTORS=${RANDOM_VECTORS:-/home/bizon/cleangat/other-graphs/inputs/robokop_random}  # the same graph with fixed random vectors
TABLE=${TABLE:-/home/bizon/cleangat/other-graphs/inputs/robokop}             # the same edges with the node table the analysis reads
FULL_TEXT=${FULL_TEXT:-/home/bizon/cleangat/other-models/runs/residual_layernorm/checkpoint_epoch_0012.pt}
FULL_RANDOM=${FULL_RANDOM:-/home/bizon/cleangat/other-graphs/runs/robokop_random_text/checkpoint_epoch_0002.pt}
NAME=$1
MODE=$2
HERE=$(cd "$(dirname "$0")" && pwd)
SHARDS=64
EXCLUDED=$ROOT/excluded/$NAME.npy
RANKS=$ROOT/ranks/robokop_$NAME
mkdir -p "$ROOT"/{runs,ranks,results,logs}
[[ $MODE == lookup || $MODE == train ]] || { echo "MODE must be lookup or train" >&2; exit 1; }

# submit NAME AFTER CPUS MEM MODULE ARGS...: prints the job id. AFTER is "-" or job ids joined by ":".
submit() {
  local name=$1 after=$2 cpus=$3 mem=$4
  shift 4
  local dependency=()
  [[ $after != - ]] && dependency=(--dependency="afterok:$after")
  sbatch --parsable --job-name="gs-$name" --output="$ROOT/logs/%x-%j.out" --cpus-per-task="$cpus" --mem="$mem" ${dependency[@]+"${dependency[@]}"} "$HERE/run.sbatch" "$@"
}

waits=""
for graph in thinned full; do
  option=--exclude-nodes
  [[ $graph == full ]] && option=--candidates-exclude-nodes
  shards=""
  for shard in $(seq 0 $((SHARDS - 1))); do
    shards="$shards:$(submit "lookup-$NAME-$graph-$shard" - 1 32G cleangat.similarity run --inputs-dir "$TEXT" --shards-dir "${RANKS}_lookup_$graph-shards" \
                      --split valid --num-shards $SHARDS --shard "$shard" $option "$EXCLUDED")"
  done
  waits="$waits:$(submit "merge-$NAME-$graph" "${shards#:}" 1 32G cleangat.similarity merge --inputs-dir "$TEXT" --shards-dir "${RANKS}_lookup_$graph-shards" \
                  --split valid --num-shards $SHARDS --output "${RANKS}_lookup_$graph.npz" --summary "${RANKS}_lookup_$graph.json" $option "$EXCLUDED")"
done

gats=("gat_text_full=${RANKS}_gat_text_full.npz" "gat_text_thinned=${RANKS}_gat_text_thinned.npz")
if [[ $MODE == train ]]; then
  gats+=("gat_random_full=${RANKS}_gat_random_full.npz" "gat_random_thinned=${RANKS}_gat_random_thinned.npz")
  for features in text random; do
    inputs=$TEXT; full=$FULL_TEXT; epochs=20
    # without text the whole-graph model was at its best after 2 epochs, so the thinned one is given fewer
    [[ $features == random ]] && { inputs=$RANDOM_VECTORS; full=$FULL_RANDOM; epochs=12; }
    run=$ROOT/runs/robokop_${NAME}_$features
    trained=$(submit "train-$NAME-$features" - 48 120G cleangat.train --inputs-dir="$inputs" --output-dir="$run" --epochs=$epochs --device=cpu --exclude-nodes="$EXCLUDED")
    waits="$waits:$(submit "rank-$NAME-$features-thinned" "$trained" 16 64G cleangat.evaluate --inputs-dir="$inputs" --best-of="$run" --split=valid --device=cpu \
                    --output="${RANKS}_gat_${features}_thinned.json" --ranks-output="${RANKS}_gat_${features}_thinned.npz")"
    waits="$waits:$(submit "rank-$NAME-$features-full" - 16 64G cleangat.evaluate --inputs-dir="$inputs" --checkpoint="$full" --split=valid --device=cpu \
                    --candidates-exclude-nodes="$EXCLUDED" --output="${RANKS}_gat_${features}_full.json" --ranks-output="${RANKS}_gat_${features}_full.npz")"
    echo "$NAME, $features: training job $trained"
  done
fi
submit "look-$NAME" "${waits#:}" 2 64G cleangat.graph_lookalikes --inputs-dir "$TABLE" --skip-nodes --exclude-nodes "$EXCLUDED" --ranks "${gats[@]}" \
       --similarity "lookup_full=${RANKS}_lookup_full.npz" "lookup_thinned=${RANKS}_lookup_thinned.npz" --output "$ROOT/results/robokop_$NAME.json"
