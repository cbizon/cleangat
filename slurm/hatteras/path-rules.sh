#!/usr/bin/env bash
# The runs behind docs/pilot/distmult-rules.md: count every two-step rule, then rank the held-out edges with the best ones.
#
# Layout, all under /home/bizon/cleangat/distmult-rules:
#   checkout/   this branch with its .venv (uv sync --frozen --python 3.12, on the login node)
#   excluded/   <graph>.npy: all but one node of each near-duplicate family (cleangat.twins), only for the collapsed counts
#   <graph>/    counts.npz, counts_collapsed.npz, ranks_valid.npz, ranks_test.npz, and the shards they were merged from
#
# From the checkout on the login node:
#   slurm/hatteras/path-rules.sh count GRAPH INPUTS SHARDS            # counts, and collapsed counts where excluded/<graph>.npy exists
#   slurm/hatteras/path-rules.sh predict GRAPH INPUTS SHARDS RUN [SETS]   # needs counts.npz; RUN is a DistMult run directory, SETS main or controls
#   slurm/hatteras/path-rules.sh overlap GRAPH INPUTS SHARDS          # best stand-in overlap of 30,000 edges of each split
set -euo pipefail

ROOT=${ROOT:-/home/bizon/cleangat/distmult-rules}
STAGE=${1:-} GRAPH=${2:-} INPUTS=${3:-} SHARDS=${4:-} RUN=${5:-} SETS=${6:-main}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$ROOT/$GRAPH
[[ -n $SHARDS ]] || { echo "usage: $0 count|predict|overlap GRAPH INPUTS SHARDS [RUN]" >&2; exit 2; }
mkdir -p "$OUT" "$ROOT/logs"

# sharded NAME SHARDS_DIR MERGE_COMMAND OUTPUT COMMAND ARGS...: one single-core task per shard, then the merge.
sharded() {
  local name=$1 shards_dir=$2 merge=$3 output=$4 command=$5 array
  shift 5
  array=$(sbatch --parsable --job-name="pr-$GRAPH-$name" --output="$ROOT/logs/%x-%A_%a.out" --array="0-$((SHARDS - 1))" --cpus-per-task=1 --mem=24G ${AFTER[@]+"${AFTER[@]}"} \
    "$HERE/path-rules.sbatch" "$command" --inputs-dir="$INPUTS" --shards-dir="$shards_dir" --num-shards="$SHARDS" "$@")
  sbatch --parsable --job-name="pr-$GRAPH-$name-merge" --output="$ROOT/logs/%x-%j.out" --dependency="afterok:$array" --cpus-per-task=1 --mem=48G \
    "$HERE/path-rules.sbatch" "$merge" --inputs-dir="$INPUTS" --shards-dir="$shards_dir" --num-shards="$SHARDS" --output="$output" ${MERGE_ARGS[@]+"${MERGE_ARGS[@]}"}
}

case $STAGE in
count)
  MERGE_ARGS=()
  sharded count "$OUT/count" merge "$OUT/counts.npz" count
  if [[ -e $ROOT/excluded/$GRAPH.npy ]]; then
    MERGE_ARGS=(--exclude-nodes="$ROOT/excluded/$GRAPH.npy")
    sharded collapsed "$OUT/count_collapsed" merge "$OUT/counts_collapsed.npz" count --exclude-nodes="$ROOT/excluded/$GRAPH.npy"
  fi
  ;;
predict)
  [[ -n $RUN ]] || { echo "predict needs a DistMult run directory" >&2; exit 2; }
  FIT_SHARDS=8 SUFFIX=
  [[ $SETS == main ]] || SUFFIX=_$SETS
  fitted=$(sbatch --parsable --job-name="pr-$GRAPH-fit" --output="$ROOT/logs/%x-%A_%a.out" --array="0-$((FIT_SHARDS - 1))" --cpus-per-task=1 --mem=24G \
    "$HERE/path-rules.sbatch" fit --inputs-dir="$INPUTS" --sets="$SETS" --shards-dir="$OUT/fit$SUFFIX" --num-shards=$FIT_SHARDS --counts="$OUT/counts.npz" --checkpoint-of="$RUN")
  AFTER=(--dependency="afterok:$fitted")
  for split in valid test; do
    MERGE_ARGS=(--split=$split)
    sharded "$split" "$OUT/predict_$split$SUFFIX" merge-ranks "$OUT/ranks_$split$SUFFIX.npz" predict --sets="$SETS" --split=$split --counts="$OUT/counts.npz" --checkpoint-of="$RUN" \
      --fitted-dir="$OUT/fit$SUFFIX" --fitted-shards=$FIT_SHARDS
  done
  ;;
overlap)
  for split in valid test; do
    sbatch --parsable --job-name="pr-$GRAPH-overlap-$split" --output="$ROOT/logs/%x-%A_%a.out" --array="0-$((SHARDS - 1))" --cpus-per-task=1 --mem=24G \
      --export=ALL,MODULE=cleangat.path_rules_page "$HERE/path-rules.sbatch" overlap --inputs-dir="$INPUTS" --shards-dir="$OUT/overlap_$split" --split=$split --num-shards="$SHARDS"
  done
  ;;
*)
  echo "unknown stage $STAGE" >&2
  exit 2
  ;;
esac
