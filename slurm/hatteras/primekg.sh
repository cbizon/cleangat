#!/usr/bin/env bash
# PrimeKG beside the other graphs of docs/pilot/other-graphs.md: every run behind its row, on Hatteras.
#
# Layout, all under /home/bizon/cleangat/primekg:
#   repo.git, checkout/   a bare repository this branch is pushed to, and a worktree of it with its .venv
#                         (uv sync --frozen --python 3.12, on the login node)
#   source/kg.csv         the file as published, copied from the laptop
#   inputs/primekg        made from it by `python -m cleangat.external_graphs primekg`
#   runs/, ranks/, logs/  training runs, per-edge validation ranks, job output
#   results/              the JSON files copied back
#
# Run on the login node from the checkout, one stage at a time:
#   slurm/hatteras/primekg.sh start     # train the GAT; train and rank RotatE and DistMult; run the similarity lookup
#   slurm/hatteras/primekg.sh finish    # once the GAT is done: rank its best epoch, then analyse every predictor
#
# The GAT is given more epochs than it needs and is cancelled by hand once its validation MRR has stopped rising,
# as for the other graphs, which is why ranking it is a stage of its own.
set -euo pipefail

ROOT=${ROOT:-/home/bizon/cleangat/primekg}
INPUTS=$ROOT/inputs/primekg
RUNS=$ROOT/runs
RANKS=$ROOT/ranks
RESULTS=$ROOT/results
STAGE=${1:-}
HERE=$(cd "$(dirname "$0")" && pwd)
SHARDS=16
# ROBOKOP's 50 epochs are 81,250 batches of 4,096. PrimeKG's 3,645,050 training edges are 890 batches an epoch.
KGE_EPOCHS=92
mkdir -p "$RUNS" "$RANKS" "$RESULTS" "$ROOT/logs"

# submit NAME AFTER CPUS MEM MODULE ARGS...: prints the job id. AFTER is "-" or job ids joined by ":".
submit() {
  local name=$1 after=$2 cpus=$3 mem=$4
  shift 4
  local dependency=()
  [[ $after != - ]] && dependency=(--dependency="afterok:$after")
  sbatch --parsable --job-name="pk-$name" --output="$ROOT/logs/%x-%j.out" --cpus-per-task="$cpus" --mem="$mem" ${dependency[@]+"${dependency[@]}"} "$HERE/run.sbatch" "$@"
}

case $STAGE in
start)
  submit train-gat - 48 96G cleangat.train --inputs-dir="$INPUTS" --output-dir="$RUNS/residual_layernorm" --epochs=40 --device=cpu
  for model in distmult rotate; do
    for rate in 0.001 0.01; do
      run=${model}_lr$rate
      trained=$(submit "$run" - 16 24G cleangat.kge --inputs-dir="$INPUTS" --output-dir="$RUNS/$run" --model=$model --learning-rate=$rate --epochs=$KGE_EPOCHS --device=cpu)
      submit "rank-$run" "$trained" 16 48G cleangat.evaluate --inputs-dir="$INPUTS" --best-of="$RUNS/$run" --split=valid --device=cpu \
             --output="$RANKS/$run.json" --ranks-output="$RANKS/$run.npz"
    done
  done
  shards=""
  for shard in $(seq 0 $((SHARDS - 1))); do
    shards="$shards:$(submit "lookup-$shard" - 1 64G cleangat.similarity run --inputs-dir "$INPUTS" --shards-dir "$RANKS/lookup-shards" --split valid --num-shards $SHARDS --shard "$shard")"
  done
  submit merge "${shards#:}" 1 64G cleangat.similarity merge --inputs-dir "$INPUTS" --shards-dir "$RANKS/lookup-shards" --split valid --num-shards $SHARDS \
         --output "$RANKS/lookup.npz" --summary "$RESULTS/similarity_summary.json"
  ;;
finish)
  # Of each embedding model's two learning rates, the one with the better MRR over every validation edge.
  better() {
    python3 -c 'import json, sys; print(max(sys.argv[1:], key=lambda path: json.load(open(path))["mrr"]).removesuffix(".json") + ".npz")' "$RANKS/$1_lr0.001.json" "$RANKS/$1_lr0.01.json"
  }
  distmult=$(better distmult)
  rotate=$(better rotate)
  echo "using $distmult and $rotate"
  ranked=$(submit rank-gat - 16 48G cleangat.evaluate --inputs-dir="$INPUTS" --best-of="$RUNS/residual_layernorm" --split=valid --device=cpu \
           --output="$RANKS/residual_layernorm.json" --ranks-output="$RANKS/residual_layernorm.npz")
  # The page of the GATs (with the node-level structure) and the comparison of the four predictors read separate files, as for every graph.
  submit look-nodes "$ranked" 4 96G cleangat.graph_lookalikes --inputs-dir "$INPUTS" --ranks "gat_residual=$RANKS/residual_layernorm.npz" \
         --similarity "similarity=$RANKS/lookup.npz" --output "$RESULTS/lookalikes.json"
  # PrimeKG's relations between two nodes of one type are undirected and had to be pointed some way; --undirected says what that costs.
  submit look-models "$ranked" 4 64G cleangat.graph_lookalikes --inputs-dir "$INPUTS" --skip-nodes \
         --undirected drug_drug protein_protein bioprocess_bioprocess disease_disease phenotype_phenotype anatomy_anatomy molfunc_molfunc \
         cellcomp_cellcomp pathway_pathway exposure_exposure \
         --ranks "gat_residual=$RANKS/residual_layernorm.npz" "distmult=$distmult" "rotate=$rotate" --similarity "similarity=$RANKS/lookup.npz" --output "$RESULTS/models.json"
  ;;
*)
  echo "usage: $0 start|finish" >&2
  exit 1
  ;;
esac
