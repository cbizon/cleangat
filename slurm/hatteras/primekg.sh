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
#   slurm/hatteras/primekg.sh reversed GRAPH...   # rank everything again without the candidates that pointing undirected edges leaves in,
#                                                 # for any of primekg, hetionet, ogbl_biokg, fb15k237 and robokop
#   slurm/hatteras/primekg.sh corrected GRAPH...  # once those are done: apply the change to the undirected relations only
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
reversed)
  # An undirected edge A-B kept only as "A r B" leaves A a candidate for "B r ?", although the two are linked in training. These ranks drop
  # such candidates. ROBOKOP's three models were ranked this way by hatteras/distmult.sh, so only its lookup is run here.
  OTHER=${OTHER:-/home/bizon/cleangat/other-graphs}
  KGE=${KGE:-/home/bizon/cleangat/node-vectors/runs/kge}
  PROBE=${PROBE:-/home/bizon/cleangat/distmult/probe/reversed}
  shift
  [[ $# -gt 0 ]] || { echo "usage: $0 reversed GRAPH..." >&2; exit 1; }
  for graph in "$@"; do
    models="gat distmult rotate" shard_count=$SHARDS
    case $graph in
    primekg) inputs=$INPUTS gat=$RUNS/residual_layernorm distmult=$RUNS/distmult_lr0.001 rotate=$RUNS/rotate_lr0.001 ;;
    hetionet | ogbl_biokg | fb15k237)
      inputs=$OTHER/inputs/$graph gat=$OTHER/runs/$graph/residual_layernorm distmult=$KGE/$graph/distmult_lr0.001 rotate=$KGE/$graph/rotate_lr0.001 ;;
    robokop) inputs=$OTHER/inputs/robokop models="" shard_count=64 ;;
    *) echo "unknown graph $graph" >&2; exit 1 ;;
    esac
    done_first=""
    for model in $models; do
      done_first="$done_first:$(submit "reversed-$graph-$model" - 16 48G cleangat.evaluate --inputs-dir="$inputs" --best-of="${!model}" --split=valid --device=cpu --filter-reversed \
                                --output="$RANKS/reversed_${graph}_$model.json" --ranks-output="$RANKS/reversed_${graph}_$model.npz")"
    done
    shards=""
    for shard in $(seq 0 $((shard_count - 1))); do
      shards="$shards:$(submit "reversed-$graph-lookup-$shard" - 1 64G cleangat.similarity run --inputs-dir "$inputs" --shards-dir "$RANKS/reversed-$graph-shards" \
                        --split valid --num-shards $shard_count --shard "$shard" --filter-reversed)"
    done
    merged=$(submit "reversed-$graph-merge" "${shards#:}" 1 64G cleangat.similarity merge --inputs-dir "$inputs" --shards-dir "$RANKS/reversed-$graph-shards" --split valid \
             --num-shards $shard_count --output "$RANKS/reversed_${graph}_lookup.npz" --summary "$RANKS/reversed_${graph}_lookup_summary.json")
    from=$RANKS/reversed_${graph}_
    [[ $graph == robokop ]] && from=$PROBE/
    done_first="$done_first:$merged"
    submit "reversed-$graph-look" "${done_first#:}" 4 64G cleangat.graph_lookalikes --inputs-dir "$inputs" --skip-nodes \
           --ranks "gat_residual=${from}gat.npz" "distmult=${from}distmult.npz" "rotate=${from}rotate.npz" \
           --similarity "similarity=$RANKS/reversed_${graph}_lookup.npz" --output "$RESULTS/reversed_$graph.json"
  done
  ;;
corrected)
  C=${C:-/home/bizon/cleangat}
  shift
  for graph in "$@"; do
    inputs=$C/other-graphs/inputs/$graph new=$RANKS/reversed_${graph}_
    gat=$C/other-graphs/ranks/${graph}_residual_layernorm_valid.npz lookup=$C/other-graphs/results/$graph/similarity/ranks.npz
    distmult=$C/node-vectors/runs/kge/$graph/distmult_lr0.001/valid_ranks_best.npz rotate=$C/node-vectors/runs/kge/$graph/rotate_lr0.001/valid_ranks_best.npz
    models=$new
    if [[ $graph == primekg ]]; then
      inputs=$INPUTS gat=$RANKS/residual_layernorm.npz lookup=$RANKS/lookup.npz distmult=$RANKS/distmult_lr0.001.npz rotate=$RANKS/rotate_lr0.001.npz
    elif [[ $graph == robokop ]]; then
      runs=$C/other-models/runs models=$C/distmult/probe/reversed/ lookup=$C/similarity/results/robokop-valid/ranks.npz
      gat=$runs/residual_layernorm/valid_ranks_epoch_0012.npz distmult=$runs/distmult_lr0.001/valid_ranks_best.npz rotate=$runs/rotate_lr0.01/valid_ranks_best.npz
    fi
    submit "corrected-$graph" - 1 48G cleangat.undirected --graph "$graph" --inputs-dir "$inputs" --output "$RESULTS/corrected_$graph.json" \
           --ranks "distmult=$distmult,${models}distmult.npz" "rotate=$rotate,${models}rotate.npz" "gat_residual=$gat,${models}gat.npz" "similarity=$lookup,${new}lookup.npz"
  done
  ;;
*)
  echo "usage: $0 start|finish|reversed GRAPH...|corrected GRAPH..." >&2
  exit 1
  ;;
esac
