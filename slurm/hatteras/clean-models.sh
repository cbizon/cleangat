#!/usr/bin/env bash
# The main models on all five graphs, trained without the negative-sampling leak (--negative-filter train), on Hatteras.
#
# Layout: /home/bizon/cleangat/clean-models holds a worktree (checkout/) with its .venv and runs/<graph>/<model>/. Each run
# keeps its best epoch by validation MRR, ranked on every validation and test edge: <split>_ranks_best.{json,npz}.
# Inputs are read where earlier sessions left them.
#
#   slurm/hatteras/clean-models.sh                        # everything
#   slurm/hatteras/clean-models.sh 'robokop-distmult.*'   # the runs whose <graph>-<model> matches the regular expression
#
# Models (settings are those of the leaky runs they replace, apart from the filter):
#   distmult_lr*, rotate_lr*   cleangat.kge, 256 numbers a node, two learning rates
#   gat                        the residual + LayerNorm GAT over fixed features: text on ROBOKOP, random vectors elsewhere
#   free_L3, free_L0           a free vector per node (small start) under the product score, through three GAT layers and through none
#   text_free_L3, text_free_L0 the same added to the node's text (ROBOKOP only)
set -euo pipefail

ROOT=${ROOT:-/home/bizon/cleangat/clean-models}
OTHER=${OTHER:-/home/bizon/cleangat/other-graphs/inputs}
BIOKG=${BIOKG:-/home/bizon/cleangat/biokg/inputs}  # the whole graph; the copy in $OTHER lacks the benchmark's hidden edges
ONLY=${1:-.*}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$ROOT/logs"

# submit NAME AFTER CPUS MEM MODULE ARGS...: prints the job id. AFTER is "-" or a job id.
submit() {
  local name=$1 after=$2 cpus=$3 mem=$4
  shift 4
  local dependency=()
  [[ $after != - ]] && dependency=(--dependency="afterok:$after")
  sbatch --parsable --job-name="gs-cm-$name" --time=3-00:00:00 --output="$ROOT/logs/%x-%j.out" --cpus-per-task="$cpus" --mem="$mem" ${dependency[@]+"${dependency[@]}"} "$HERE/run.sbatch" "$@"
}

# run GRAPH MODEL CPUS MEM MODULE ARGS...: train, then rank the best epoch on validation and test.
run() {
  local graph=$1 model=$2 cpus=$3 mem=$4 module=$5
  shift 5
  [[ $graph-$model =~ ^$ONLY$ ]] || return 0
  local out=$ROOT/runs/$graph/$model trained split
  trained=$(submit "$graph-$model" - "$cpus" "$mem" "$module" --inputs-dir="$inputs" --output-dir="$out" --device=cpu --negative-filter=train "$@")
  for split in valid test; do
    submit "$graph-$model-$split" "$trained" 16 64G cleangat.evaluate --inputs-dir="$inputs" --best-of="$out" --split=$split --device=cpu \
           --output="$out/${split}_ranks_best.json" --ranks-output="$out/${split}_ranks_best.npz" > /dev/null
  done
  echo "$graph $model: training job $trained"
}

free=(--node-vectors --node-vector-init=xavier --scorer=distmult)
for graph in robokop hetionet ogbl_biokg primekg fb15k237; do
  every=() inputs=$OTHER/$graph gat_cpus=48
  case $graph in
    robokop) inputs=/home/bizon/cleangat/other-models/inputs; kge_epochs=50; gat_epochs=20; free_epochs=50 ;;
    hetionet) kge_epochs=165; gat_epochs=30; free_epochs=100; gat_cpus=32 ;;
    ogbl_biokg) inputs=$BIOKG/ogbl_biokg; kge_epochs=80; gat_epochs=20; free_epochs=60 ;;
    primekg) inputs=/home/bizon/cleangat/primekg/inputs/primekg; kge_epochs=91; gat_epochs=20; free_epochs=60 ;;
    fb15k237) kge_epochs=600; gat_epochs=200; free_epochs=600; gat_cpus=32; every=(--eval-every=5 --checkpoint-every=5) ;;
  esac
  for model in distmult rotate; do
    for rate in 0.001 0.01; do
      run $graph ${model}_lr$rate 16 24G cleangat.kge --model=$model --learning-rate=$rate --epochs=$kge_epochs
    done
  done
  run $graph gat $gat_cpus 96G cleangat.train --epochs=$gat_epochs ${every[@]+"${every[@]}"}
  run $graph free_L3 $gat_cpus 96G cleangat.train "${free[@]}" --no-features --epochs=$gat_epochs ${every[@]+"${every[@]}"}
  run $graph free_L0 16 48G cleangat.train "${free[@]}" --no-features --layers=0 --fanouts --epochs=$free_epochs ${every[@]+"${every[@]}"}
  if [[ $graph == robokop ]]; then
    run $graph text_free_L3 $gat_cpus 96G cleangat.train "${free[@]}" --epochs=$gat_epochs
    run $graph text_free_L0 32 64G cleangat.train "${free[@]}" --layers=0 --fanouts --epochs=$free_epochs
  fi
done
