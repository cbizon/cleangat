#!/usr/bin/env bash
# Read every rank file of the DistMult experiments against each graph's look-alike structure, and collect the runs.
# Run on the Hatteras login node once the runs of hatteras/distmult.sh have been ranked; it only submits jobs.
# Writes results/lookalikes_<graph>.json (MRR by best stand-in overlap and by degree, on the same sampled edges
# for every rank file) and results/runs.json (every run's settings, log and score), which are all that is copied back.
#
#   cd ~/cleangat/distmult/checkout && hatteras/distmult-lookalikes.sh
set -euo pipefail

ROOT=/home/bizon/cleangat/distmult
C=/home/bizon/cleangat
OUT=$ROOT/results
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT" "$ROOT/runs/logs"

submit() {
  local name=$1 cpus=$2 mem=$3
  shift 3
  sbatch --parsable --job-name="dm-$name" --cpus-per-task="$cpus" --mem="$mem" --time=6:00:00 --output="$ROOT/runs/logs/%x-%j.out" "$HERE/../slurm/hatteras/run.sbatch" "$@"
}

# Every run of this page that has been ranked on the whole validation split, named by its directory.
ranked() {
  local graph=$1 file
  for file in "$ROOT"/runs/"$graph"/*/valid_ranks_best.npz; do
    [[ -e $file ]] && echo "$(basename "$(dirname "$file")")=$file"
  done
}

# ROBOKOP: the models of docs/pilot/other-models.md, the node-vector GATs, this page's runs and the vector lookups at their best setting.
robokop=(distmult=$C/other-models/runs/distmult_lr0.001/valid_ranks_best.npz gat=$C/other-models/runs/residual_layernorm/valid_ranks_epoch_0012.npz
         mlp=$C/other-models/runs/mlp_lr0.01/valid_ranks_best.npz rotate=$C/other-models/runs/rotate_lr0.01/valid_ranks_best.npz
         mlp_lr0.001=$C/other-models/runs/mlp_lr0.001/valid_ranks_best.npz distmult_lr0.01=$C/other-models/runs/distmult_lr0.01/valid_ranks_best.npz
         features_mlp=$C/other-models/runs/features_mlp/valid_ranks_best.npz)
for summary in "$ROOT"/probe/lookup/*/summary.json; do
  [[ -e $summary ]] || continue
  vectors=$(basename "$(dirname "$summary")")
  best=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["best"])' "$summary")
  robokop+=("lookup_$vectors=$(dirname "$summary")/$best.npz")
done
for file in "$ROOT"/probe/reversed/*.npz; do
  [[ -e $file ]] && robokop+=("reversed_$(basename "$file" .npz)=$file")
done
mapfile -t more < <(ranked robokop)
# The two node-vector GATs of ~/cleangat/node-vectors are ranked into runs/robokop/final/<run>_valid.npz once they have finished.
for file in "$ROOT"/runs/robokop/final/*_valid.npz; do
  [[ -e $file ]] && more+=("$(basename "$file" _valid.npz)=$file")
done
# A run still training has no final ranks. Its best epoch so far, ranked by hand into runs/robokop/interim/<run>.npz, is used
# until it has; each such use is printed, and data/distmult/interim_epochs.json must then give the epoch that was ranked.
for file in "$ROOT"/runs/robokop/interim/*.npz; do
  [[ -e $file ]] || continue
  run=$(basename "$file" .npz)
  if [[ ! -e $ROOT/runs/robokop/$run/valid_ranks_best.npz && ! -e $ROOT/runs/robokop/final/${run}_valid.npz ]]; then
    more+=("$run=$file")
    echo "interim ranks for $run"
  fi
done
submit look-robokop 8 64G cleangat.graph_lookalikes --inputs-dir=$C/other-graphs/inputs/robokop --skip-nodes --output="$OUT/lookalikes_robokop.json" \
  --ranks "${robokop[@]}" "${more[@]}" --similarity similarity=$C/similarity/results/robokop-valid/ranks.npz

for graph in fb15k237 hetionet; do
  mapfile -t more < <(ranked $graph)
  submit look-$graph 8 32G cleangat.graph_lookalikes --inputs-dir=$C/other-graphs/inputs/$graph --skip-nodes --output="$OUT/lookalikes_$graph.json" \
    --ranks distmult=$C/node-vectors/runs/kge/$graph/distmult_lr0.001/valid_ranks_best.npz rotate=$C/node-vectors/runs/kge/$graph/rotate_lr0.001/valid_ranks_best.npz \
    gat=$C/other-graphs/ranks/${graph}_residual_layernorm_valid.npz "${more[@]}" --similarity similarity=$C/other-graphs/results/$graph/similarity/ranks.npz
done

submit collect 2 8G cleangat.distmult_page collect --output="$OUT/runs.json" --roots here=$ROOT/runs models=$C/other-models/runs vectors=$C/node-vectors/runs graphs=$C/other-graphs/runs
