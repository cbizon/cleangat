#!/bin/bash
# Train and rank RotatE and DistMult on the altered copies of ogbl-biokg, and rank copying on the side-effect ones.
#
#   slurm/hatteras/biokg-variants.sh                      # everything
#   slurm/hatteras/biokg-variants.sh 'functions.*'        # the trainings whose <variant>-<model>-<seed> matches the regular expression
#
# Run on the login node from a checkout with `uv sync --python 3.12` done, after
#   python -m cleangat.biokg_variants --inputs-dir <ogbl_biokg inputs> --output-dir $ROOT/variants
# Settings are those of the full graph's best models (learning rate 0.001, 80 epochs). The merged graphs have a ninth of the
# edges and so get 400 epochs. Each epoch is validated on 3,000 edges, which only chooses the epoch kept; all hidden edges are ranked at the end. The three function graphs are trained from two seeds. Everything is written under $ROOT/variant-runs.
set -euo pipefail
ROOT=${ROOT:-/home/bizon/cleangat/biokg}
ONLY=${1:-.*}
PY=".venv/bin/python -u -m"
job() {  # job NAME CPUS MEM COMMAND
  sbatch --parsable --job-name="$1" --partition=batch --cpus-per-task="$2" --mem="$3" --time=12:00:00 --output="$ROOT/logs/%x-%j.out" --wrap="set -euo pipefail; export OMP_NUM_THREADS=$2 MKL_NUM_THREADS=$2; $4"
}
train() {  # train VARIANT MODEL SEED EPOCHS [rank]
  local inputs=$ROOT/variants/$1 out=$ROOT/variant-runs/$1/$2-seed$3
  local command="$PY cleangat.kge --inputs-dir=$inputs --output-dir=$out --model=$2 --seed=$3 --epochs=$4 --learning-rate=0.001 --device=cpu --negative-filter=train --eval-triples=3000"
  command+="; $PY cleangat.evaluate --inputs-dir=$inputs --best-of=$out --split=valid --device=cpu --output=$out/valid_ranks.json --ranks-output=$out/valid_ranks.npz"
  [[ "$1-$2-$3" =~ ^$ONLY$ ]] || return 0
  job "bv-$1-$2-$3" 16 24G "$command"
}
for variant in drugs drugs_by_edge drugs_shuffled drugs_merged drugs_merged_shuffled; do
  epochs=80; [[ $variant == drugs_merged* ]] && epochs=400
  for model in rotate distmult; do train $variant $model 0 $epochs; done
  [[ "$variant-copying" =~ ^$ONLY$ ]] || continue
  out=$ROOT/variant-runs/$variant/copying
  common="--inputs-dir=$ROOT/variants/$variant --shards-dir=$out/shards --num-shards=1"
  job "bv-$variant-copying" 1 24G "$PY cleangat.similarity run $common --shard=0; $PY cleangat.similarity merge $common --output=$out/ranks.npz --summary=$out/summary.json"
done
for variant in functions functions_paths_cut functions_others_cut; do
  for seed in 0 1; do train $variant rotate $seed 80; done
done
