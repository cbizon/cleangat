#!/usr/bin/env bash
# Submit the CPU runs behind docs/pilot/distmult-vectors.md to Slurm on Hatteras. Run on the login node; it only submits jobs.
#
# Layout, all under /home/bizon/cleangat/distmult-vectors:
#   checkout/   a clone at the commit being run, with its .venv (uv sync --frozen --python 3.12, on the login node)
#   runs/$SET/  seed1/ and seed2/, DistMult retrained from other seeds; runs/logs/ holds each job's output
#   inputs/     links to other-models/inputs, with nodes.tsv and categories.json copied from the laptop
#   gat-clean/  the layers of the two GATs of clean-models, trained and untrained
#   families/ sae/$SET/ results/$SET/   what the jobs below write
# SET is which training the vectors come from. "clean" (the default) is trained with false edges checked against training edges
# only. "leaky" is how every run before 31 December 2026 was trained: false edges were checked against the held-out edges too,
# so a held-out edge was the one kind of missing edge that training never called false. It is kept only to show what the leak did.
# "leaky_short" is trained that way too but for 6 epochs, the clean model's best epoch: the leaky model's was its 48th, so
# comparing those two alone would mix up the leak with the length of training.
# The first seed's checkpoint is read where an earlier session left it and is not written to.
#
#   cd ~/cleangat/distmult-vectors/checkout && slurm/hatteras/distmult-vectors.sh          # everything
#   cd ~/cleangat/distmult-vectors/checkout && slurm/hatteras/distmult-vectors.sh '^seed'  # the jobs whose name matches the regular expression
#
# Each `job` line is: a name, the jobs it waits for (comma-separated, or -), cores, memory, then the module and its arguments.
# tests/test_slurm_distmult_vectors.py checks every line against the command line it calls.
set -euo pipefail

ROOT=${ROOT:-/home/bizon/cleangat/distmult-vectors}
INPUTS=${INPUTS:-$ROOT/inputs}
SET=${SET:-clean} EPOCHS=50 SEEDS="1 2"
case $SET in
  clean) TRAINED=/home/bizon/cleangat/clean-models/runs/robokop/distmult_lr0.001 FILTER=train ;;
  leaky) TRAINED=/home/bizon/cleangat/other-models/runs/distmult_lr0.001 FILTER=all ;;
  leaky_short) TRAINED=$ROOT/runs/leaky_short/seed0 FILTER=all EPOCHS=6 SEEDS="0" ;;
  *) echo "unknown SET $SET" >&2; exit 1 ;;
esac
FIRST=${FIRST:-$TRAINED}
RUNS=$ROOT/runs/$SET
LOGS=$ROOT/runs/logs
GATS=${GATS:-/home/bizon/cleangat/clean-models/runs/robokop}
ONLY=${1:-}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$RUNS" "$LOGS"
SUBMITTED=""

job() {
  local name=$1 after=$2 cpus=$3 mem=$4 wait_for="" other id
  shift 4
  if [[ -n $ONLY && ! $name =~ $ONLY ]]; then
    return
  fi
  if [[ $after != - ]]; then
    for other in ${after//,/ }; do
      for id in $SUBMITTED; do
        # a job left out by the name filter is taken to have finished already
        [[ $id == "$other="* ]] && wait_for="$wait_for:${id#*=}"
      done
    done
  fi
  id=$(sbatch --parsable --job-name="dv-$SET-$name" --cpus-per-task="$cpus" --mem="$mem" --output="$LOGS/%x-%j.out" \
       ${wait_for:+--dependency="afterok$wait_for"} "$HERE/run.sbatch" "$@")
  SUBMITTED="$SUBMITTED $name=$id"
  echo "$name: job $id"
}

# DistMult again from two other seeds: everything else is the run every page reports (seed 0, other-models/runs/distmult_lr0.001).
for seed in $SEEDS; do
  job seed$seed - 16 24G cleangat.kge --inputs-dir="$INPUTS" --output-dir="$RUNS/seed$seed" --model=distmult --dim=256 --learning-rate=0.001 --epochs=$EPOCHS --seed=$seed --negative-filter=$FILTER --device=cpu
done

if [[ $SET == leaky_short ]]; then
  # Only what the comparison of trainings needs.
  MEASURE=cleangat.distmult_vectors_run FAMILIES=$ROOT/families RESULTS=$ROOT/results/$SET SAES=$ROOT/sae/$SET
  job scores-seed0 seed0 16 48G $MEASURE scores --inputs-dir="$INPUTS" --checkpoint="$FIRST" --output="$RESULTS/scores_seed0.json"
  job concepts-distmult seed0 8 64G $MEASURE concepts --inputs-dir="$INPUTS" --families-dir="$FAMILIES" --checkpoint="$FIRST" --output="$RESULTS/concepts_distmult.json"
  job sae-seed0-all-1024-32 seed0 16 32G cleangat.sae --checkpoint="$FIRST" --output="$SAES/seed0-all-1024-32.pt" --features=1024 --k=32
  job measure-seed0-all-1024-32 sae-seed0-all-1024-32 16 64G $MEASURE sae --inputs-dir="$INPUTS" --families-dir="$FAMILIES" --sae="$SAES/seed0-all-1024-32.pt" --output="$RESULTS/sae_seed0-all-1024-32.json"
  exit
fi

MEASURE="cleangat.distmult_vectors_run"
FAMILIES=$ROOT/families SAES=$ROOT/sae/$SET RESULTS=$ROOT/results/$SET
# Near-duplicate families come from the graph alone, so both sets share them.
job families - 4 24G $MEASURE families --inputs-dir="$INPUTS" --output-dir="$FAMILIES"

# The score taken apart, for every seed, and the seeds paired up.
job scores-seed0 - 16 48G $MEASURE scores --inputs-dir="$INPUTS" --checkpoint="$FIRST" --output="$RESULTS/scores_seed0.json"
for seed in 1 2; do
  job scores-seed$seed seed$seed 16 48G $MEASURE scores --inputs-dir="$INPUTS" --checkpoint="$RUNS/seed$seed" --output="$RESULTS/scores_seed$seed.json"
done
job agreement families,seed1,seed2 8 48G $MEASURE agreement --inputs-dir="$INPUTS" --families-dir="$FAMILIES" --checkpoints "$FIRST" "$RUNS/seed1" "$RUNS/seed2" --output="$RESULTS/agreement.json"

# What the units line up with: DistMult's positions, where they started, and the last layer of each GAT on the same footing.
job concepts-distmult families 8 64G $MEASURE concepts --inputs-dir="$INPUTS" --families-dir="$FAMILIES" --checkpoint="$FIRST" --output="$RESULTS/concepts_distmult.json"
job concepts-distmult-untrained families 8 64G $MEASURE concepts --inputs-dir="$INPUTS" --families-dir="$FAMILIES" --checkpoint="$FIRST" --untrained --output="$RESULTS/concepts_distmult_untrained.json"
# gat reads each node's text; text_free_L3 reads the text and a free vector per node. Best epoch by validation: 6 for both.
for gat in gat text_free_L3; do
  for start in trained untrained; do
    checkpoint=$GATS/$gat/checkpoint_epoch_0006.pt layers=$ROOT/gat-clean/$gat-$start from=() made=checkpoint_epoch_0006
    [[ $start == untrained ]] && from=(--random-init-seed=0) made=random_init_seed_0
    job extract-$gat-$start - 16 64G cleangat.extract --inputs-dir="$INPUTS" --checkpoint="$checkpoint" --output-dir="$layers" --device=cpu ${from[@]+"${from[@]}"}
    job concepts-$gat-$start families,extract-$gat-$start 8 64G $MEASURE concepts --inputs-dir="$INPUTS" --families-dir="$FAMILIES" --gat="$layers/$made/layer_3.npy" --output="$RESULTS/concepts_$gat-$start.json"
  done
done

# Sparse autoencoders. sae NAME CHECKPOINT AFTER NODES FEATURES K [more]: NODES is all, or one (one node per near-duplicate family).
sae() {
  local name=$1 checkpoint=$2 after=$3 nodes=$4 features=$5 k=$6
  shift 6
  local rows=()
  [[ $nodes == one ]] && rows=(--train-nodes="$FAMILIES/representatives.npy")
  job sae-$name "$after" 16 32G cleangat.sae --checkpoint="$checkpoint" --output="$SAES/$name.pt" --features="$features" --k="$k" ${rows[@]+"${rows[@]}"} "$@"
  job measure-$name sae-$name,families 16 64G $MEASURE sae --inputs-dir="$INPUTS" --families-dir="$FAMILIES" --sae="$SAES/$name.pt" --output="$RESULTS/sae_$name.json"
}
# The control: directions left at their random start.
for features in 1024 4096; do
  for k in 8 16 32 64; do
    sae random-$features-$k "$FIRST" families all $features $k --steps=0
  done
done
for nodes in all one; do
  for features in 1024 4096; do
    for k in 8 16 32 64; do
      sae seed0-$nodes-$features-$k "$FIRST" families $nodes $features $k
    done
    # The same autoencoder from another start, and on the other seeds' vectors.
    sae seed0-$nodes-$features-32-again "$FIRST" families $nodes $features 32 --seed=1
    for seed in 1 2; do
      sae seed$seed-$nodes-$features-32 "$RUNS/seed$seed" families,seed$seed $nodes $features 32
    done
    job agree-$nodes-$features families,sae-seed0-$nodes-$features-32,sae-seed0-$nodes-$features-32-again,sae-seed1-$nodes-$features-32,sae-seed2-$nodes-$features-32,sae-random-$features-32 8 48G \
        $MEASURE sae-agreement --inputs-dir="$INPUTS" --families-dir="$FAMILIES" --output="$RESULTS/sae_agreement-$nodes-$features.json" \
        --saes "$SAES/seed0-$nodes-$features-32.pt" "$SAES/seed0-$nodes-$features-32-again.pt" "$SAES/seed1-$nodes-$features-32.pt" "$SAES/seed2-$nodes-$features-32.pt" "$SAES/random-$features-32.pt"
  done
done
