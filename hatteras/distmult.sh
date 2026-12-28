#!/usr/bin/env bash
# Submit the CPU runs behind docs/pilot/distmult.md to Slurm on Hatteras. Run on the login node; it only submits jobs.
#
# Layout, all under /home/bizon/cleangat/distmult:
#   repo.git    a bare repository this branch is pushed to over SSH
#   checkout/   a worktree of it, with its .venv (uv sync --frozen --python 3.12, on the login node)
#   runs/       one directory per run: runs/<graph>/<run>; logs/ holds each job's output
# Inputs are read where earlier sessions left them and are not written to.
#
#   cd ~/cleangat/distmult/checkout && hatteras/distmult.sh            # everything
#   cd ~/cleangat/distmult/checkout && hatteras/distmult.sh fb15k237   # the jobs whose name matches the regular expression "fb15k237"
#
# Each `job` line is: a name, the jobs it waits for (comma-separated, or -), cores, memory, then the module and its arguments.
# tests/test_distmult_jobs.py checks every line against the command line it calls.
set -euo pipefail

ROOT=${ROOT:-/home/bizon/cleangat/distmult}
ROBOKOP=${ROBOKOP:-/home/bizon/cleangat/other-models/inputs}
OTHER=${OTHER:-/home/bizon/cleangat/other-graphs/inputs}
RUNS=$ROOT/runs
ONLY=${1:-}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$RUNS/logs"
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
  id=$(sbatch --parsable --job-name="dm-$name" --cpus-per-task="$cpus" --mem="$mem" --time=4-00:00:00 --output="$RUNS/logs/%x-%j.out" \
       ${wait_for:+--dependency="afterok$wait_for"} "$HERE/../slurm/hatteras/run.sbatch" "$@")
  SUBMITTED="$SUBMITTED $name=$id"
  echo "$name: job $id"
}

# Train, then rank the best epoch on every validation edge with the seed and candidates every other rank file used.
trained() {
  local graph=$1 run=$2 inputs=$3 cpus=$4 mem=$5 module=$6
  shift 6
  job "$graph-$run" - "$cpus" "$mem" "$module" --inputs-dir="$inputs" --output-dir="$RUNS/$graph/$run" --device=cpu "$@"
  job "$graph-$run-valid" "$graph-$run" 16 48G cleangat.evaluate --inputs-dir="$inputs" --best-of="$RUNS/$graph/$run" --split=valid --device=cpu \
      --output="$RUNS/$graph/$run/valid_ranks_best.json" --ranks-output="$RUNS/$graph/$run/valid_ranks_best.npz"
}

# 1. Capacity: DistMult at other sizes. 256 is the run every page reports (other-models/runs/distmult_lr0.001 and node-vectors/runs/kge).
for dim in 16 32 64 128 512; do
  trained robokop distmult_dim$dim "$ROBOKOP" 16 24G cleangat.kge --model=distmult --dim=$dim --learning-rate=0.001 --epochs=50
  trained fb15k237 distmult_dim$dim "$OTHER/fb15k237" 8 16G cleangat.kge --model=distmult --dim=$dim --learning-rate=0.001 --epochs=600
done

# 2. Where the vector comes from, and how it is scored, on the two small graphs. The same trainer (cleangat.train) for every cell:
#    input = the graph's fixed random vector and type flags ("features") or a free vector per node ("vectors");
#    layers = how many rounds of message passing; scorer = the GAT's MLP or DistMult's product.
#    features/L3/mlp is the GAT already reported (other-graphs/runs/<graph>/residual_layernorm).
for scorer in mlp distmult; do
  trained fb15k237 vectors_L0_$scorer "$OTHER/fb15k237" 16 16G cleangat.train --node-vectors --no-features --layers=0 --fanouts --scorer=$scorer --epochs=600 --eval-every=5 --checkpoint-every=5
  trained fb15k237 vectors_L1_$scorer "$OTHER/fb15k237" 32 24G cleangat.train --node-vectors --no-features --layers=1 --fanouts 15 --scorer=$scorer --epochs=300 --eval-every=5 --checkpoint-every=5
  trained fb15k237 vectors_L3_$scorer "$OTHER/fb15k237" 32 24G cleangat.train --node-vectors --no-features --scorer=$scorer --epochs=300 --eval-every=5 --checkpoint-every=5
  trained hetionet vectors_L3_$scorer "$OTHER/hetionet" 32 48G cleangat.train --node-vectors --no-features --scorer=$scorer --epochs=30
done
trained fb15k237 features_L3_distmult "$OTHER/fb15k237" 32 24G cleangat.train --scorer=distmult --epochs=300 --eval-every=5 --checkpoint-every=5
trained hetionet features_L3_distmult "$OTHER/hetionet" 32 48G cleangat.train --scorer=distmult --epochs=30
# Free vectors under the MLP scorer with the embedding trainer, which is how ROBOKOP's 0.483 was made.
for rate in 0.001 0.01; do
  trained fb15k237 mlp_lr$rate "$OTHER/fb15k237" 8 16G cleangat.kge --model=mlp --learning-rate=$rate --epochs=600
  trained hetionet mlp_lr$rate "$OTHER/hetionet" 16 24G cleangat.kge --model=mlp --learning-rate=$rate --epochs=165
done

# 3. The same question on ROBOKOP, where a GAT epoch is about 96 minutes on 48 cores: these are collected at whatever epoch they have reached.
trained robokop gat_distmult "$ROBOKOP" 48 64G cleangat.train --scorer=distmult --epochs=20
trained robokop gat_vectors_text_distmult "$ROBOKOP" 48 64G cleangat.train --node-vectors --scorer=distmult --epochs=20
trained robokop vectors_text_L0_distmult "$ROBOKOP" 32 64G cleangat.train --node-vectors --layers=0 --fanouts --scorer=distmult --epochs=50

# 4. Fit against generalisation: how each model ranks a sample of the edges it was trained on.
job robokop-distmult-train - 16 48G cleangat.evaluate --inputs-dir="$ROBOKOP" --best-of=/home/bizon/cleangat/other-models/runs/distmult_lr0.001 --split=train --limit=100000 --device=cpu \
    --output="$RUNS/robokop/train_ranks_distmult.json" --ranks-output="$RUNS/robokop/train_ranks_distmult.npz"
job robokop-gat-train - 16 48G cleangat.evaluate --inputs-dir="$ROBOKOP" --checkpoint=/home/bizon/cleangat/other-models/runs/residual_layernorm/checkpoint_epoch_0012.pt --split=train --limit=100000 --device=cpu \
    --output="$RUNS/robokop/train_ranks_gat.json" --ranks-output="$RUNS/robokop/train_ranks_gat.npz"

# 5. What the vectors are, on ROBOKOP. The checkpoints are the best epochs of the runs behind docs/pilot/other-models.md.
MODELS=/home/bizon/cleangat/other-models/runs
PROBE=$ROOT/probe
mkdir -p "$PROBE/reversed"  # cleangat.evaluate writes into a directory that exists
CHECKPOINTS="distmult=$MODELS/distmult_lr0.001/checkpoint_epoch_0048.pt gat=$MODELS/residual_layernorm/checkpoint_epoch_0012.pt mlp=$MODELS/mlp_lr0.01/checkpoint_epoch_0050.pt rotate=$MODELS/rotate_lr0.01/checkpoint_epoch_0050.pt"
VECTORS="" MADE=""
for pair in $CHECKPOINTS; do
  name=${pair%%=*}
  job vectors-$name - 16 48G cleangat.distmult_probe vectors --inputs-dir="$ROBOKOP" --checkpoint="${pair#*=}" --output="$PROBE/vectors/$name.npy"
  # Each model's ranks again with the candidates removed whose edge the other way round was trained on: what a symmetric score costs.
  job reversed-$name - 16 48G cleangat.evaluate --inputs-dir="$ROBOKOP" --checkpoint="${pair#*=}" --split=valid --device=cpu --filter-reversed \
      --output="$PROBE/reversed/$name.json" --ranks-output="$PROBE/reversed/$name.npz"
  VECTORS="$VECTORS $name=$PROBE/vectors/$name.npy" MADE="$MADE,vectors-$name"
done
# Vectors with no training: a factorisation of the training neighbourhoods.
job vectors-svd - 16 64G cleangat.distmult_probe svd --inputs-dir="$ROBOKOP" --dim=256 --output="$PROBE/vectors/svd.npy"
for name in distmult gat mlp rotate svd; do
  job lookup-$name vectors-$name 16 96G cleangat.distmult_probe lookup --inputs-dir="$ROBOKOP" --vectors="$PROBE/vectors/$name.npy" --output-dir="$PROBE/lookup/$name"
done
job likeness "${MADE#,},vectors-svd" 16 64G cleangat.distmult_probe likeness --inputs-dir="$ROBOKOP" --vectors $VECTORS svd=$PROBE/vectors/svd.npy --output="$PROBE/likeness.json"
job relations - 8 64G cleangat.distmult_probe relations --inputs-dir="$ROBOKOP" --output="$PROBE/relations.json" --ranks distmult=$MODELS/distmult_lr0.001/valid_ranks_best.npz \
    rotate=$MODELS/rotate_lr0.01/valid_ranks_best.npz mlp=$MODELS/mlp_lr0.01/valid_ranks_best.npz gat=$MODELS/residual_layernorm/valid_ranks_epoch_0012.npz \
    rgcn=$MODELS/rgcn_residual_layernorm/valid_ranks_best.npz
job direction - 16 48G cleangat.distmult_probe direction --inputs-dir="$ROBOKOP" --checkpoints $CHECKPOINTS --output="$PROBE/direction.json" --device=cpu

# 6. How the free vectors start. PyTorch Geometric starts DistMult's vectors about 100 times smaller than the standard normal
#    that the free vectors under the scorer and the GAT's node vectors start from. Each model with the other's start:
trained fb15k237 distmult_normal "$OTHER/fb15k237" 8 16G cleangat.kge --model=distmult --node-init=normal --learning-rate=0.001 --epochs=600
trained hetionet distmult_normal "$OTHER/hetionet" 16 24G cleangat.kge --model=distmult --node-init=normal --learning-rate=0.001 --epochs=165
trained robokop distmult_normal "$ROBOKOP" 16 24G cleangat.kge --model=distmult --node-init=normal --learning-rate=0.001 --epochs=50
for rate in 0.001 0.01; do
  trained fb15k237 mlp_xavier_lr$rate "$OTHER/fb15k237" 8 16G cleangat.kge --model=mlp --node-init=xavier --learning-rate=$rate --epochs=600
  trained robokop mlp_xavier_lr$rate "$ROBOKOP" 16 24G cleangat.kge --model=mlp --node-init=xavier --learning-rate=$rate --epochs=50
done
for scorer in mlp distmult; do
  trained fb15k237 vectors_xavier_L0_$scorer "$OTHER/fb15k237" 16 16G cleangat.train --node-vectors --node-vector-init=xavier --no-features --layers=0 --fanouts --scorer=$scorer --epochs=600 --eval-every=5 --checkpoint-every=5
  trained fb15k237 vectors_xavier_L1_$scorer "$OTHER/fb15k237" 32 24G cleangat.train --node-vectors --node-vector-init=xavier --no-features --layers=1 --fanouts 15 --scorer=$scorer --epochs=300 --eval-every=5 --checkpoint-every=5
  trained fb15k237 vectors_xavier_L3_$scorer "$OTHER/fb15k237" 32 24G cleangat.train --node-vectors --node-vector-init=xavier --no-features --scorer=$scorer --epochs=300 --eval-every=5 --checkpoint-every=5
  trained hetionet vectors_xavier_L3_$scorer "$OTHER/hetionet" 32 48G cleangat.train --node-vectors --node-vector-init=xavier --no-features --scorer=$scorer --epochs=30
done
trained robokop gat_vectors_xavier_text_distmult "$ROBOKOP" 48 64G cleangat.train --node-vectors --node-vector-init=xavier --scorer=distmult --epochs=20
trained robokop vectors_xavier_text_L0_distmult "$ROBOKOP" 32 64G cleangat.train --node-vectors --node-vector-init=xavier --layers=0 --fanouts --scorer=distmult --epochs=50
