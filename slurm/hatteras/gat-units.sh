#!/usr/bin/env bash
# Submit the CPU runs behind docs/pilot/gat-units.md to Slurm on Hatteras. Run on the login node; it only submits jobs.
#
# Layout, all under /home/bizon/cleangat/gat-labels:
#   checkout/   a clone at the commit being run, with its .venv (uv sync --frozen --python 3.12, on the login node)
#   layers/     the GAT's layers at its best epoch, from cleangat.extract
#   sae/        the autoencoder of the last layer and the same autoencoder left untrained
#   study2/ study2-key/   the labels and the key, copied from the laptop once labelling is done; only `rewrite` reads them
#   results/ logs/
# The blind store, the dossiers and the scoring of labels are made on the laptop, where the labellers work:
# cleangat.gat_units blind, label-tool write, cleangat.gat_units score and figure.
#
#   cd ~/cleangat/gat-labels/checkout && slurm/hatteras/gat-units.sh            # everything up to the labels
#   cd ~/cleangat/gat-labels/checkout && slurm/hatteras/gat-units.sh rewrite    # once the labels are there
set -euo pipefail

ROOT=${ROOT:-/home/bizon/cleangat/gat-labels}
INPUTS=${INPUTS:-/home/bizon/cleangat/distmult-vectors/inputs}
# free_L3: a learned vector per node through three GAT layers, product score, no text. Best epoch by validation: 2.
CHECKPOINT=${CHECKPOINT:-/home/bizon/cleangat/clean-models/runs/robokop/free_L3/checkpoint_epoch_0002.pt}
LAYERS=$ROOT/layers/$(basename "$CHECKPOINT" .pt)
LAYER=$LAYERS/layer_3.npy
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$ROOT/logs" "$ROOT/sae" "$ROOT/results"

# job NAME AFTER CPUS MEM MODULE ARGS...: prints the job id. AFTER is "-" or job ids joined by colons.
job() {
  local name=$1 after=$2 cpus=$3 mem=$4
  shift 4
  local dependency=()
  [[ $after != - ]] && dependency=(--dependency="afterok:$after")
  sbatch --parsable --job-name="gl-$name" --cpus-per-task="$cpus" --mem="$mem" --output="$ROOT/logs/%x-%j.out" ${dependency[@]+"${dependency[@]}"} "$HERE/run.sbatch" "$@"
}

if [[ ${1:-} == rewrite ]]; then
  job rewrite - 16 64G cleangat.gat_units rewrite --inputs-dir="$INPUTS" --checkpoint="$CHECKPOINT" --layer="$LAYER" --final="$LAYERS/final_embeddings.npy" \
      --sae="$ROOT/sae/trained-1024-32.pt" --key-dir="$ROOT/study2-key" --labels-dir="$ROOT/study2/labels" --output="$ROOT/results/label_rewrite.json"
  exit
fi

extract=$(job extract - 16 64G cleangat.extract --inputs-dir="$INPUTS" --checkpoint="$CHECKPOINT" --output-dir="$ROOT/layers" --device=cpu)
# The settings chosen for DistMult: 1,024 directions, 32 a node, every node. The control is the same autoencoder with no steps.
trained=$(job sae "$extract" 16 32G cleangat.sae --layer="$LAYER" --output="$ROOT/sae/trained-1024-32.pt" --features=1024 --k=32)
untrained=$(job sae-untrained "$extract" 16 32G cleangat.sae --layer="$LAYER" --output="$ROOT/sae/untrained-1024-32.pt" --features=1024 --k=32 --steps=0)
job rebuilt "$trained:$untrained" 8 32G cleangat.gat_units rebuilt --layer="$LAYER" --saes "$ROOT/sae/trained-1024-32.pt" "$ROOT/sae/untrained-1024-32.pt" --output="$ROOT/results/rebuilt.json"
