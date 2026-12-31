#!/usr/bin/env bash
# Is DistMult's score on unchanged FB15k-237, with held-out edges no longer shielded, its level or just these settings?
#
# A small check, not a search: the settings of negative-rules.sh with one thing changed at a time (learning rate, L2 penalty, false edges per
# true one, vector size), the L2 penalty together with more false edges, and
# wrong nodes drawn uniformly from all nodes for a share of the false edges instead of by how often they occur with the relation. The best is to be picked on validation edges and quoted on test edges.
# ROOT is laid out as in negative-rules.sh; runs go to tuning/.
set -euo pipefail

ROOT=${ROOT:-/home/bizon/cleangat/distmult-tracin}
SOURCE=${SOURCE:-/home/bizon/cleangat/other-graphs/inputs/fb15k237}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$ROOT"/{logs,tuning}

ONLY=${1:-}  # part of a run's name, to submit only the runs that match

# try RATE PENALTY FALSE SIZE [UNIFORM SHARE]
try() {
  local name=rate$1_l2$2_false$3_size$4${5:+_uniform$5} trained split
  if [[ -n $ONLY && $name != *"$ONLY"* ]]; then
    return
  fi
  trained=$(sbatch --parsable --job-name="gs-tune-$name" --output="$ROOT/logs/%x-%j.out" --cpus-per-task=8 --mem=32G "$HERE/run.sbatch" cleangat.train \
            --inputs-dir="$SOURCE" --output-dir="$ROOT/tuning/$name" --device=cpu --node-vectors --node-vector-init=xavier --no-features --scorer=distmult --layers=0 --fanouts \
            --eval-every=5 --checkpoint-every=5 --epochs=150 --negative-filter=train --learning-rate="$1" --weight-decay="$2" --num-negatives="$3" --hidden="$4" --uniform-negatives="${5:-0}")
  for split in valid test; do
    sbatch --parsable --job-name="gs-tunerank-$name-$split" --output="$ROOT/logs/%x-%j.out" --cpus-per-task=8 --mem=32G --dependency="afterok:$trained" "$HERE/run.sbatch" cleangat.evaluate \
           --inputs-dir="$SOURCE" --best-of="$ROOT/tuning/$name" --split="$split" --device=cpu --output="$ROOT/tuning/$name/ranks_$split.json"
  done
}

try 0.001 0 4 256
for rate in 0.0001 0.0003 0.003; do try "$rate" 0 4 256; done
for size in 64 1024; do try 0.001 0 4 "$size"; done
for false in 16 32; do try 0.001 0 "$false" 256; done
for penalty in 1e-7 1e-6 1e-5; do
  for false in 4 32; do try 0.001 "$penalty" "$false" 256; done
done
for share in 0.5 1; do
  for false in 4 32; do try 0.001 0 "$false" 256 "$share"; done
done
