#!/usr/bin/env bash
# The runs behind docs/pilot/tracin-paths.md, on Hatteras. Submit from a checkout of this repository with its .venv, in this order:
#
#   slurm/hatteras/tracin-paths.sh describe   # similarity and connections of every accurate hidden edge
#   slurm/hatteras/tracin-paths.sh choose     # draw the predictions (runs here, seconds)
#   slurm/hatteras/tracin-paths.sh measure    # TracIn and every path measure
#   slurm/hatteras/tracin-paths.sh top-edges  # the best neighbours at each end, for the examples
#   slurm/hatteras/tracin-paths.sh retrain    # RotatE again without the best paths, and the controls: 18 runs of 16 cores, 3 hours
set -euo pipefail

ROOT=${ROOT:-$HOME/cleangat/tracin-paths}
IN=${IN:-$HOME/cleangat/other-models/inputs}
MODEL=${MODEL:-$HOME/cleangat/clean-models/runs/robokop/rotate_lr0.01}
OUT=$ROOT/results
ARMS="path1 other1 path10 other10 random10"
PY="$HOME/.local/bin/uv run --frozen --no-sync python -u -m"
TP="$PY cleangat.tracin_paths"
mkdir -p "$ROOT/logs" "$OUT"

# submit NAME CPUS OPTIONS COMMAND: prints the job id
submit() {
  sbatch --parsable --job-name="tp-$1" --cpus-per-task="$2" --mem=24G --time=12:00:00 --output="$ROOT/logs/%x-%j.out" $3 \
         --wrap "set -euo pipefail; export OMP_NUM_THREADS=$2 MKL_NUM_THREADS=$2 OPENBLAS_NUM_THREADS=$2; $4"
}

case $1 in
  describe)
    submit describe 1 --array=0-63 "$TP describe --inputs-dir $IN --ranks $MODEL/valid_ranks_best.npz $MODEL/test_ranks_best.npz --output-dir $OUT/edges --shard \$SLURM_ARRAY_TASK_ID --shards 64" ;;
  choose)
    $TP choose --edges-dir "$OUT/edges" --shards 64 --output-dir "$OUT" ;;
  measure)
    submit measure 2 --array=0-63 "$TP measure --inputs-dir $IN --checkpoint $MODEL/checkpoint_epoch_0049.pt --chosen $OUT/chosen.npz --output-dir $OUT/measure --shard \$SLURM_ARRAY_TASK_ID --shards 64" ;;
  top-edges)
    submit top-edges 4 "" "$TP top-edges --inputs-dir $IN --checkpoint $MODEL/checkpoint_epoch_0049.pt --chosen $OUT/chosen.npz --samples $OUT/samples.json --output $OUT/top_edges.json" ;;
  retrain)
    plan="$TP plan --inputs-dir $IN --checkpoint $MODEL/checkpoint_epoch_0049.pt --chosen $OUT/chosen.npz --samples $OUT/samples.json --output-dir $OUT/removal"
    for arm in $ARMS; do
      plan="$plan; $TP reduce --inputs-dir $IN --removed $OUT/removal/removed.npz --arm $arm --output-dir $ROOT/inputs/$arm"
    done
    first=$(submit plan 4 "" "$plan")
    echo "plan: $first"
    for seed in 1 2 3; do
      for arm in full $ARMS; do
        train=$ROOT/inputs/$arm run=$ROOT/runs/$arm-$seed
        [[ $arm == full ]] && train=$IN
        # the checkpoint (650 MB) is not needed once the predictions are ranked
        submit "$arm-$seed" 16 "--dependency=afterok:$first" "$PY cleangat.kge --inputs-dir $train --output-dir $run --model rotate --learning-rate 0.01 --epochs 50 --negative-filter train --device cpu --seed $seed; $TP rank --inputs-dir $IN --run-dir $run --chosen $OUT/chosen.npz --plan $OUT/removal/plan.json --output $OUT/removal/ranks-$arm-$seed.npz; rm $run/checkpoint_epoch_*.pt"
      done
    done ;;
  *) echo "unknown step $1" >&2; exit 2 ;;
esac
