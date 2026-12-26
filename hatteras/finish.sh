#!/bin/bash
# Evaluate a graph's finished GAT runs and build its lookalikes.json. Run on the Hatteras login node; it only submits jobs.
#
#   hatteras/finish.sh GRAPH RUN=NAME [RUN=NAME ...]
#
# RUN is a directory under runs/GRAPH (e.g. residual_layernorm) and NAME the name its scores get in the page
# (gat_residual, gat_plain). For each run the checkpoint with the best logged validation MRR is ranked on every
# validation edge, with the seed and candidate count the similarity baseline replays. FB15k-237 runs are also
# ranked on the test split against every entity, and against the relation's own nodes only.
set -euo pipefail
O=/home/bizon/cleangat/other-graphs
graph=$1; shift
cd $O/run
mkdir -p $O/ranks $O/results/$graph
ranks=(); deps=()
for pair in "$@"; do
  run=${pair%%=*}; name=${pair##*=}
  epoch=$(.venv/bin/python - "$O/runs/$graph/$run" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
saved = {int(p.stem.rsplit("_", 1)[1]) for p in run.glob("checkpoint_epoch_*.pt")}
scored = [r for r in rows if "valid" in r and r["epoch"] in saved]
print(max(scored, key=lambda r: r["valid"]["mrr"])["epoch"])
PY
)
  checkpoint=$(printf "%s/runs/%s/%s/checkpoint_epoch_%04d.pt" $O $graph $run $epoch)
  out=$O/ranks/${graph}_${run}_valid
  job=$(sbatch --parsable --job-name=og-eval-$graph-$run --cpus-per-task=8 --mem=48G --time=6:00:00 hatteras/run.sbatch cleangat.evaluate \
        --inputs-dir $O/inputs/$graph --checkpoint $checkpoint --split valid --output $out.json --ranks-output $out.npz --device cpu)
  echo "$graph $run: epoch $epoch, evaluation job $job"
  ranks+=("$name=$out.npz"); deps+=("$job")
  cp $O/runs/$graph/$run/metrics.jsonl $O/results/$graph/metrics_$run.jsonl
  if [ "$graph" = fb15k237 ]; then
    for candidates in all relation; do
      sbatch --parsable --job-name=og-full-$run-$candidates --cpus-per-task=8 --mem=24G --time=6:00:00 hatteras/run.sbatch cleangat.full_ranking \
        --inputs-dir $O/inputs/$graph --checkpoint $checkpoint --split test --candidates $candidates \
        --output $O/results/$graph/full_ranking_test_${run}_$candidates.json --device cpu
    done
  fi
done
similarity=()
if [ -f $O/results/$graph/similarity/ranks.npz ]; then
  similarity=(--similarity similarity=$O/results/$graph/similarity/ranks.npz)
  cp $O/results/$graph/similarity/summary.json $O/results/$graph/similarity_summary.json
fi
cp $O/inputs/$graph/provenance.json $O/results/$graph/provenance.json
sbatch --parsable --dependency=afterok:$(IFS=:; echo "${deps[*]}") --job-name=og-look-$graph --cpus-per-task=4 --mem=64G --time=6:00:00 hatteras/run.sbatch \
  cleangat.graph_lookalikes --inputs-dir $O/inputs/$graph --ranks "${ranks[@]}" "${similarity[@]}" --output $O/results/$graph/lookalikes.json
