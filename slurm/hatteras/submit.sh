#!/usr/bin/env bash
# Submit the CPU runs behind docs/pilot/other-models.md to Slurm on Hatteras.
#
# Layout on the cluster, all under /home/bizon/cleangat/other-models:
#   repo.git        a bare repository this branch is pushed to over SSH
#   checkout/       a worktree of it at the commit being run, with its .venv (uv sync, on the login node)
#   inputs/         text_embeddings.npy, node_categories.npy, edges.npz, edge_types.json, copied from the laptop
#   runs/           one directory per run; logs/ holds each job's output
#
# From the laptop, once:
#   ssh hatteras 'git init --bare ~/cleangat/other-models/repo.git'
#   git push hatteras:cleangat/other-models/repo.git HEAD:refs/heads/run
#   ssh hatteras 'cd ~/cleangat/other-models && git --git-dir=repo.git worktree add checkout run'
#   ssh hatteras 'cd ~/cleangat/other-models/checkout && ~/.local/bin/uv sync --frozen --python 3.12'   # torch 2.4.1 has no wheel for 3.13
#   scp data/runs/plain/checkpoint_epoch_0005.pt hatteras:cleangat/other-models/runs/plain/             # likewise residual_layernorm, epoch 12
#   scp data/gat_inputs_mf1_subclass_reduced/{text_embeddings.npy,node_categories.npy,edges.npz,edge_types.json} hatteras:cleangat/other-models/inputs/
# Then, on the login node:
#   cd ~/cleangat/other-models/checkout && slurm/hatteras/submit.sh            # everything
#   cd ~/cleangat/other-models/checkout && slurm/hatteras/submit.sh rotate     # the jobs whose name contains "rotate"
#
# Each `job` line is: a name, the names of the jobs it waits for (or -), then the module and its
# arguments. tests/test_slurm.py checks every line against the command line it calls.
set -euo pipefail

ROOT=${ROOT:-/home/bizon/cleangat/other-models}
INPUTS=$ROOT/inputs
RUNS=$ROOT/runs
ONLY=${1:-}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$RUNS/logs"
SUBMITTED=""  # "name=job id" words; no associative array, so this also runs under the bash 3 of macOS

job() {
  local name=$1 after=$2 wait_for="" other id
  shift 2
  if [[ -n $ONLY && $name != *"$ONLY"* ]]; then
    return
  fi
  if [[ $after != - ]]; then
    for other in ${after//,/ }; do
      for id in $SUBMITTED; do
        # a job left out by the filter is taken to have finished already
        [[ $id == "$other="* ]] && wait_for="$wait_for:${id#*=}"
      done
    done
  fi
  id=$(sbatch --parsable --job-name="cg-$name" --output="$RUNS/logs/%x-%j.out" ${wait_for:+--dependency="afterok$wait_for"} "$HERE/run.sbatch" "$@")
  SUBMITTED="$SUBMITTED $name=$id"
  echo "$name: job $id"
}

# The scorer alone on each node's own text and categories: no graph in the model at all.
job features-mlp - cleangat.train --inputs-dir=$INPUTS --output-dir=$RUNS/features_mlp --layers=0 --fanouts --epochs=20 --device=cpu
job features-mlp-valid features-mlp cleangat.evaluate --inputs-dir=$INPUTS --best-of=$RUNS/features_mlp --split=valid --device=cpu --output=$RUNS/features_mlp/valid_ranks_best.json --ranks-output=$RUNS/features_mlp/valid_ranks_best.npz
job features-mlp-test features-mlp cleangat.evaluate --inputs-dir=$INPUTS --best-of=$RUNS/features_mlp --split=test --device=cpu --output=$RUNS/features_mlp/test_ranks_best.json --ranks-output=$RUNS/features_mlp/test_ranks_best.npz

# node2vec vectors, then the same scorer over them.
job node2vec - cleangat.node2vec --inputs-dir=$INPUTS --output-dir=$ROOT/inputs_node2vec
job node2vec-mlp node2vec cleangat.train --inputs-dir=$ROOT/inputs_node2vec --output-dir=$RUNS/node2vec_mlp --layers=0 --fanouts --epochs=20 --device=cpu
job node2vec-mlp-valid node2vec-mlp cleangat.evaluate --inputs-dir=$ROOT/inputs_node2vec --best-of=$RUNS/node2vec_mlp --split=valid --device=cpu --output=$RUNS/node2vec_mlp/valid_ranks_best.json --ranks-output=$RUNS/node2vec_mlp/valid_ranks_best.npz
job node2vec-mlp-test node2vec-mlp cleangat.evaluate --inputs-dir=$ROOT/inputs_node2vec --best-of=$RUNS/node2vec_mlp --split=test --device=cpu --output=$RUNS/node2vec_mlp/test_ranks_best.json --ranks-output=$RUNS/node2vec_mlp/test_ranks_best.npz

# RotatE, DistMult and free vectors under the GAT's scorer, each at two learning rates; the one with the better validation MRR is reported.
for model in rotate distmult mlp; do
  for rate in 0.001 0.01; do
    run=${model}_lr${rate}
    job $run - cleangat.kge --inputs-dir=$INPUTS --output-dir=$RUNS/$run --model=$model --learning-rate=$rate --epochs=50 --device=cpu
    job $run-valid $run cleangat.evaluate --inputs-dir=$INPUTS --best-of=$RUNS/$run --split=valid --device=cpu --output=$RUNS/$run/valid_ranks_best.json --ranks-output=$RUNS/$run/valid_ranks_best.npz
    job $run-test $run cleangat.evaluate --inputs-dir=$INPUTS --best-of=$RUNS/$run --split=test --device=cpu --output=$RUNS/$run/test_ranks_best.json --ranks-output=$RUNS/$run/test_ranks_best.npz
  done
done

# The two GATs and the R-GCN were trained on ASHE. Ranking a checkpoint needs no GPU, so it is done here, which
# leaves the one ASHE slot to training. For each run the best epoch's checkpoint and metrics.jsonl are copied
# into $RUNS/<run>/ first (from ASHE through the staging pod, or from the laptop).
for run_epoch in plain:0005 residual_layernorm:0012; do
  run=${run_epoch%:*}
  epoch=${run_epoch#*:}
  for split in valid test; do
    job gat-$run-$split - cleangat.evaluate --inputs-dir=$INPUTS --checkpoint=$RUNS/$run/checkpoint_epoch_$epoch.pt --split=$split --device=cpu --output=$RUNS/$run/${split}_ranks_epoch_$epoch.json --ranks-output=$RUNS/$run/${split}_ranks_epoch_$epoch.npz
  done
done
for split in valid test; do
  job rgcn-$split - cleangat.evaluate --inputs-dir=$INPUTS --best-of=$RUNS/rgcn_residual_layernorm --split=$split --device=cpu --output=$RUNS/rgcn_residual_layernorm/${split}_ranks_best.json --ranks-output=$RUNS/rgcn_residual_layernorm/${split}_ranks_best.npz
done

# Every model's ranks read against node likeness; writes one small JSON file per split, which are all that is copied back.
# It waits for the evaluations above.
EVALUATIONS=""
for word in $SUBMITTED; do
  if [[ ${word%%=*} == *-valid || ${word%%=*} == *-test ]]; then
    EVALUATIONS="$EVALUATIONS,${word%%=*}"
  fi
done
# One job per split: finding each edge's closest look-alike is a Python loop of about 40 minutes a split.
for split in test valid; do
  job analysis-of-$split "${EVALUATIONS:--}" cleangat.other_models compute --inputs-dir=$INPUTS --runs-dir=$RUNS --output-dir=$ROOT/results --splits=$split
done
