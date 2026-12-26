"""The Hatteras job list has to agree with the CLIs it invokes, like the ASHE manifests.

``submit.sh`` is run with ``sbatch`` replaced by a recorder, so what is checked
is what the script would submit, loops and variables expanded.
"""

import argparse
import os
import shlex
import subprocess
from pathlib import Path

import pytest

from cleangat import kge, train

SLURM_DIR = Path(__file__).resolve().parent.parent / "slurm" / "hatteras"
ROOT = "/home/bizon/cleangat/other-models"


def submitted(tmp_path, only=None):
    """(name, dependency, module, arguments) for each job submit.sh hands to sbatch; job ids are the job names."""
    fake = tmp_path / "bin" / "sbatch"
    fake.parent.mkdir(exist_ok=True)
    fake.write_text('#!/bin/bash\nprintf "%s\\n" "$(printf "%q " "$@")" >> "$RECORD"\nfor a in "$@"; do case $a in --job-name=*) echo "${a#--job-name=cg-}";; esac; done\n')
    fake.chmod(0o755)
    record = tmp_path / "record"
    record.write_text("")
    environment = os.environ | {"PATH": f"{fake.parent}:{os.environ['PATH']}", "RECORD": str(record), "ROOT": str(tmp_path / "root")}
    subprocess.run(["bash", str(SLURM_DIR / "submit.sh"), *([only] if only else [])], check=True, env=environment, capture_output=True)
    jobs = []
    for line in record.read_text().splitlines():
        words = [word.replace(str(tmp_path / "root"), ROOT) for word in shlex.split(line)]
        script = next(i for i, word in enumerate(words) if word.endswith("run.sbatch"))
        options = dict(word[2:].split("=", 1) for word in words[:script] if "=" in word)
        after = options["dependency"].removeprefix("afterok:").split(":") if "dependency" in options else []
        jobs.append((options["job-name"].removeprefix("cg-"), after, words[script + 1], words[script + 2 :]))
    return jobs


@pytest.fixture(scope="module")
def jobs(tmp_path_factory):
    return submitted(tmp_path_factory.mktemp("slurm"))


def _evaluate_arguments(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs-dir", type=Path, required=True)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--best-of", type=Path)
    which.add_argument("--checkpoint", type=Path)
    parser.add_argument("--split", required=True, choices=["valid", "test"])
    parser.add_argument("--device", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ranks-output", type=Path, required=True)
    return parser.parse_args(argv)


def test_every_job_parses_and_writes_under_the_run_it_belongs_to(jobs):
    assert len(jobs) == len({name for name, *_ in jobs}) == 25
    for name, _, module, argv in jobs:
        if module == "cleangat.train":
            parser = argparse.ArgumentParser()
            train.add_arguments(parser)
            args = parser.parse_args(argv)
            assert len(args.fanouts) == args.layers == 0, f"{name}: the CPU runs have no layers"
            assert args.output_dir.parent == Path(ROOT, "runs") and args.device == "cpu"
        elif module == "cleangat.kge":
            parser = argparse.ArgumentParser()
            kge.add_arguments(parser)
            args = parser.parse_args(argv)
            assert args.output_dir == Path(ROOT, "runs", f"{args.model}_lr{args.learning_rate:g}") and args.device == "cpu"
        elif module == "cleangat.node2vec":
            parser = argparse.ArgumentParser()
            parser.add_argument("--inputs-dir", type=Path, required=True)
            parser.add_argument("--output-dir", type=Path, required=True)
            args = parser.parse_args(argv)
            assert args.inputs_dir == Path(ROOT, "inputs") and args.output_dir != args.inputs_dir
        elif module == "cleangat.evaluate":
            args = _evaluate_arguments(argv)
            run = args.best_of if args.checkpoint is None else args.checkpoint.parent
            which = "best" if args.checkpoint is None else args.checkpoint.stem.removeprefix("checkpoint_")
            assert args.output.parent == run and args.ranks_output == args.output.with_suffix(".npz"), f"{name} mixes runs"
            assert args.output.name == f"{args.split}_ranks_{which}.json" and args.device == "cpu", f"{name}: the output is named for another checkpoint"
        elif module == "cleangat.other_models":
            from cleangat.other_models import MODELS

            parser = argparse.ArgumentParser()
            parser.add_argument("command", choices=["compute"])
            parser.add_argument("--inputs-dir", type=Path, required=True)
            parser.add_argument("--runs-dir", type=Path, required=True)
            parser.add_argument("--output-dir", type=Path, required=True)
            parser.add_argument("--splits", required=True, choices=["valid", "test"])
            args = parser.parse_args(argv)
            assert name == f"analysis-of-{args.splits}"
            assert args.runs_dir == Path(ROOT, "runs") and args.output_dir.parent == Path(ROOT)
            # what it will read is what the evaluations write, or the R-GCN's files from ASHE
            written = {a.split("=", 1)[1] for _, _, m, other in jobs if m == "cleangat.evaluate" for a in other if a.startswith("--ranks-output=")}
            for key, model in MODELS.items():
                for run in model["runs"]:
                    for split in ("valid", "test"):
                        path = f"{args.runs_dir}/{run}/{model['ranks'].format(split=split)}.npz"
                        assert (path in written) != (key == "rgcn"), path
        else:
            pytest.fail(f"{name} runs {module}, which this test doesn't know how to check")


def test_the_gat_trainer_and_the_kge_trainer_are_given_the_same_negatives_and_validation(jobs):
    """Neither job list sets them, so both take the defaults, and the defaults agree."""
    gat, embedding = train.TrainConfig(Path("."), Path(".")), kge.KGEConfig(Path("."), Path("."))
    for setting in ("batch_size", "num_negatives", "eval_triples", "eval_candidates", "seed"):
        assert getattr(gat, setting) == getattr(embedding, setting), setting
    for name, _, module, argv in jobs:
        if module in ("cleangat.train", "cleangat.kge"):
            assert not any(a.startswith(("--batch-size", "--num-negatives", "--eval-", "--seed")) for a in argv), name


def test_every_model_is_ranked_on_both_splits_with_the_default_seed_and_candidates(jobs):
    trained = {tuple(a for a in argv if a.startswith("--output-dir="))[0].split("=", 1)[1] for _, _, module, argv in jobs if module in ("cleangat.train", "cleangat.kge")}
    ranked = {}
    for _, _, module, argv in jobs:
        if module == "cleangat.evaluate":
            assert not any(a.startswith(("--seed", "--limit", "--num-candidates", "--candidates-exclude-nodes")) for a in argv)
            args = _evaluate_arguments(argv)
            ranked.setdefault(str(args.best_of if args.checkpoint is None else args.checkpoint.parent), set()).add(args.split)
    gats = {f"{ROOT}/runs/plain", f"{ROOT}/runs/residual_layernorm"}  # trained on ASHE, ranked here
    assert ranked == {run: {"valid", "test"} for run in trained | gats}


def test_the_gats_are_ranked_at_the_epochs_their_validation_logs_put_first(jobs):
    checkpoints = {argv[1].split("=", 1)[1] for name, _, _, argv in jobs if name.startswith("gat-")}
    assert checkpoints == {f"{ROOT}/runs/plain/checkpoint_epoch_0005.pt", f"{ROOT}/runs/residual_layernorm/checkpoint_epoch_0012.pt"}


def test_a_job_waits_for_the_job_that_writes_what_it_reads(jobs):
    writes, waits = {}, {name: after for name, after, _, _ in jobs}
    for name, _, module, argv in jobs:
        if module not in ("cleangat.evaluate", "cleangat.other_models"):
            writes[next(a.split("=", 1)[1] for a in argv if a.startswith("--output-dir="))] = name

    def upstream(name):
        return set(waits[name]).union(*(upstream(other) for other in waits[name]))

    for name, after, module, argv in jobs:
        if module == "cleangat.other_models":
            assert set(after) == {other for other, _, m, _ in jobs if m == "cleangat.evaluate"}, "the analysis waits for every evaluation"
            continue
        reads = [a.split("=", 1)[1] for a in argv if a.startswith(("--inputs-dir=", "--best-of="))]
        assert {writes[path] for path in reads if path in writes} <= upstream(name), name
        assert set(after) <= set(writes.values()), f"{name} waits for a job that writes nothing it could read"


def test_the_scorer_over_node2vec_reads_the_node2vec_inputs_and_is_ranked_on_them(jobs):
    by_name = {name: argv for name, _, _, argv in jobs}
    node2vec_inputs = next(a for a in by_name["node2vec"] if a.startswith("--output-dir=")).split("=", 1)[1]
    for name in ("node2vec-mlp", "node2vec-mlp-valid", "node2vec-mlp-test"):
        assert f"--inputs-dir={node2vec_inputs}" in by_name[name], name
    assert f"--inputs-dir={ROOT}/inputs" in by_name["features-mlp"]


def test_a_name_filter_submits_only_the_matching_jobs_and_drops_waits_on_the_rest(tmp_path):
    chosen = submitted(tmp_path, only="rotate_lr0.01-")
    assert [name for name, *_ in chosen] == ["rotate_lr0.01-valid", "rotate_lr0.01-test"]
    assert all(after == [] for _, after, _, _ in chosen)


def test_the_batch_script_pins_threads_to_the_cores_it_asked_for():
    script = (SLURM_DIR / "run.sbatch").read_text()
    assert "#SBATCH --cpus-per-task=" in script and 'OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"' in script
    assert "#SBATCH --partition=batch" in script and "--gres" not in script, "Hatteras has no usable GPUs"
    assert "--no-sync" in script, "compute nodes must not try to rebuild the environment"
