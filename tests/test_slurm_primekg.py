"""The PrimeKG job list has to agree with the CLIs it invokes; ``sbatch`` is replaced by a recorder, as in test_slurm."""

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest

from cleangat import kge, train

SCRIPT = Path(__file__).resolve().parent.parent / "slurm" / "hatteras" / "primekg.sh"


def run(tmp_path, *arguments, mrrs=None):
    """The finished process, and (name, jobs waited for, module, arguments) for each job handed to sbatch; a job's id is its name."""
    fake = tmp_path / "bin" / "sbatch"
    fake.parent.mkdir(exist_ok=True)
    fake.write_text('#!/bin/bash\nprintf "%s\\n" "$(printf "%q " "$@")" >> "$RECORD"\nfor a in "$@"; do case $a in --job-name=*) echo "${a#--job-name=pk-}";; esac; done\n')
    fake.chmod(0o755)
    record, root = tmp_path / "record", tmp_path / "root"
    record.write_text("")
    (root / "ranks").mkdir(parents=True, exist_ok=True)
    for name, mrr in (mrrs or {}).items():
        (root / "ranks" / f"{name}.json").write_text(json.dumps({"mrr": mrr}))
    environment = os.environ | {"PATH": f"{fake.parent}:{os.environ['PATH']}", "RECORD": str(record), "ROOT": str(root)}
    done = subprocess.run(["bash", str(SCRIPT), *arguments], env=environment, capture_output=True, text=True)
    jobs = {}
    for line in record.read_text().splitlines():
        words = shlex.split(line)
        at = next(i for i, word in enumerate(words) if word.endswith("run.sbatch"))
        options = dict(word[2:].split("=", 1) for word in words[:at] if "=" in word)
        after = options["dependency"].removeprefix("afterok:").split(":") if "dependency" in options else []
        jobs[options["job-name"].removeprefix("pk-")] = (after, words[at + 1], words[at + 2:])
    return done, jobs, root


def parsed(module, argv):
    parser = argparse.ArgumentParser()
    module.add_arguments(parser)
    return parser.parse_args(argv)


def test_start_trains_what_the_other_graphs_were_given(tmp_path):
    done, jobs, root = run(tmp_path, "start")
    assert done.returncode == 0, done.stderr
    assert len(jobs) == 1 + 2 * 4 + 16 + 1
    gat = parsed(train, jobs["train-gat"][2])
    assert (gat.learning_rate, gat.residual, gat.layernorm, gat.layers, gat.eval_every, gat.checkpoint_every) == (0.001, True, True, 3, 1, 1)
    batches = -(-3_645_050 // 4096)
    for model in ("distmult", "rotate"):
        for rate in (0.001, 0.01):
            name = f"{model}_lr{rate}"
            args = parsed(kge, jobs[name][2])
            assert (args.model, args.learning_rate, args.dim, args.num_negatives) == (model, rate, 256, 4)
            assert args.epochs * batches == pytest.approx(50 * 1625, rel=0.02), "about as many batches as ROBOKOP's 50 epochs"
            after, module, argv = jobs[f"rank-{name}"]
            assert after == [name] and module == "cleangat.evaluate" and f"--best-of={args.output_dir}" in argv and "--split=valid" in argv
    assert jobs["merge"][0] == [f"lookup-{shard}" for shard in range(16)]


def test_finish_compares_the_better_learning_rate_of_each_model(tmp_path):
    mrrs = {"distmult_lr0.001": 0.5, "distmult_lr0.01": 0.4, "rotate_lr0.001": 0.3, "rotate_lr0.01": 0.35}
    done, jobs, root = run(tmp_path, "finish", mrrs=mrrs)
    assert done.returncode == 0, done.stderr
    ranks = root / "ranks"
    after, module, argv = jobs["look-models"]
    assert after == ["rank-gat"] and module == "cleangat.graph_lookalikes" and "--skip-nodes" in argv
    assert {f"distmult={ranks}/distmult_lr0.001.npz", f"rotate={ranks}/rotate_lr0.01.npz", f"gat_residual={ranks}/residual_layernorm.npz",
            f"similarity={ranks}/lookup.npz"} <= set(argv)
    assert "--skip-nodes" not in jobs["look-nodes"][2]


def test_finish_stops_when_a_rank_file_is_missing_and_a_stage_must_be_named(tmp_path):
    done, jobs, _ = run(tmp_path, "finish", mrrs={"distmult_lr0.001": 0.5})
    assert done.returncode != 0 and "look-models" not in jobs
    done, jobs, _ = run(tmp_path)
    assert done.returncode != 0 and "usage" in done.stderr and not jobs


def test_reversed_ranks_every_predictor_without_the_reversed_candidates(tmp_path):
    graphs = ("primekg", "hetionet", "ogbl_biokg", "fb15k237")
    done, jobs, root = run(tmp_path, "reversed", *graphs)
    assert done.returncode == 0, done.stderr
    assert len(jobs) == len(graphs) * (3 + 16 + 1 + 1)
    for graph in graphs:
        ranked = [f"reversed-{graph}-{model}" for model in ("gat", "distmult", "rotate")]
        lookups = [f"reversed-{graph}-lookup-{shard}" for shard in range(16)]
        assert all("--filter-reversed" in jobs[name][2] for name in ranked + lookups)
        assert all(any(word.startswith("--best-of=") and (graph in word or graph == "primekg") for word in jobs[name][2]) for name in ranked)
        assert jobs[f"reversed-{graph}-merge"][0] == lookups
        after, module, argv = jobs[f"reversed-{graph}-look"]
        assert after == [*ranked, f"reversed-{graph}-merge"] and module == "cleangat.graph_lookalikes"
        written = {word.removeprefix("--ranks-output=") for name in ranked for word in jobs[name][2] if word.startswith("--ranks-output=")}
        assert {word.split("=", 1)[1] for word in argv if word.endswith(".npz")} == written | {f"{root}/ranks/reversed_{graph}_lookup.npz"}


def test_reversed_on_robokop_runs_only_the_lookup_and_reads_the_earlier_ranks(tmp_path):
    done, jobs, root = run(tmp_path, "reversed", "robokop")
    assert done.returncode == 0, done.stderr
    assert len(jobs) == 64 + 1 + 1
    after, _, argv = jobs["reversed-robokop-look"]
    assert after == ["reversed-robokop-merge"]
    assert [word for word in argv if "distmult/probe/reversed/" in word] == [f"{name}=/home/bizon/cleangat/distmult/probe/reversed/{file}.npz"
                                                                          for name, file in (("gat_residual", "gat"), ("distmult", "distmult"), ("rotate", "rotate"))]
    for wrong in ([], ["no_such_graph"]):
        done, jobs, _ = run(tmp_path, "reversed", *wrong)
        assert done.returncode != 0 and not jobs


def test_corrected_pairs_the_usual_ranks_with_the_reversed_ones(tmp_path):
    done, jobs, root = run(tmp_path, "corrected", "primekg", "robokop", "fb15k237")
    assert done.returncode == 0, done.stderr
    assert list(jobs) == ["corrected-primekg", "corrected-robokop", "corrected-fb15k237"]
    for graph in ("primekg", "robokop", "fb15k237"):
        _, module, argv = jobs[f"corrected-{graph}"]
        pairs = dict(word.split("=", 1) for word in argv if "," in word)
        assert module == "cleangat.undirected" and set(pairs) == {"distmult", "rotate", "gat_residual", "similarity"}
        assert all("reversed" in pair.split(",")[1] and "reversed" not in pair.split(",")[0] for pair in pairs.values())
