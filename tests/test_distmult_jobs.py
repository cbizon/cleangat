"""The Hatteras job list behind docs/pilot/distmult.md has to agree with the command lines it calls.

``hatteras/distmult.sh`` is run with ``sbatch`` replaced by a recorder, so what is checked is what it would submit.
"""

import argparse
import os
import shlex
import subprocess
from pathlib import Path

import pytest

from cleangat import kge, train

SCRIPT = Path(__file__).resolve().parent.parent / "hatteras" / "distmult.sh"


def submitted(tmp_path, only=None):
    """(name, the job it waits for, module, arguments) for each job; a job's id is its name."""
    fake = tmp_path / "bin" / "sbatch"
    fake.parent.mkdir(exist_ok=True)
    fake.write_text('#!/bin/bash\nprintf "%s\\n" "$(printf "%q " "$@")" >> "$RECORD"\nfor a in "$@"; do case $a in --job-name=*) echo "${a#--job-name=dm-}";; esac; done\n')
    fake.chmod(0o755)
    record = tmp_path / "record"
    record.write_text("")
    environment = os.environ | {"PATH": f"{fake.parent}:{os.environ['PATH']}", "RECORD": str(record), "ROOT": str(tmp_path / "root")}
    subprocess.run(["bash", str(SCRIPT), *([only] if only else [])], check=True, env=environment, capture_output=True)
    jobs = []
    for line in record.read_text().splitlines():
        words = shlex.split(line)
        script = next(i for i, word in enumerate(words) if word.endswith("run.sbatch"))
        options = dict(word[2:].split("=", 1) for word in words[:script] if "=" in word)
        jobs.append((options["job-name"].removeprefix("dm-"), options.get("dependency", "").removeprefix("afterok:") or None, words[script + 1], words[script + 2 :]))
    return jobs


@pytest.fixture(scope="module")
def jobs(tmp_path_factory):
    return submitted(tmp_path_factory.mktemp("jobs"))


def _parse(module, argv):
    parser = argparse.ArgumentParser()
    if module == "cleangat.evaluate":
        parser.add_argument("--inputs-dir", type=Path, required=True)
        which = parser.add_mutually_exclusive_group(required=True)
        which.add_argument("--best-of", type=Path)
        which.add_argument("--checkpoint", type=Path)
        parser.add_argument("--split", required=True, choices=["valid", "test", "train"])
        parser.add_argument("--limit", type=int, default=None)
        parser.add_argument("--device", required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--ranks-output", type=Path, required=True)
    else:
        {"cleangat.train": train, "cleangat.kge": kge}[module].add_arguments(parser)
    return parser.parse_args(argv)


def test_every_job_parses_and_no_two_share_a_name_or_an_output(jobs):
    names = [name for name, *_ in jobs]
    assert len(names) == len(set(names)) and len(jobs) > 40
    outputs = []
    for name, _, module, argv in jobs:
        args = _parse(module, argv)
        assert args.device == "cpu", name
        outputs.append(args.output_dir if module != "cleangat.evaluate" else args.ranks_output)
        if module == "cleangat.train":
            assert len(args.fanouts) == args.layers, name
            assert args.features or args.node_vectors, name
    assert len(outputs) == len(set(outputs))


def test_every_trained_run_is_ranked_on_validation_after_it_finishes(jobs):
    by_name = {name: (after, module, _parse(module, argv)) for name, after, module, argv in jobs}
    trained = [name for name, (_, module, _) in by_name.items() if module != "cleangat.evaluate"]
    assert trained
    for name in trained:
        after, module, args = by_name[f"{name}-valid"]
        assert after == name and module == "cleangat.evaluate" and args.split == "valid" and args.limit is None
        assert args.best_of == by_name[name][2].output_dir and args.inputs_dir == by_name[name][2].inputs_dir


def test_the_two_scorers_are_run_in_pairs_that_differ_in_nothing_else(jobs):
    runs = {name: vars(_parse(module, argv)) for name, _, module, argv in jobs if module == "cleangat.train"}
    pairs = [name for name in runs if name.endswith("_mlp")]
    assert len(pairs) >= 4
    for name in pairs:
        other = runs[name.removesuffix("_mlp") + "_distmult"]
        differing = {key for key in runs[name] if runs[name][key] != other[key]}
        assert differing == {"scorer", "output_dir"}, name


def test_the_size_sweep_changes_only_the_size(jobs):
    for graph in ("robokop", "fb15k237"):
        runs = [vars(_parse(module, argv)) for name, _, module, argv in jobs if module == "cleangat.kge" and name.startswith(f"{graph}-distmult_dim")]
        assert sorted(run["dim"] for run in runs) == [16, 32, 64, 128, 512]
        assert len({tuple(sorted((k, str(v)) for k, v in run.items() if k not in ("dim", "output_dir"))) for run in runs}) == 1


def test_a_name_filter_submits_only_the_matching_jobs(tmp_path):
    names = [name for name, *_ in submitted(tmp_path, only="hetionet")]
    assert names and all("hetionet" in name for name in names)
