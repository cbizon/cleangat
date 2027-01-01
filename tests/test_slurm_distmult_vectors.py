"""The job list of the DistMult vectors page has to agree with the CLIs it invokes; ``sbatch`` is replaced by a recorder."""

import argparse
import os
import shlex
import subprocess
from pathlib import Path

import pytest

from cleangat import distmult_vectors_run, extract, kge, sae

SCRIPT = Path(__file__).resolve().parent.parent / "slurm" / "hatteras" / "distmult-vectors.sh"


def submitted(tmp_path, *arguments, which="clean"):
    """{name: (jobs waited for, module, arguments)} for each job handed to sbatch; a job's id is its name."""
    fake = tmp_path / "bin" / "sbatch"
    fake.parent.mkdir()
    fake.write_text('#!/bin/bash\nprintf "%s\\n" "$(printf "%q " "$@")" >> "$RECORD"\nfor a in "$@"; do case $a in --job-name=*) echo "${a#--job-name=dv-$SET-}";; esac; done\n')
    fake.chmod(0o755)
    record = tmp_path / "record"
    environment = os.environ | {"PATH": f"{fake.parent}:{os.environ['PATH']}", "RECORD": str(record), "ROOT": str(tmp_path / "root"), "FIRST": str(tmp_path / "first"), "SET": which, "GATS": str(tmp_path / "first")}
    subprocess.run(["bash", str(SCRIPT), *arguments], check=True, env=environment, capture_output=True)
    jobs = {}
    for line in record.read_text().splitlines():
        words = shlex.split(line)
        at = next(i for i, word in enumerate(words) if word.endswith("run.sbatch"))
        options = dict(word[2:].split("=", 1) for word in words[:at] if "=" in word)
        after = options["dependency"].removeprefix("afterok:").split(":") if "dependency" in options else []
        name = options["job-name"].removeprefix(f"dv-{which}-")
        assert name not in jobs
        jobs[name] = (after, words[at + 1], words[at + 2:])
    return jobs


@pytest.fixture(scope="module")
def jobs(tmp_path_factory):
    return submitted(tmp_path_factory.mktemp("dv"))


def parsed(module, argv, monkeypatch):
    """The arguments a job's module would run with, without running it."""
    seen = []
    if module == "cleangat.kge":
        parser = argparse.ArgumentParser()
        kge.add_arguments(parser)
        return parser.parse_args(argv)
    target = {"cleangat.sae": sae, "cleangat.extract": extract}.get(module, distmult_vectors_run)
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", lambda self, args=None, original=argparse.ArgumentParser.parse_args: seen.append(original(self, args)) or (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        target.main(argv)
    monkeypatch.undo()
    return seen[0]


def test_every_line_parses_and_reads_only_what_an_earlier_job_writes(jobs, monkeypatch):
    written = {}
    for name, (after, module, argv) in jobs.items():
        args = vars(parsed(module, argv, monkeypatch))
        read = [args[key] for key in ("checkpoint", "sae", "train_nodes", "families_dir", "gat") if args.get(key) is not None] + list(args.get("checkpoints") or []) + list(args.get("saes") or [])
        read = [path for item in read for path in (item if isinstance(item, list) else [item])]
        for path in map(str, read):
            source = next((job for out, job in written.items() if path == out or path.startswith(out + "/")), None)
            if source is None:
                assert path.endswith("/first") or "/first/" in path, f"{name} reads {path}, which no earlier job writes"
            else:
                assert source in after, f"{name} reads {path} but does not wait for {source}"
        out = str(args.get("output") or args.get("output_dir"))
        assert out not in written
        written[out] = name


def test_the_other_seeds_differ_from_the_first_run_only_in_the_seed(jobs, monkeypatch):
    first, second = (parsed(*jobs[f"seed{seed}"][1:], monkeypatch) for seed in (1, 2))
    assert (first.seed, second.seed) == (1, 2)
    for args in (first, second):
        assert (args.model, args.dim, args.learning_rate, args.epochs, args.batch_size, args.num_negatives, args.node_init, args.negative_filter) == ("distmult", 256, 0.001, 50, 4096, 4, None, "train")


def test_the_control_autoencoders_are_not_trained(jobs, monkeypatch):
    for name, (_, module, argv) in jobs.items():
        if module == "cleangat.sae":
            assert (parsed(module, argv, monkeypatch).steps == 0) == name.startswith("sae-random-")


def test_a_filter_submits_only_matching_jobs(tmp_path):
    assert list(submitted(tmp_path, "^seed")) == ["seed1", "seed2"]


def test_the_leaky_set_is_trained_the_old_way_and_kept_apart(tmp_path, monkeypatch, jobs):
    leaky = submitted(tmp_path, which="leaky")
    assert set(leaky) == set(jobs)
    assert parsed(*leaky["seed1"][1:], monkeypatch).negative_filter == "all"
    for name, (_, module, argv) in leaky.items():
        if name != "families" and "extract" not in name:
            args = parsed(module, argv, monkeypatch)
            assert "/leaky" in str(getattr(args, "output", None) or args.output_dir), name


def test_the_short_leaky_model_differs_from_the_clean_seeds_in_the_filter_and_length_only(tmp_path, monkeypatch, jobs):
    short = submitted(tmp_path, which="leaky_short")
    args, clean = parsed(*short["seed0"][1:], monkeypatch), parsed(*jobs["seed1"][1:], monkeypatch)
    different = {key for key in vars(args) if vars(args)[key] != vars(clean)[key]}
    assert different == {"seed", "epochs", "negative_filter", "inputs_dir", "output_dir"} and (args.epochs, args.negative_filter) == (6, "all")
    assert set(short) == {"seed0", "scores-seed0", "concepts-distmult", "sae-seed0-all-1024-32", "measure-seed0-all-1024-32"} and all(after for name, (after, *_) in short.items() if name != "seed0")


def test_an_unknown_set_is_refused(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        submitted(tmp_path, which="other")
