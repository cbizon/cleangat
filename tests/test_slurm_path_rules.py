"""The DistMult rules job list has to agree with the CLIs it invokes; ``sbatch`` is replaced by a recorder, as in test_slurm."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest

from cleangat import path_rules, path_rules_page

SCRIPT = Path(__file__).resolve().parent.parent / "slurm" / "hatteras" / "path-rules.sh"


def run(tmp_path, *arguments):
    """The finished process and, for each job, (name, dependency, module arguments); a job's id is its name."""
    fake = tmp_path / "bin" / "sbatch"
    fake.parent.mkdir(exist_ok=True)
    fake.write_text('#!/bin/bash\nprintf "%s\\n" "$(printf "%q " "$@")" >> "$RECORD"\nfor a in "$@"; do case $a in --job-name=*) echo "${a#--job-name=}";; esac; done\n')
    fake.chmod(0o755)
    record = tmp_path / "record"
    record.write_text("")
    environment = os.environ | {"PATH": f"{fake.parent}:{os.environ['PATH']}", "RECORD": str(record), "ROOT": str(tmp_path / "root")}
    done = subprocess.run(["bash", str(SCRIPT), *arguments], env=environment, capture_output=True, text=True)
    jobs = {}
    for line in record.read_text().splitlines():
        words = shlex.split(line)
        at = next(i for i, word in enumerate(words) if word.endswith("path-rules.sbatch"))
        options = dict(word[2:].split("=", 1) for word in words[:at] if "=" in word)
        jobs[options["job-name"]] = (options.get("dependency", "").removeprefix("afterok:"), words[at + 1 :])
    return done, jobs


def check_arguments(monkeypatch, module, argv):
    """The module's own parser accepts the arguments: parsing gets as far as reading the graph, which is not there."""
    def parsed(*_):
        raise InterruptedError
    monkeypatch.setattr(module, "load_edges" if module is path_rules else "overlap_shard", parsed)
    with pytest.raises(InterruptedError):
        module.main(argv)


def test_count_collapses_only_where_a_list_of_nodes_exists(tmp_path, monkeypatch):
    done, jobs = run(tmp_path, "count", "robokop", "in", "4")
    assert done.returncode == 0 and set(jobs) == {"pr-robokop-count", "pr-robokop-count-merge"}
    (tmp_path / "root" / "excluded").mkdir()
    (tmp_path / "root" / "excluded" / "robokop.npy").touch()
    done, jobs = run(tmp_path, "count", "robokop", "in", "4")
    assert set(jobs) == {f"pr-robokop-{name}" for name in ("count", "count-merge", "collapsed", "collapsed-merge")}
    assert jobs["pr-robokop-collapsed-merge"][0] == "pr-robokop-collapsed"
    for name, (_, argv) in jobs.items():
        assert any(a.startswith("--exclude-nodes=") for a in argv) == ("collapsed" in name)
        check_arguments(monkeypatch, path_rules, argv)


def test_predict_waits_for_the_fit(tmp_path, monkeypatch):
    done, jobs = run(tmp_path, "predict", "robokop", "in", "4", "run", "controls")
    assert done.returncode == 0 and jobs["pr-robokop-valid"][0] == "pr-robokop-fit" and jobs["pr-robokop-test-merge"][0] == "pr-robokop-test"
    for _, argv in jobs.values():
        check_arguments(monkeypatch, path_rules, argv)
    assert any(a.endswith("ranks_test_controls.npz") for a in jobs["pr-robokop-test-merge"][1])


def test_overlap(tmp_path, monkeypatch):
    done, jobs = run(tmp_path, "overlap", "robokop", "in", "4")
    assert done.returncode == 0 and len(jobs) == 2
    for _, argv in jobs.values():
        check_arguments(monkeypatch, path_rules_page, [a if not a.startswith("--shards-dir") else f"--shards-dir={tmp_path / 'o'}" for a in argv])


@pytest.mark.parametrize("arguments", [(), ("count", "robokop", "in"), ("nonsense", "robokop", "in", "4"), ("predict", "robokop", "in", "4")])
def test_wrong_use_is_refused(tmp_path, arguments):
    done, jobs = run(tmp_path, *arguments)
    assert done.returncode == 2 and not jobs
