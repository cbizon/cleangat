import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "slurm" / "hatteras" / "gat-units.sh"


@pytest.fixture
def submitted(tmp_path):
    """Run the script with an sbatch that only writes down what it was given; returns a function giving the jobs, one list of arguments each."""
    fake = tmp_path / "bin" / "sbatch"
    fake.parent.mkdir()
    fake.write_text(f'#!/bin/bash\nn=$(wc -l < "{tmp_path}/jobs" 2>/dev/null || echo 0)\nprintf "%s\\t" "$@" >> "{tmp_path}/jobs"\necho >> "{tmp_path}/jobs"\necho $((n + 100))\n')
    fake.chmod(0o755)

    def run(*arguments: str) -> list[list[str]]:
        (tmp_path / "jobs").unlink(missing_ok=True)
        env = os.environ | {"PATH": f"{fake.parent}:{os.environ['PATH']}", "ROOT": str(tmp_path / "root")}
        subprocess.run(["bash", str(SCRIPT), *arguments], check=True, env=env, capture_output=True)
        return [line.rstrip("\t").split("\t") for line in (tmp_path / "jobs").read_text().splitlines()]

    return run


def named(job: list[str]) -> str:
    return next(a for a in job if a.startswith("--job-name=")).split("=")[1]


def test_the_autoencoders_wait_for_the_layer_and_differ_only_in_training(submitted):
    jobs = {named(job): job for job in submitted()}
    assert list(jobs) == ["gl-extract", "gl-sae", "gl-sae-untrained", "gl-rebuilt"]
    assert not any(a.startswith("--dependency") for a in jobs["gl-extract"]) and "--dependency=afterok:100" in jobs["gl-sae"] and "--dependency=afterok:100" in jobs["gl-sae-untrained"]
    assert "--dependency=afterok:101:102" in jobs["gl-rebuilt"]
    trained, untrained = (jobs[name][jobs[name].index("cleangat.sae") + 1:] for name in ("gl-sae", "gl-sae-untrained"))
    assert [a for a in untrained if a not in trained] == [next(a for a in untrained if a.startswith("--output=")), "--steps=0"]
    assert {"--features=1024", "--k=32"} <= set(trained) and any(a.endswith("checkpoint_epoch_0002/layer_3.npy") for a in trained)
    assert any(a.endswith("free_L3/checkpoint_epoch_0002.pt") for a in jobs["gl-extract"])


def test_the_label_swap_is_submitted_by_itself(submitted):
    (job,) = submitted("rewrite")
    assert named(job) == "gl-rewrite" and job[job.index("cleangat.gat_units") + 1] == "rewrite"
    assert any(a.endswith("sae/trained-1024-32.pt") for a in job) and any(a.endswith("final_embeddings.npy") for a in job)


def test_every_line_is_understood_by_the_module_it_calls(submitted, tmp_path, monkeypatch):
    from cleangat import gat_units, sae

    seen = []
    for name in ("rebuilt_share", "rewrite"):
        monkeypatch.setattr(gat_units, name, lambda args, name=name: seen.append(name))
    for job in submitted() + submitted("rewrite"):
        if "cleangat.gat_units" in job:
            gat_units.main(job[job.index("cleangat.gat_units") + 1:])
        elif "cleangat.sae" in job:
            with pytest.raises(FileNotFoundError):  # the arguments parse; the layer is not there to read
                sae.main(job[job.index("cleangat.sae") + 1:])
    assert seen == ["rebuilt_share", "rewrite"]
