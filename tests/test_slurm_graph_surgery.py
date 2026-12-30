"""The graph surgery job lists have to agree with the CLIs they invoke; ``sbatch`` is replaced by a recorder, as in test_slurm."""

import argparse
import os
import shlex
import subprocess
from pathlib import Path

import pytest

from cleangat import train

SLURM_DIR = Path(__file__).resolve().parent.parent / "slurm" / "hatteras"


def submitted(tmp_path, script, *arguments, prepare=()):
    """(name, jobs waited for, module, arguments) for each job the script hands to sbatch; a job's id is its name."""
    fake = tmp_path / "bin" / "sbatch"
    fake.parent.mkdir(exist_ok=True)
    fake.write_text('#!/bin/bash\nprintf "%s\\n" "$(printf "%q " "$@")" >> "$RECORD"\nfor a in "$@"; do case $a in --job-name=*) echo "${a#--job-name=gs-}";; esac; done\n')
    fake.chmod(0o755)
    record, root = tmp_path / "record", tmp_path / "root"
    record.write_text("")
    for directory in prepare:
        (root / directory).mkdir(parents=True)
    environment = os.environ | {"PATH": f"{fake.parent}:{os.environ['PATH']}", "RECORD": str(record), "ROOT": str(root), "SOURCE": str(root / "source")}
    subprocess.run(["bash", str(SLURM_DIR / script), *arguments], check=True, env=environment, capture_output=True)
    jobs = []
    for line in record.read_text().splitlines():
        words = shlex.split(line)
        at = next(i for i, word in enumerate(words) if word.endswith("run.sbatch"))
        options = dict(word[2:].split("=", 1) for word in words[:at] if "=" in word)
        after = options["dependency"].removeprefix("afterok:").split(":") if "dependency" in options else []
        jobs.append((options["job-name"].removeprefix("gs-"), after, words[at + 1], words[at + 2:]))
    return jobs, root


def option(argv, name):
    """The value of ``--name=value`` or ``--name value``, or None."""
    for i, word in enumerate(argv):
        if word == name:
            return argv[i + 1]
        if word.startswith(name + "="):
            return word.split("=", 1)[1]
    return None


VARIANTS = [f"fb15k237_{copy}_{share}" for copy in ("all", "train") for share in ("010", "025", "050", "100")]


@pytest.fixture(scope="module")
def clone_jobs(tmp_path_factory):
    # the variants' inputs are there already, so the script clones nothing
    return submitted(tmp_path_factory.mktemp("clones"), "graph-surgery-clones.sh", prepare=[f"inputs/{name}" for name in VARIANTS])


def test_every_graph_gets_the_same_pipeline(clone_jobs):
    jobs, root = clone_jobs
    names = ["fb15k237_seed0", "fb15k237_seed1", *VARIANTS]
    assert len(jobs) == len({name for name, *_ in jobs}) == len(names) * (1 + 1 + 8 + 1 + 1)
    by_name = {name: (after, module, argv) for name, after, module, argv in jobs}
    parser = argparse.ArgumentParser()
    train.add_arguments(parser)
    schedules = set()
    for name in names:
        after, module, argv = by_name[f"train-{name}"]
        args = parser.parse_args(argv)
        assert module == "cleangat.train" and after == [] and args.output_dir == root / "runs" / name and args.device == "cpu"
        assert args.eval_every == args.checkpoint_every, "the best epoch by validation must have a checkpoint"
        schedules.add((args.epochs, args.eval_every, args.learning_rate, args.batch_size, args.num_negatives, tuple(args.fanouts), args.hidden))
        assert by_name[f"rank-{name}"][0] == [f"train-{name}"] and option(by_name[f"rank-{name}"][2], "--best-of") == str(args.output_dir)
        assert option(by_name[f"rank-{name}"][2], "--inputs-dir") == str(args.inputs_dir)
        assert by_name[f"merge-{name}"][0] == [f"lookup-{name}-{shard}" for shard in range(8)]
        assert set(by_name[f"look-{name}"][0]) == {f"rank-{name}", f"merge-{name}"}
        assert option(by_name[f"look-{name}"][2], "--ranks") == f"gat={option(by_name[f'rank-{name}'][2], '--ranks-output')}"
        assert option(by_name[f"look-{name}"][2], "--similarity") == f"similarity={option(by_name[f'merge-{name}'][2], '--output')}"
    assert len(schedules) == 1, "every graph is trained on the same schedule"
    assert parser.parse_args(by_name["train-fb15k237_seed1"][2]).seed == 1 and parser.parse_args(by_name["train-fb15k237_all_100"][2]).seed == 0


def test_clones_are_left_out_of_what_is_ranked_everywhere_and_only_there(clone_jobs):
    jobs, root = clone_jobs
    for name, _, module, argv in jobs:
        graph = name.split("-", 1)[1].removesuffix("-" + name.rsplit("-", 1)[-1]) if name.startswith("lookup-") else name.split("-", 1)[1]
        clones = None if graph.startswith("fb15k237_seed") else str(root / "inputs" / graph / "clones.npy")
        expected = {"cleangat.train": "--eval-exclude-nodes", "cleangat.evaluate": "--candidates-exclude-nodes", "cleangat.similarity": "--candidates-exclude-nodes"}.get(module)
        if expected is not None:
            assert option(argv, expected) == clones, name
            assert option(argv, "--inputs-dir") == str(root / "source" if clones is None else root / "inputs" / graph), name
        # the clones stay in the graph: nothing removes them from training or from the look-alikes
        assert option(argv, "--exclude-nodes") is None, name


def test_a_name_filter_submits_one_graph(tmp_path):
    jobs, _ = submitted(tmp_path, "graph-surgery-clones.sh", "all_025", prepare=["inputs/fb15k237_all_025"])
    assert len(jobs) == 12 and all("fb15k237_all_025" in name for name, *_ in jobs)


def test_the_thinned_stages_rank_everything_on_the_thinned_graph(tmp_path):
    jobs, root = submitted(tmp_path, "graph-surgery-thinned.sh", "greedy_030", "lookup", "text", "random")
    excluded = str(root / "excluded" / "greedy_030.npy")
    by_name = {name: (after, module, argv) for name, after, module, argv in jobs}
    assert len(jobs) == 2 * 64 + 2 + 2 * 3 + 1
    for graph, flag in (("thinned", "--exclude-nodes"), ("full", "--candidates-exclude-nodes")):
        for name in [f"lookup-greedy_030-{graph}-{shard}" for shard in range(64)] + [f"merge-greedy_030-{graph}"]:
            assert option(by_name[name][2], flag) == excluded and len([a for a in by_name[name][2] if a == excluded]) == 1, name
    parser = argparse.ArgumentParser()
    train.add_arguments(parser)
    for features in ("text", "random"):
        args = parser.parse_args(by_name[f"train-greedy_030-{features}"][2])
        assert str(args.exclude_nodes) == excluded and args.eval_exclude_nodes is None and args.device == "cpu"
        own, whole = by_name[f"rank-greedy_030-{features}-thinned"], by_name[f"rank-greedy_030-{features}-full"]
        assert own[0] == [f"train-greedy_030-{features}"] and option(own[2], "--best-of") == str(args.output_dir)
        # the model trained on the thinned graph reads its own exclusion from its checkpoint; the whole-graph model is told what to leave out of the ranking
        assert option(own[2], "--candidates-exclude-nodes") is None and option(whole[2], "--candidates-exclude-nodes") == excluded
        assert option(whole[2], "--inputs-dir") == option(own[2], "--inputs-dir") == str(args.inputs_dir)
    look = by_name["look-greedy_030"]
    assert set(look[0]) == {f"merge-greedy_030-{g}" for g in ("thinned", "full")} | {f"rank-greedy_030-{f}-{g}" for f in ("text", "random") for g in ("thinned", "full")}
    assert option(look[2], "--exclude-nodes") == excluded
    assert [a.split("=")[0] for a in look[2] if a.startswith("gat_")] == ["gat_text_full", "gat_text_thinned", "gat_random_full", "gat_random_thinned"]


def test_a_stage_left_out_is_not_submitted_or_waited_for(tmp_path):
    jobs, _ = submitted(tmp_path, "graph-surgery-thinned.sh", "families_050", "random")
    assert [name for name, *_ in jobs] == ["train-families_050-random", "rank-families_050-random-thinned", "rank-families_050-random-full", "look-families_050"]
    assert set(jobs[-1][1]) == {"rank-families_050-random-thinned", "rank-families_050-random-full"}
    with pytest.raises(subprocess.CalledProcessError):
        submitted(tmp_path, "graph-surgery-thinned.sh", "families_050", "nonsense")


def test_the_free_vector_models_are_trained_and_ranked_alike_on_every_graph(tmp_path):
    jobs, root = submitted(tmp_path, "free-vector-clones.sh")
    surgery = Path("/home/bizon/cleangat/graph-surgery")
    graphs = ["fb15k237_seed0", "fb15k237_seed1", *VARIANTS]
    by_name = {name: (after, module, argv) for name, after, module, argv in jobs}
    assert len(jobs) == len(by_name) == 2 * (2 * len(graphs) + 1)
    parser = argparse.ArgumentParser()
    train.add_arguments(parser)
    for model, layers in (("gat", 3), ("none", 0)):
        settings = set()
        for graph in graphs:
            cloned = not graph.startswith("fb15k237_seed")
            inputs = surgery / "inputs" / graph if cloned else root / "source"
            clones = str(inputs / "clones.npy") if cloned else None
            args = parser.parse_args(by_name[f"train-{model}-{graph}"][2])
            assert args.inputs_dir == inputs and args.layers == layers and len(args.fanouts) == layers
            assert args.node_vectors and not args.features and args.scorer == "distmult" and args.node_vector_init == "xavier"
            assert args.eval_every == args.checkpoint_every and args.exclude_nodes is None
            assert (None if args.eval_exclude_nodes is None else str(args.eval_exclude_nodes)) == clones
            assert args.seed == (1 if graph == "fb15k237_seed1" else 0)
            settings.add((args.epochs, args.learning_rate, args.batch_size, args.num_negatives, args.hidden))
            after, module, argv = by_name[f"rank-{model}-{graph}"]
            assert after == [f"train-{model}-{graph}"] and module == "cleangat.evaluate"
            assert option(argv, "--best-of") == str(args.output_dir) and option(argv, "--candidates-exclude-nodes") == clones
        assert len(settings) == 1
        after, module, argv = by_name[f"compare-{model}"]
        assert module == "cleangat.graph_surgery_report" and set(after) == {f"rank-{model}-{graph}" for graph in graphs}
        assert option(argv, "--ranks-dir") == str(root / model / "ranks") and option(argv, "--lookup-dir") == str(surgery / "ranks")
