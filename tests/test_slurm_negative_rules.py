"""The job list of the false-edge runs has to agree with the CLIs it invokes and change nothing but the false edges."""

import argparse

import pytest

from cleangat import train
from tests.test_slurm_graph_surgery import option, submitted


@pytest.fixture(scope="module")
def jobs(tmp_path_factory):
    import os

    os.environ["PREPARED"] = "1"  # the files of edges and pairs are made by commands tested in test_negatives
    try:
        return submitted(tmp_path_factory.mktemp("rules"), "negative-rules.sh")
    finally:
        del os.environ["PREPARED"]


def test_every_run_differs_from_the_others_only_in_graph_seed_and_false_edges(jobs):
    listed, root = jobs
    assert len(listed) == len({name for name, *_ in listed}) == 2 * (3 + 2 + 4 * (1 + 2 + 1 + 4)) + 1
    parser = argparse.ArgumentParser()
    train.add_arguments(parser)
    free = {"inputs_dir", "output_dir", "seed", "negative_filter", "never_false", "near_duplicates", "eval_exclude_nodes"}
    settings, by_name = set(), {name: (after, module, argv) for name, after, module, argv in listed}
    for name, (after, module, argv) in by_name.items():
        kind, arm, graph = name.split("-")
        if kind.startswith("rank"):
            assert option(argv, "--split") == ("test" if kind == "ranktest" else "valid")
            assert after == [f"train-{arm}-{graph}"] and module == "cleangat.evaluate"
            continue
        args = parser.parse_args(argv)
        settings.add(tuple(sorted((k, str(v)) for k, v in vars(args).items() if k not in free)))
        chosen, rule = arm.split("_")
        assert module == "cleangat.train" and args.negative_filter == chosen and args.layers == 0 and args.fanouts == []
        assert (args.never_false is not None) == (rule in ("heldout", "copies", "valid")) and (args.near_duplicates is not None) == (rule == "pairs")
        named = args.never_false or args.near_duplicates
        assert named is None or named.stem == ("valid" if rule == "valid" else f"{rule}_{graph.split('_')[1]}")
        ranked = by_name[f"rank-{arm}-{graph}"][2]
        assert option(ranked, "--best-of") == str(args.output_dir) and option(ranked, "--inputs-dir") == str(args.inputs_dir)
        clones = None if graph in ("seed0", "seed1", "decoys") else args.inputs_dir / "clones.npy"
        assert args.eval_exclude_nodes == clones and option(ranked, "--candidates-exclude-nodes") == (None if clones is None else str(clones))
    assert len(settings) == 1


def test_the_held_out_diagnostic_is_only_run_with_the_filter_of_the_earlier_runs(jobs):
    assert {name.split("-")[1] for name, *_ in jobs[0] if "heldout" in name} == {"all_heldout"}
