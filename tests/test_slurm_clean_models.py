"""Every clean run must state the filter that does not leak, and the pairs that are compared must differ in one thing."""

import argparse
from pathlib import Path

import pytest

from cleangat import kge, train
from tests.test_slurm_graph_surgery import option, submitted

GRAPHS = ("robokop", "hetionet", "ogbl_biokg", "primekg", "fb15k237")


@pytest.fixture(scope="module")
def jobs(tmp_path_factory):
    listed, root = submitted(tmp_path_factory.mktemp("clean"), "clean-models.sh")
    return {name.removeprefix("cm-"): ([a.removeprefix("cm-") for a in after], module, argv) for name, after, module, argv in listed}, root


def parsed(module, argv):
    parser = argparse.ArgumentParser()
    (kge if module == "cleangat.kge" else train).add_arguments(parser)
    return parser.parse_args(argv)


def test_every_training_run_names_the_filter_that_does_not_leak(jobs):
    listed, root = jobs
    training = {name: job for name, job in listed.items() if job[1] != "cleangat.evaluate"}
    assert len(training) == 5 * 7 + 2 and len(listed) == 3 * len(training)
    for name, (after, module, argv) in training.items():
        args = parsed(module, argv)
        assert option(argv, "--negative-filter") == "train" == args.negative_filter and not after
        for split in ("valid", "test"):
            waits, evaluate, ranking = listed[f"{name}-{split}"]
            assert evaluate == "cleangat.evaluate" and len(waits) == 1 and option(ranking, "--split") == split
            assert option(ranking, "--best-of") == str(args.output_dir) and option(ranking, "--inputs-dir") == str(args.inputs_dir)


@pytest.mark.parametrize("graph", GRAPHS)
def test_the_free_vector_pair_differs_in_its_layers_only(jobs, graph):
    listed, _ = jobs
    with_layers, without = (vars(parsed(*listed[f"{graph}-free_{layers}"][1:])) for layers in ("L3", "L0"))
    assert {key for key in with_layers if with_layers[key] != without[key]} == {"output_dir", "layers", "fanouts", "epochs"}


def test_a_filter_picks_runs(tmp_path):
    listed, _ = submitted(tmp_path, "clean-models.sh", "fb15k237-distmult.*")
    assert len(listed) == 2 * 3


def test_the_default_filter_does_not_leak():
    assert train.TrainConfig(Path("a"), Path("b")).negative_filter == kge.KGEConfig(Path("a"), Path("b")).negative_filter == "train"
