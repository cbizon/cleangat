"""The traced runs' job list has to agree with the CLIs it invokes."""

import argparse

from cleangat import kge
from tests.test_slurm_graph_surgery import option, submitted


def parsed(argv):
    parser = argparse.ArgumentParser()
    kge.add_arguments(parser)
    return parser.parse_known_args(argv)


def test_the_fb15k237_traces_differ_in_graph_filter_and_length_only(tmp_path):
    jobs, root = submitted(tmp_path, "distmult-traces.sh", "fb")
    assert len(jobs) == 6 and all(module == "cleangat.tracin" for _, _, module, _ in jobs)
    settings = set()
    for name, _, _, argv in jobs:
        args, extra = parsed(argv)
        _, _, chosen, graph = name.split("-")
        assert args.negative_filter == chosen and args.epochs == {"all": 200, "train": 60}[chosen]
        assert args.eval_exclude_nodes == (None if graph == "seed0" else args.inputs_dir / "clones.npy")
        settings.add((args.learning_rate, args.batch_size, args.dim, args.seed, args.node_init, tuple(extra)))
    assert len(settings) == 1


def test_every_robokop_run_is_ranked_on_both_splits_and_waits_for_what_it_reads(tmp_path):
    jobs, root = submitted(tmp_path, "distmult-traces.sh", "robokop")
    by_name = {name: (after, module, argv) for name, after, module, argv in jobs}
    pairs = option(by_name["robokop-pairs"][2], "--output")
    for chosen in ("all", "train"):
        assert by_name[f"count-robokop-{chosen}"][0] == ["robokop-pairs"] and option(by_name[f"count-robokop-{chosen}"][2], "--pairs") == pairs
        for rule, job in (("plain", f"trace-robokop-{chosen}"), ("pairs", f"train-robokop-{chosen}-pairs")):
            after, _, argv = by_name[job]
            args, _ = parsed(argv)
            assert args.negative_filter == chosen and args.epochs == 50
            assert (after, args.near_duplicates and str(args.near_duplicates)) == ((["robokop-pairs"], pairs) if rule == "pairs" else ([], None))
            for split in ("valid", "test"):
                waits, module, ranked = by_name[f"rank-robokop-{chosen}-{rule}-{split}"]
                assert waits == [job] and module == "cleangat.evaluate" and option(ranked, "--best-of") == str(args.output_dir) and option(ranked, "--split") == split
