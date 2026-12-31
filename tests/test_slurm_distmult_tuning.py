import argparse

from cleangat import train
from tests.test_slurm_graph_surgery import option, submitted


def test_every_setting_is_tried_once_unshielded_and_ranked_on_both_splits(tmp_path):
    jobs, _ = submitted(tmp_path, "distmult-tuning.sh")
    parser = argparse.ArgumentParser()
    train.add_arguments(parser)
    runs = {name: parser.parse_args(argv) for name, _, module, argv in jobs if module == "cleangat.train"}
    settings = {(a.learning_rate, a.weight_decay, a.num_negatives, a.hidden, a.uniform_negatives) for a in runs.values()}
    assert len(runs) == len(settings) == 18 and (0.001, 0.0, 4, 256, 0.0) in settings
    assert all(a.negative_filter == "train" and a.epochs == 150 and a.eval_every == a.checkpoint_every for a in runs.values())
    ranked = {(option(argv, "--best-of"), option(argv, "--split")) for _, after, module, argv in jobs if module == "cleangat.evaluate"}
    assert ranked == {(str(a.output_dir), split) for a in runs.values() for split in ("valid", "test")}
