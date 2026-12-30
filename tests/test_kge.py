import json

import numpy as np
import pytest
import torch

from cleangat.evaluate import evaluate_checkpoint, ranking_metrics
from cleangat.graph_data import KnownTriples, RelationPools, load_inputs
from cleangat.kge import KGEConfig, build_kge, load_kge, main, train_kge


def _config(inputs_dir, output_dir, **overrides):
    settings = dict(inputs_dir=inputs_dir, output_dir=output_dir, dim=8, epochs=2, batch_size=64, eval_triples=20, eval_candidates=10, device="cpu")
    return KGEConfig(**(settings | overrides))


@pytest.mark.parametrize("model", ["rotate", "distmult", "mlp"])
def test_training_logs_every_epoch_and_keeps_only_the_best_checkpoint(inputs_dir, tmp_path, model):
    output = tmp_path / "run"
    train_kge(_config(inputs_dir, output, model=model, epochs=3))
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in rows] == [1, 2, 3]
    assert all(0 < row["valid"]["mrr"] <= 1 and row["scored_examples"] > 0 for row in rows)
    best = max(rows, key=lambda row: row["valid"]["mrr"])["epoch"]
    assert [p.name for p in output.glob("checkpoint_epoch_*.pt")] == [f"checkpoint_epoch_{best:04d}.pt"]
    saved = torch.load(output / f"checkpoint_epoch_{best:04d}.pt", weights_only=False)
    assert saved["kind"] == "kge" and saved["epoch"] == best and saved["model_config"]["model"] == model
    assert json.loads((output / "config.json").read_text())["num_negatives"] == 4


def test_training_lowers_the_loss(inputs_dir, tmp_path):
    train_kge(_config(inputs_dir, tmp_path / "run", epochs=30, learning_rate=0.05))
    rows = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["loss"] < 0.8 * rows[0]["loss"]


def test_a_trained_model_ranks_its_training_edges_above_chance(inputs_dir, tmp_path):
    """Free vectors can memorise what they were trained on; if they cannot, the loop is not training the scorer that is ranked."""
    output = tmp_path / "run"
    train_kge(_config(inputs_dir, output, epochs=60, learning_rate=0.05))
    inputs = load_inputs(inputs_dir)
    saved = torch.load(next(output.glob("checkpoint_epoch_*.pt")), weights_only=False)
    train = inputs.triples["train"]
    pools = RelationPools.from_train(train, inputs.num_relations)
    # only the ranked edges are known, so every other candidate is a rival
    known = KnownTriples.from_triples([train], inputs.num_nodes, inputs.num_relations)
    trained = ranking_metrics(load_kge(saved, torch.device("cpu")), train, pools, known, np.random.default_rng(0), num_candidates=20)
    torch.manual_seed(0)
    untrained = ranking_metrics(build_kge(**saved["model_config"]), train, pools, known, np.random.default_rng(0), num_candidates=20)
    assert trained.mrr > untrained.mrr + 0.1


def test_a_run_does_not_write_into_a_directory_that_holds_another(inputs_dir, tmp_path):
    train_kge(_config(inputs_dir, tmp_path / "run", epochs=1))
    with pytest.raises(FileExistsError, match="does not resume"):
        train_kge(_config(inputs_dir, tmp_path / "run", epochs=1))


def test_an_unknown_model_is_an_error():
    with pytest.raises(ValueError, match="Unknown model"):
        build_kge("transe", 10, 2, 4, 1.0)


def test_the_evaluation_ranks_a_kge_checkpoint_on_the_same_edges_and_candidates_as_a_gat(inputs_dir, checkpoint, tmp_path):
    """The candidates come from the seed, not from the scores, so two models' rank files line up edge for edge."""
    main(["--inputs-dir", str(inputs_dir), "--output-dir", str(tmp_path / "kge"), "--model", "distmult", "--dim", "8", "--epochs", "1",
          "--batch-size", "64", "--eval-triples", "20", "--eval-candidates", "10", "--device", "cpu"])
    kge_checkpoint = next((tmp_path / "kge").glob("checkpoint_epoch_*.pt"))
    files = {}
    for name, path in (("kge", kge_checkpoint), ("gat", checkpoint)):
        result = evaluate_checkpoint(inputs_dir, path, "test", torch.device("cpu"), num_candidates=10, seed=0, limit=None, ranks_output=tmp_path / f"{name}.npz")
        assert 0 < result["mrr"] <= 1
        files[name] = np.load(tmp_path / f"{name}.npz")
    for key in ("src", "rel", "dst", "rivals"):
        assert np.array_equal(files["kge"][key], files["gat"][key]), key
    assert not np.array_equal(files["kge"]["ranks"], files["gat"]["ranks"])


def test_free_vectors_use_the_gats_scorer_and_every_weight_is_trained(inputs_dir, tmp_path):
    from cleangat.kge import FreeVectorScorer, optimizers
    from cleangat.model import GATLinkPredictor, ModelConfig

    model = build_kge("mlp", 30, 4, 256, 9.0)
    assert isinstance(model, FreeVectorScorer)
    gat = GATLinkPredictor(ModelConfig(in_dim=8, num_relations=4, layers=0))
    assert [tuple(p.shape) for p in model.scorer.parameters()] == [tuple(p.shape) for p in gat.scorer.parameters()]
    assert model.rel_emb.weight.shape == gat.rel_emb.weight.shape
    both = optimizers(model, 0.01)
    assert [type(o).__name__ for o in both] == ["SparseAdam", "Adam"]
    assert sum(len(group["params"]) for o in both for group in o.param_groups) == len(list(model.parameters()))
    assert [type(o).__name__ for o in optimizers(build_kge("distmult", 30, 4, 8, 9.0), 0.01)] == ["SparseAdam"]

    output = tmp_path / "run"
    before = build_kge("mlp", 60, 4, 8, 9.0)
    torch.manual_seed(0)
    train_kge(_config(inputs_dir, output, model="mlp", epochs=3, learning_rate=0.05))
    saved = torch.load(next(output.glob("checkpoint_epoch_*.pt")), weights_only=False)
    torch.manual_seed(0)
    start = build_kge(**saved["model_config"]).state_dict()
    assert all(not torch.equal(start[name], value) for name, value in saved["model_state"].items()), "a weight was never updated"


def test_the_start_of_the_node_vectors_can_be_set_and_is_each_models_own_by_default():
    torch.manual_seed(0)
    spread = lambda model, **kw: float(build_kge(model, 2000, 3, 16, 9.0, **kw).node_emb.weight.std())
    assert spread("distmult") < 0.05 < 0.9 < spread("mlp")
    assert spread("distmult", node_init="normal") > 0.9 and spread("mlp", node_init="xavier") < 0.05
    rotate = build_kge("rotate", 2000, 3, 16, 9.0, node_init="normal")
    assert float(rotate.node_emb.weight.std()) > 0.9 and float(rotate.node_emb_im.weight.std()) > 0.9
    with pytest.raises(ValueError, match="Unknown node_init"):
        build_kge("distmult", 10, 3, 4, 9.0, node_init="zeros")


def test_a_chosen_start_is_saved_with_the_checkpoint_and_one_from_before_the_option_still_loads(inputs_dir, tmp_path):
    train_kge(_config(inputs_dir, tmp_path / "run", model="distmult", node_init="normal", epochs=1))
    saved = torch.load(next((tmp_path / "run").glob("*.pt")), weights_only=False)
    assert saved["model_config"]["node_init"] == "normal" and json.loads((tmp_path / "run" / "config.json").read_text())["node_init"] == "normal"
    del saved["model_config"]["node_init"]
    assert load_kge(saved, torch.device("cpu")).node_emb.weight.shape[1] == 8
