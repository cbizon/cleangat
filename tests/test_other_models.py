import json

import numpy as np
import pytest
import torch

from cleangat.evaluate import best_checkpoint, evaluate_checkpoint
from cleangat.graph_data import load_inputs
from cleangat.kge import KGEConfig, train_kge
from cleangat.other_models import chosen_run, compute, measures
from cleangat.train import TrainConfig, train


def test_measures_average_over_edges_and_over_relations():
    # relation 0: two edges ranked (1, 1) and (1, 4); relation 1: one edge ranked (10, 20)
    ranks = np.array([[1.0, 1.0], [1.0, 4.0], [10.0, 20.0]])
    result = measures(ranks, np.array([0, 0, 1]), min_triples=1)
    assert result["edges"] == 3 and result["relations"] == 2
    assert result["edge"]["mrr"] == pytest.approx((1 + 1 + 1 + 0.25 + 0.1 + 0.05) / 6)
    assert result["relation"]["mrr"] == pytest.approx(((1 + 1 + 1 + 0.25) / 4 + (0.1 + 0.05) / 2) / 2)
    assert result["edge"]["hits_at_1"] == pytest.approx(3 / 6) and result["relation"]["hits_at_1"] == pytest.approx((3 / 4 + 0) / 2)
    assert result["edge"]["hits_at_10"] == pytest.approx(5 / 6) and result["relation"]["hits_at_10"] == pytest.approx((1 + 0.5) / 2)
    assert result["per_relation_mrr"] == {"0": pytest.approx(0.8125), "1": pytest.approx(0.075)}


def test_a_relation_with_too_few_edges_stays_out_of_the_relation_average():
    ranks = np.array([[1.0, 1.0], [1.0, 1.0], [10.0, 10.0]])
    result = measures(ranks, np.array([0, 0, 1]), min_triples=2)
    assert result["relations"] == 1 and result["relation"]["mrr"] == 1.0 and list(result["per_relation_mrr"]) == ["0"]
    assert result["edge"]["mrr"] == pytest.approx(0.7)
    empty = measures(np.zeros((0, 2)), np.zeros(0, dtype=np.int64))
    assert empty["edges"] == 0 and empty["edge"]["mrr"] is None and empty["relation"]["mrr"] is None


def test_of_several_runs_the_one_with_the_best_validation_is_chosen(tmp_path):
    for run, values in (("a", [0.1, 0.4, 0.3]), ("b", [0.2, 0.35])):
        (tmp_path / run).mkdir()
        (tmp_path / run / "metrics.jsonl").write_text("".join(
            json.dumps({"epoch": i + 1, "seconds": 10.0 * (i + 1), "valid": {"mrr": v}}) + "\n" for i, v in enumerate(values)))
    run, tried = chosen_run(tmp_path, ["a", "b"])
    assert run == "a"
    assert tried["a"] == {"epoch": 2, "epochs": 3, "valid_mrr": 0.4, "seconds_per_epoch": 20.0}
    assert tried["b"]["epoch"] == 2 and tried["b"]["epochs"] == 2
    assert chosen_run(tmp_path, ["b"])[0] == "b"


@pytest.fixture
def runs(tmp_path):
    """A GAT and two DistMult runs on a synthetic graph large enough to have held-out edges in every relation, each ranked on the test edges."""
    from tests.conftest import write_inputs

    inputs_dir = write_inputs(tmp_path / "inputs", num_nodes=80, num_relations=3, num_edges=2500)
    names = json.loads((inputs_dir / "edge_types.json").read_text())
    names[0]["name"] = "has_participant"  # one of the lipid relations
    (inputs_dir / "edge_types.json").write_text(json.dumps(names + [{"name": "affects:abundance"}, {"name": "affects:transport:increased"}]))
    runs_dir = tmp_path / "runs"
    train(TrainConfig(inputs_dir=inputs_dir, output_dir=runs_dir / "gat", epochs=2, batch_size=64, hidden=8, heads=2, layers=1, fanouts=[3],
                      eval_triples=200, eval_candidates=10, max_block_edges=200, device="cpu"))
    for run, rate in (("dm_lr0.001", 0.001), ("dm_lr0.05", 0.05)):
        train_kge(KGEConfig(inputs_dir=inputs_dir, output_dir=runs_dir / run, model="distmult", dim=8, epochs=2, batch_size=64, learning_rate=rate,
                            eval_triples=200, eval_candidates=10, device="cpu"))
    for run in ("gat", "dm_lr0.001", "dm_lr0.05"):
        checkpoint = best_checkpoint(runs_dir / run)
        result = evaluate_checkpoint(inputs_dir, checkpoint, "test", torch.device("cpu"), num_candidates=10, seed=0, limit=None, ranks_output=runs_dir / run / "test_ranks.npz")
        (runs_dir / run / "test_ranks.json").write_text(json.dumps(result))
    models = {"residual_layernorm": {"title": "GAT", "runs": ["gat"], "ranks": "{split}_ranks"},
              "distmult": {"title": "DistMult", "runs": ["dm_lr0.001", "dm_lr0.05"], "ranks": "{split}_ranks"}}
    return inputs_dir, runs_dir, models


def test_compute_reads_every_model_the_same_way(runs):
    inputs_dir, runs_dir, models = runs
    result = compute(inputs_dir, runs_dir, "test", models=models, sample=150, twin_edges=50)
    test = load_inputs(inputs_dir).triples["test"]
    assert result["edges"] == len(test) and result["sampled"] == 150 and set(result["models"]) == set(models)
    assert set(result["tuning"]["distmult"]) == {"dm_lr0.001", "dm_lr0.05"} and set(result["tuning"]["residual_layernorm"]) == {"gat"}
    assert result["models"]["distmult"]["run"] == max(result["tuning"]["distmult"], key=lambda run: result["tuning"]["distmult"][run]["valid_mrr"])
    assert result["train_edges"] == len(load_inputs(inputs_dir).triples["train"]) and result["nodes"] == 80
    assert 0 < result["lipid_share"] < 1
    for key in models:
        model = result["models"][key]
        assert model["epoch"] >= 1 and model["all"]["edges"] == len(test)
        assert model["without_lipid"]["edges"] == int((test.rel != 0).sum())
        assert 0 < model["all"]["edge"]["mrr"] <= 1 and model["all"]["edge"]["hits_at_1"] <= model["all"]["edge"]["hits_at_10"]
        assert set(model["correlation"]) == {"twins", "size", "twins_without_lipid", "size_without_lipid"}
        assert len(model["curve"]) == 10 and sum(b["edges"] for b in model["curve"]) == 150
        groups = model["groups"]
        assert groups["twin"]["edges"] + groups["no_twin"]["edges"] == 150 and groups["no_stand_in"]["edges"] <= groups["no_twin"]["edges"]
        assert groups["no_twin_without_lipid"]["edges"] <= groups["no_twin"]["edges"]
    assert result["models"]["residual_layernorm"]["agreement_with_reference"]["all"] == pytest.approx(1.0)
    assert -1 <= result["models"]["distmult"]["agreement_with_reference"]["no_twin"] <= 1
    assert [r["name"] for r in result["relations"]][0] == "has_participant" and result["relations"][0]["lipid"]
    for relation in result["relations"]:
        assert set(relation["mrr"]) == set(models) and 0 <= relation["twin_share"] <= 1 and relation["held_out_edges"] >= 20
    json.dumps(result)


def test_compute_refuses_rank_files_that_are_not_on_the_same_edges_and_candidates(runs):
    inputs_dir, runs_dir, models = runs
    path = runs_dir / "dm_lr0.05" / "test_ranks.npz"
    saved = dict(np.load(path))
    for run in ("dm_lr0.001", "dm_lr0.05"):
        np.savez(runs_dir / run / "test_ranks.npz", **(saved | {"rivals": saved["rivals"] - 1}))
    with pytest.raises(ValueError, match="rivals differs"):
        compute(inputs_dir, runs_dir, "test", models=models, sample=50, twin_edges=20)
    for run in ("dm_lr0.001", "dm_lr0.05"):
        np.savez(runs_dir / run / "test_ranks.npz", **{k: v[:-1] for k, v in saved.items()})
    with pytest.raises(ValueError, match="src differs"):
        compute(inputs_dir, runs_dir, "test", models=models, sample=50, twin_edges=20)


def test_compute_refuses_ranks_from_an_epoch_that_is_not_the_runs_best(runs):
    inputs_dir, runs_dir, models = runs
    path = runs_dir / "gat" / "test_ranks.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"epoch": 99}))
    with pytest.raises(ValueError, match="ranked at epoch 99"):
        compute(inputs_dir, runs_dir, "test", models=models, sample=50, twin_edges=20)


def test_the_page_has_a_row_for_every_model_in_every_table_and_both_figures(runs, tmp_path):
    from cleangat.other_models import MODELS, main

    inputs_dir, runs_dir, models = runs
    result = compute(inputs_dir, runs_dir, "test", models=models, sample=150, twin_edges=50)
    results_dir, docs_dir = tmp_path / "results", tmp_path / "docs"
    (docs_dir / "figures").mkdir(parents=True)
    results_dir.mkdir()
    for split in ("test", "valid"):
        (results_dir / f"{split}.json").write_text(json.dumps(result | {"split": split}))
    main(["page", "--results-dir", str(results_dir), "--docs-dir", str(docs_dir)])
    text = (docs_dir / "other-models.md").read_text()
    assert (docs_dir / "figures" / "other-models-overlap.png").stat().st_size > 0 and (docs_dir / "figures" / "other-models-relations.png").stat().st_size > 0
    tables = [block for block in text.split("\n\n") if block.lstrip().startswith("|")]
    assert len(tables) >= 10
    headline = tables[0].splitlines()
    assert headline[0].startswith("| Model | Node inputs | Reads neighbours | MRR, edges | MRR, relations |") and len(headline) == 2 + len(models)
    for key in models:
        assert sum(MODELS[key]["title"] in table for table in tables) >= 8, key
        assert f"{result['models'][key]['all']['edge']['mrr']:.3f}" in headline[2 + list(models).index(key)]
    assert "| DistMult | 0.001 |" in text and "| DistMult | 0.05 |" in text, "both learning rates tried are shown"
    assert "has_participant (lipid)" in text
