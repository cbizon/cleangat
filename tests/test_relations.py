import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cleangat import relations, rotate
from cleangat.graph_data import Triples
from cleangat.replace import evaluate_embeddings
from tests.test_replace import CPU, _harness


def test_lean_is_the_top_share_of_the_separate_damage():
    assert relations.lean(3.0, 1.0) == 0.75
    assert relations.lean(-0.1, 2.0) == 0.0  # a removal that helps counts as no damage
    assert math.isnan(relations.lean(0.0, -0.2))


def _rotation_result():
    def removal(loss, mrr):
        return {"per_relation_loss": {"0": loss, "1": loss + 1}, "per_relation_mrr": {"0": mrr}}

    return {"reference": {"mrr": 0.5, "per_relation_loss": {"0": 0.2, "1": 0.3}, "per_relation_mrr": {"0": 0.9}},
            "removals": {"1": {"remove_top": removal(0.8, 0.3), "remove_rest": removal(0.4, 0.8), "remove_all": removal(1.2, 0.1)},
                         "2": {"remove_top": removal(0.2, 0.9), "remove_rest": removal(0.5, 0.6), "remove_all": removal(0.9, 0.2)}}}


def test_removal_rows_give_each_relation_and_layer_its_losses():
    rows = {(r["relation"], r["layer"]): r for r in relations.removal_rows(_rotation_result())}
    assert len(rows) == 4
    first = rows[(0, 1)]
    assert first["loss_without_top"] == pytest.approx(0.6) and first["loss_without_rest"] == pytest.approx(0.2)
    assert first["lean"] == pytest.approx(0.75) and first["mrr_lost_without_top"] == pytest.approx(0.6)
    assert rows[(0, 2)]["lean"] == pytest.approx(0.0)
    assert "mrr" not in rows[(1, 1)]  # a relation with loss edges but no ranking queries


def _saved(harness, tmp_path):
    z = harness.states.z[3]
    np.save(tmp_path / "layer_3.npy", z.T.numpy())
    np.save(tmp_path / "final_embeddings.npy", harness.states.h[-1].numpy())
    return z


@pytest.mark.parametrize("residual,layernorm", [(True, True), (False, False)])
def test_last_layer_rebuilds_the_final_embedding_without_the_gat(residual, layernorm, tmp_path):
    harness = _harness(residual=residual, layernorm=layernorm)
    saved = _saved(harness, tmp_path)
    z, base = relations.last_layer(tmp_path, 3, residual, CPU)
    assert torch.equal(z, saved) and torch.allclose(base + F.elu(z), harness.states.h[-1], atol=1e-12)
    assert torch.allclose(base, harness.states.h[2] if residual else torch.zeros_like(base), atol=1e-12)


def test_last_layer_refuses_files_from_different_passes(tmp_path):
    harness = _harness(residual=False, layernorm=False)
    _saved(harness, tmp_path)
    np.save(tmp_path / "final_embeddings.npy", harness.states.h[-1].numpy() + 1.0)
    with pytest.raises(ValueError, match="not ELU of the last layer"):
        relations.last_layer(tmp_path, 3, False, CPU)


@pytest.mark.parametrize("residual,layernorm", [(True, True), (False, False)])
def test_removing_a_piece_at_the_decoder_matches_the_rotation_tests_removal(residual, layernorm, tmp_path):
    harness = _harness(residual=residual, layernorm=layernorm)
    z, base = relations.last_layer(tmp_path, 3, residual, CPU) if _saved(harness, tmp_path) is not None else None
    axes = rotate.principal_axes(z)
    pieces = {"top": relations.along(z, axes[:2]), "rest": relations.along(z, axes[2:])}
    assert torch.allclose(pieces["top"] + pieces["rest"], z - z.mean(dim=0, keepdim=True), atol=1e-10)  # the pieces add up to the layer
    assert torch.allclose(z - pieces["top"], rotate.without_subspace(z, axes[:2]), atol=1e-12)
    out = relations.subspace_removals(harness.model, z, base, harness.eval_set, harness.reference, pieces)
    through_the_model = harness.run(3, rotate.without_subspace(z, axes[:2]))
    assert out["top"]["loss"] == pytest.approx(through_the_model.loss, abs=1e-10) and out["top"]["mrr"] == pytest.approx(through_the_model.mrr)
    assert out["top"]["variance_share"] + out["rest"]["variance_share"] == pytest.approx(1.0)
    assert out["top"]["variance_share"] > 2 / 8  # the two largest of eight directions hold more than their even share


def test_grouped_change_is_the_paired_mean_and_its_standard_error():
    change = np.array([[0.5, 0.5, 0.0, 1.0, 2.0, 9.0], [1.0, 3.0, 0.0, 0.0, 0.0, 9.0]], dtype=np.float32)
    mean, se = relations.grouped_change(change, np.array([0, 0, 1, 1, 1, -1]), 2)  # the last edge is in no group
    assert mean.tolist() == [[0.5, 1.0], [2.0, 0.0]]
    assert se[0, 0] == 0.0 and se[0, 1] == pytest.approx(np.std([0.0, 1.0, 2.0], ddof=1) / np.sqrt(3))
    assert se[1, 0] == pytest.approx(np.std([1.0, 3.0], ddof=1) / np.sqrt(2))


def test_edge_groups_split_a_relation_by_the_types_at_each_end():
    eval_set = SimpleNamespace(loss_rel=np.array([0, 0, 0, 0, 0, 1, 1]), loss_src=np.array([0, 0, 0, 1, 2, 2, 2]), loss_dst=np.array([2, 2, 3, 3, 0, 0, 1]))
    groups = relations.edge_groups(eval_set, ["treats", "causes"], np.array([0, 0, 1, 1]), ["Drug", "Disease"], minimum=2)
    number, names = groups["relation"]
    assert names == ["treats", "causes"] and number.tolist() == [0, 0, 0, 0, 0, 1, 1]
    number, names = groups["relation and endpoint types"]
    assert names == ["treats: Drug to Disease", "causes: Disease to Drug"]  # treats from a disease to a drug has one edge and is dropped
    assert number.tolist() == [0, 0, 0, 0, -1, 1, 1]
    assert relations.edge_groups(eval_set, ["treats", "causes"], np.array([0, 0, 1, 1]), ["Drug", "Disease"], minimum=5)["relation"][1] == ["treats"]


def test_single_units_agree_with_removing_each_axis_in_full():
    harness = _harness(residual=True, layernorm=True)
    z, base = harness.states.z[3], harness.states.h[2]
    axes = rotate.random_rotation(8, torch.Generator().manual_seed(0), z.dtype)
    change = relations.single_units(harness.model, z, base, harness.eval_set, axes)
    assert change.shape == (8, len(harness.eval_set.loss_rel)) and change.dtype == np.float32
    full = evaluate_embeddings(harness.model, base + F.elu(rotate.without_subspace(z, axes[3:4])), harness.eval_set)
    assert np.allclose(change[3], full.example_loss - harness.reference.example_loss, atol=1e-6)
    present = np.unique(harness.eval_set.loss_rel)
    mean, _ = relations.grouped_change(change, np.searchsorted(present, harness.eval_set.loss_rel), len(present))
    expected = [full.per_relation_loss()[int(r)] - harness.reference.per_relation_loss()[int(r)] for r in present]
    assert np.allclose(mean[3], expected, atol=1e-6)
    assert len(relations.loss_only(harness.eval_set).rank_src) == 0 and len(harness.eval_set.rank_src) > 0


def test_selectivity_tells_one_unit_per_relation_from_every_unit_for_every_relation():
    clean = np.eye(6)[:, :4] + 1e-9  # four relations, each resting on a unit of its own; two units do nothing
    spread = np.ones((6, 4))
    error = np.full((6, 4), 0.01)
    assert relations.effective_count(np.array([[1.0, 1.0, 0.0], [3.0, 0.0, 0.0]])).tolist() == [2.0, 1.0]
    tidy, even = relations.selectivity(clean, error), relations.selectivity(spread, error)
    assert tidy["units_per_group"] == pytest.approx(1.0, abs=1e-6) and even["units_per_group"] == pytest.approx(6.0)
    assert even["groups_per_unit"] == pytest.approx(4.0) and tidy["largest_share"] > 0.99 and even["largest_share"] == pytest.approx(1 / 6)
    assert tidy["clear"] == pytest.approx(4 / 24) and even["clear"] == 1.0


def test_variance_count_is_all_units_when_even_and_one_when_a_single_axis_varies():
    torch.manual_seed(0)
    z = torch.randn(20000, 6, dtype=torch.float64)
    assert relations.variance_count(z, torch.eye(6, dtype=torch.float64)) == pytest.approx(6.0, abs=0.05)
    z[:, 1:] *= 1e-4
    assert relations.variance_count(z, torch.eye(6, dtype=torch.float64)) == pytest.approx(1.0, abs=1e-3)
    mixed = rotate.random_rotation(6, torch.Generator().manual_seed(0), torch.float64)
    assert relations.variance_count(z, mixed) > 1.5  # the same layer looks more even in a basis that mixes the one large unit into all


def test_relation_facts_count_edges_and_name_the_commonest_types():
    train = Triples(np.array([0, 0, 1, 2]), np.array([0, 0, 0, 1]), np.array([2, 3, 3, 0]))
    eval_set = SimpleNamespace(loss_rel=np.array([0, 0, 0, 1]), rank_rel=np.array([0, 0]))
    facts = relations.relation_facts(SimpleNamespace(triples={"train": train}), eval_set, ["treats", "causes"], np.array([0, 0, 1, 1]), ["Drug", "Disease"])
    assert facts[0] == {"name": "treats", "train_edges": 3, "loss_edges": 3, "rank_queries": 4, "subject": "Drug", "object": "Disease"}
    assert facts[1]["subject"] == "Disease" and facts[1]["rank_queries"] == 0


def _last(model):
    removal = {"variance_share": 0.25, "mrr_delta": -0.1, "loss_delta": 0.2, "per_relation_mrr": {"0": 0.4}}
    by_label = {"units_per_group": 30.0, "groups_per_unit": 1.5, "largest_share": 0.1, "clear": 0.2}
    cell = {"units_by_variance": 200.0, "median_overall": 0.0001, "labels": {"relation": by_label, "relation and endpoint types": {**by_label, "units_per_group": 12.0}}}
    return {"model": model, "reference": {"mrr": 0.5, "per_relation_mrr": {"0": 0.9}},
            "relations": {"0": {"name": "treats", "train_edges": 5000, "loss_edges": 900, "rank_queries": 100, "subject": "Drug", "object": "Disease"},
                          "1": {"name": "rare|one", "train_edges": 10, "loss_edges": 5, "rank_queries": 0, "subject": "Gene", "object": "Gene"}},
            "removals": {"principal 1 to 4": removal, "shared": removal},
            "groups": {"relation": ["treats"], "relation and endpoint types": ["treats: Drug to Disease", "treats: Drug to Gene"]},
            "single_units": {"channels": [cell], "principal directions": [cell], "random basis": [cell, cell]}}


def test_page_and_figure(tmp_path):
    rotation = {"plain": _rotation_result(), "residual": _rotation_result()}
    for result in rotation.values():
        result["removals"]["3"] = result["removals"]["2"]
    last = {"plain": _last("plain"), "residual": _last("residual")}
    assert relations.kept_relations(last["plain"]["relations"]) == ["0"]
    text = relations.page(rotation, last)
    assert "| treats | Drug to Disease | 5,000 | 0.90 | 0.20 | 0.60 / 0.00 / 0.00 | 0.20 / 0.30 / 0.30 | 1.00 / 0.70 / 0.70 |" in text
    assert "rare" not in text and "(1 of 2 are kept)" in text
    assert "| Plain | Principal 1 to 4 | 25% | -0.100 | +0.200 |" in text and "| treats | 0.90 | 0.50 | 0.50 |" in text
    assert "| Residual | Random basis, draw 2 | Relation | 1 | 200 | 30 | 1.5 | 10.0% | 20% |" in text
    assert "| Plain | Channels | Relation and endpoint types | 2 | 200 | 12 | 1.5 | 10.0% | 20% |" in text
    import matplotlib

    matplotlib.use("Agg")
    relations.figure_lean(rotation, last["plain"]["relations"], tmp_path / "lean.png")
    assert (tmp_path / "lean.png").stat().st_size > 0
