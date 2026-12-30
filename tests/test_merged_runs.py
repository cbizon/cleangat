import json

import numpy as np
import pytest

from cleangat import merged_runs, relations
from cleangat.runs import LAYERS


def test_untouched_nodes_are_those_in_a_set_of_one():
    original, merged = merged_runs.untouched_nodes(np.array([0, 0, 1, 2, 2, 2, 3]))
    assert original.tolist() == [False, False, True, False, False, False, True]
    assert merged.tolist() == [False, True, False, True]


def test_split_mrr_separates_triples_by_whether_an_end_merged():
    alone = np.array([True, True, False, True])
    reciprocal = np.array([1.0, 0.5, 0.2, 0.2, 0.1, 0.3])  # two queries per triple
    out = merged_runs.split_mrr(reciprocal, np.array([0, 0, 2]), np.array([5, 7, 5]), np.array([1, 2, 3]), alone)
    assert out["triples"] == 3 and out["untouched_triples"] == 1
    assert out["mrr"] == pytest.approx(np.mean(reciprocal)) and out["untouched_mrr"] == pytest.approx(0.75) and out["touched_mrr"] == pytest.approx(0.2)
    assert out["per_relation"]["5"] == {"mrr": pytest.approx(0.475), "queries": 4, "untouched_mrr": pytest.approx(0.75), "untouched_queries": 2}
    assert out["per_relation"]["7"]["untouched_mrr"] is None and out["per_relation"]["7"]["untouched_queries"] == 0


def test_best_epoch_reads_both_ways_a_metrics_file_names_the_score(tmp_path):
    nested = tmp_path / "nested.jsonl"
    nested.write_text("\n".join(json.dumps({"epoch": e, "valid": {"mrr": m}}) for e, m in ((1, 0.2), (2, 0.4), (3, 0.3))) + "\n")
    assert merged_runs.best_epoch(nested) == {"epoch": 2, "valid_mrr": 0.4, "epochs": 3}
    flat = tmp_path / "flat.jsonl"
    flat.write_text(json.dumps({"epoch": 1, "valid_mrr": 0.1}) + "\n" + json.dumps({"epoch": 2}) + "\n")
    assert merged_runs.best_epoch(flat) == {"epoch": 1, "valid_mrr": 0.1, "epochs": 2}
    empty = tmp_path / "empty.jsonl"
    empty.write_text(json.dumps({"epoch": 1}) + "\n")
    with pytest.raises(ValueError, match="no validation scores"):
        merged_runs.best_epoch(empty)


def _score(mrr):
    relation = {"mrr": mrr, "queries": 100, "untouched_mrr": mrr + 0.1, "untouched_queries": 10}
    return {"mrr": mrr, "triples": 200, "untouched_mrr": mrr - 0.05, "untouched_triples": 150, "touched_mrr": None,
            "per_relation": {"0": relation, "1": {**relation, "queries": 4}}, "training": {"epoch": 5, "valid_mrr": mrr + 0.01, "epochs": 20}}


def _relations(share):
    cell = {"units_by_variance": 200.0, "labels": {"relation": {"units_per_group": 100.0, "groups_per_unit": 15.0}}}
    return {"removals": {"principal 1 to 4": {"variance_share": share, "mrr_delta": -0.1}, "before": {"variance_share": 0.7, "mrr_delta": -0.2}},
            "groups": {"relation": ["treats", "causes"]},
            "single_units": {basis: [cell, {**cell, "units_by_variance": 220.0}] if basis == "random basis" else [cell] for basis in relations.BASES}}


def test_page_sets_the_two_graphs_side_by_side():
    end = {"type": "Gene", "type_share": 0.5, "source": "NCBIGene", "source_share": 0.5, "examples": ["a", "b|c", "d"]}
    layer = {"effective_directions": 20.0, "top_share": 0.6, "type_r2": 0.2, "type_and_text_r2": 0.5, "leading": [{"share": 0.1, "high": end, "low": end}]}
    models = list(merged_runs.MERGED)
    result = {"scores": {m: {"original": _score(0.4), "merged": _score(0.3)} for m in models},
              "layers": {f"{m}, {w}": {str(n): layer for n in LAYERS} for m in models for w in ("trained", "untrained")},
              "relations": {m: _relations(0.4) for m in models}}
    original_layers = {f"{m}, {w}": {str(n): {**layer, "effective_directions": 12.0} for n in LAYERS} for m in models for w in ("first seed", "untrained")}
    report = {"nodes": 240, "nodes_before": 317, "relation_edges": [{"name": "treats", "before": 900, "after": 300}, {"name": "causes", "before": 50, "after": 50}]}
    text = merged_runs.page(result, original_layers, {m: _relations(0.6) for m in models}, report)
    assert "| Plain | Original | 5 | 0.410 | 0.400 | 0.350 | n/a | 75% |" in text and "| Plain | Merged | 5 | 0.310 | 0.300 | 0.250 | n/a | 75% |" in text
    assert "| treats | 900 | 300 | 0.40 | 0.30 | n/a | n/a |" in text and "causes" not in text  # too few queries for causes, and for untouched
    assert "| Residual | 2 | Trained | Original | 12 | 60% | 0.20 | 0.50 |" in text and "| Residual | 2 | Trained | Merged | 20 | 60% | 0.20 | 0.50 |" in text
    assert "**Plain, merged graph, layer 3**" in text and "b/c" in text
    assert "| Plain | Original | 1 to 4 | 60% | -0.100 |" in text and "| Plain | Merged | 1 to 4 | 40% | -0.100 |" in text and "| Before |" not in text
    assert "| Residual | Merged | Random basis | 2 | 210 | 100 | 15.0 |" in text
