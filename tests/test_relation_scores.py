import json

import numpy as np
import pytest

from cleangat import relation_scores
from cleangat.evaluate import relation_mean, supported_relations
from cleangat.graph_data import Triples


def test_supported_relations_scale_counts_to_the_sample():
    counts = np.array([1000, 100, 19, 0])
    assert supported_relations(counts).tolist() == [0, 1]
    assert supported_relations(counts, sample_size=220).tolist() == [0]  # 100 of 1119 edges is under 20 in a sample of 220
    assert supported_relations(counts, sample_size=10_000).tolist() == [0, 1]  # a sample larger than the split is the split


def test_relation_mean_counts_each_relation_once_and_refuses_gaps():
    assert relation_mean({0: 1.0, 1: 0.0, 2: 0.5}, np.array([0, 1])) == 0.5
    assert relation_mean({0: 1.0}, np.array([], dtype=int)) is None
    with pytest.raises(ValueError, match="No value for relations"):
        relation_mean({0: 1.0}, np.array([0, 3]))


def _row(epoch, per_relation, mrr):
    return {"epoch": epoch, "loss": 0.3, "valid": {"mrr": mrr, "num_triples": 100, "per_relation_mrr": per_relation,
                                                  "per_relation_effective_candidates": {k: 900.0 for k in per_relation}}}


def test_epoch_scores_separate_the_four_averages():
    counts = np.array([800, 100, 100, 1])
    row = _row(1, {"0": 1.0, "1": 0.2, "2": 0.4, "3": 0.9}, 0.86)
    scores = relation_scores.epoch_scores(row, counts, supported=np.array([0, 1, 2]), lipid=np.array([0]))
    assert scores["edge_reconstructed"] == pytest.approx((800 + 20 + 40 + 0.9) / 1001)
    assert scores["edge_without_lipid"] == pytest.approx((20 + 40 + 0.9) / 201)
    assert scores["relation"] == pytest.approx((1.0 + 0.2 + 0.4) / 3)  # the unsupported relation is left out
    assert scores["relation_without_lipid"] == pytest.approx(0.3)
    assert scores["below_low"] == 0 and scores["median"] == pytest.approx(0.4)


def test_epoch_scores_refuse_a_supported_relation_with_no_mrr():
    with pytest.raises(ValueError, match="No MRR"):
        relation_scores.epoch_scores(_row(1, {"0": 1.0}, 1.0), np.array([50, 50]), np.array([0, 1]), np.array([0]))


def test_twin_overlap_is_one_for_an_identical_stand_in_and_zero_without_one():
    # Nodes 0 and 1 have the same neighbours 2 and 3 under relation 0; node 0 also reaches 4 in training.
    train = Triples(np.array([0, 0, 1, 1, 0, 5]), np.array([0, 0, 0, 0, 0, 1]), np.array([2, 3, 2, 3, 4, 6]))
    held_out = Triples(np.array([1, 5]), np.array([0, 1]), np.array([4, 2]))
    overlaps = relation_scores.twin_overlaps(train, held_out, num_nodes=7, rng=np.random.default_rng(0))
    assert overlaps[0] == pytest.approx(2 / 3)  # node 0 has the edge to 4 and shares 2 of 3 neighbours with node 1
    assert overlaps[1] == 0.0  # nothing else has an edge of relation 1 to node 2 or from node 5


def test_compute_and_page_from_logged_runs(inputs_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(relation_scores, "LIPID_RELATIONS", ("treats",))
    monkeypatch.setattr(relation_scores, "supported_relations", lambda counts, sample_size: np.flatnonzero(counts > 0))
    rng = np.random.default_rng(0)
    for run in relation_scores.RUNS:
        (tmp_path / run).mkdir()
        rows = [_row(epoch, {str(r): float(v) for r, v in enumerate(rng.random(4))}, 0.0) for epoch in range(1, 21)]
        valid = np.bincount(np.load(inputs_dir / "edges.npz")["edge_type"][np.load(inputs_dir / "edges.npz")["split"] == 1], minlength=4)
        for row in rows:  # log the edge average the per-relation values imply
            row["valid"]["mrr"] = float(sum(row["valid"]["per_relation_mrr"][str(r)] * valid[r] for r in range(4)) / valid.sum())
        (tmp_path / run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = json.loads(json.dumps(relation_scores.compute(inputs_dir, tmp_path, twin_edges=10)))
    assert set(result["runs"]) == set(relation_scores.RUNS) and len(result["relations"]) == 4
    assert [r["lipid"] for r in result["relations"]] == [False, True, False, False]
    text = relation_scores.page(result)
    for run in relation_scores.RUNS.values():
        assert f"| {run['model']} | {run['seed']} | {run['text']} |" in text
    assert "treats (lipid)" in text and "| 20 |" in text
    relation_scores.figure_epochs(result, tmp_path / "epochs.png")
    relation_scores.figure_spread(result, tmp_path / "spread.png")
    assert (tmp_path / "epochs.png").stat().st_size and (tmp_path / "spread.png").stat().st_size


def test_compute_refuses_logs_the_split_does_not_reproduce(inputs_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(relation_scores, "LIPID_RELATIONS", ("treats",))
    for run in relation_scores.RUNS:
        (tmp_path / run).mkdir()
        (tmp_path / run / "metrics.jsonl").write_text(json.dumps(_row(1, {str(r): 0.5 for r in range(4)}, 0.9)) + "\n")
    with pytest.raises(ValueError, match="reproduce the logged MRR"):
        relation_scores.compute(inputs_dir, tmp_path)
