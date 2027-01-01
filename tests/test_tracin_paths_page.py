import json

import numpy as np
import pytest

from cleangat import tracin_paths_page as page
from cleangat.middle_edge import CONTROLS
from cleangat.tracin_paths import ARMS


def _row(same, linked=0.2, auc=0.7, two_step=3, k=10):
    prefer = {"nodes": 20, "on_path": 3, "auc": auc, "auc_relation": None, "auc_degree": auc, "auc_both": None, "credit_share": 0.3, "node_share": 0.15}
    end = {"edges": 20, "positive": 10, "half": 4, "top_share": 0.2, "credit": 3.0}
    joins = {"top": {"same": same, "linked": linked}} | {kind: {"same": 0.01, "linked": 0.1} for kind in CONTROLS}
    return {"k": k, "two_step": two_step, "degree_s": 20, "degree_o": 50, "other_objects": None, "prefer_s": prefer, "prefer_o": prefer | {"auc": None},
            "diffuse": {"s": end, "o": end | {"half": 8}, "relation": end | {"credit": 4.0}}, "joins": joins if k else None}


def test_flat_counts_paths_and_averages_the_ends_that_have_a_value():
    row = page.flat(_row(0.03))
    assert row["top_paths"] == pytest.approx(3) and row["paths_above_degree"] == pytest.approx(2) and row["returned"] == 1
    assert row["prefer_auc"] == 0.7 and np.isnan(row["prefer_auc_relation"])
    assert row["half"] == 6 and row["half_share"] == pytest.approx(0.3) and row["relation_credit_share"] == pytest.approx(0.4)
    empty = page.flat(_row(0.0, k=0))
    assert empty["measured"] == 0 and np.isnan(empty["returned"]) and np.isnan(empty["top_paths"])


def test_summary_pairs_matched_predictions_and_drops_pairs_with_a_gap():
    rows = [_row(0.05), _row(0.05), _row(0.01), _row(0.01, k=0), _row(0.0, two_step=0)]
    summary = page.summarise(rows, {"group": {"none": [0, 1, 4]}, "matched": {"high": [[0, 1], [2, 3]]}})
    assert summary["groups"]["none"]["two_step_exists"]["mean"] == pytest.approx(2 / 3)
    assert summary["groups_with_path"]["none"]["top_paths"]["mean"] == pytest.approx(5)
    gap = summary["matched"]["high"]["difference"]["top_paths"]
    assert gap["n"] == 1 and gap["mean"] == pytest.approx(4)


def test_measures_come_back_in_the_order_they_were_dealt_to_shards(tmp_path):
    for shard in range(3):
        (tmp_path / f"measure-{shard}.json").write_text(json.dumps([{"i": i} for i in range(shard, 8, 3)]))
    assert [r["i"] for r in page.load_measures(tmp_path, 3)] == list(range(8))


def test_retraining_compares_each_arm_with_the_same_seeds_trained_on_everything(tmp_path):
    plan = [{"index": i, "group": g, "neighbours_cut": 2, "edges_cut": {"path10": 4}, "edges_s": 10, "edges_o": 10} for i, g in enumerate(["none", "low", "middle", "high"])]
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    for arm in ("full", *ARMS):
        for s in (1, 2, 3):
            rank = 2.0 if arm.startswith("path") else 1.0
            np.savez(tmp_path / f"ranks-{arm}-{s}.npz", index=np.arange(4), ranks=np.full((4, 2), rank), score=np.zeros(4))
    found = page.retraining(tmp_path)
    assert found["none"]["arms"]["path1"]["mrr"]["mean"] == -0.5 and found["high"]["arms"]["other1"]["mrr"]["mean"] == 0
    assert found["low"]["gaps"]["path10-random10"]["mrr"]["mean"] == -0.5 and found["low"]["share_cut"] == pytest.approx(0.2)
    np.savez(tmp_path / "ranks-full-1.npz", index=np.arange(4)[::-1], ranks=np.ones((4, 2)), score=np.zeros(4))
    with pytest.raises(ValueError, match="order of the plan"):
        page.retraining(tmp_path)
