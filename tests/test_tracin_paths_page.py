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


def test_path_shapes_tell_a_passed_on_edge_from_a_shared_one():
    r = 3
    assert page.path_shape(r, 2 * 5, 2 * r + 1) == "passed along"  # S -5-> x, x -r-> O
    assert page.path_shape(r, 2 * r, 2 * 5) == "passed along"  # S -r-> x, O -5-> x
    assert page.path_shape(r, 2 * r + 1, 2 * r + 1) == "passed along"
    assert page.path_shape(r, 2 * 5, 2 * 5) == "same kind of edge"
    assert page.path_shape(r, 2 * 5, 2 * 5 + 1) == "other"


def test_shapes_count_only_paths_within_the_prediction_s_own_top():
    listed = [{"index": 0, "group": "none", "r": 3, "paths": [[7, 0, 1, 10, 7], [8, 1, 1, 10, 10]]}, {"index": 1, "group": "none", "r": 3, "paths": [[7, 0, 4, 10, 7]]}]
    found = page.shapes(listed, [{"k": 2}, {"k": 2}])["none"]
    assert found["n"] == 2 and found["returned"] == 1 and found["passed along"] == 1


def test_page_writes_its_summary_and_every_figure(inputs_dir, tmp_path):
    from cleangat.tracin_paths import GROUPS

    data, figures = tmp_path / "data", tmp_path / "figures"
    for folder in (data / "measure", data / "removal", figures):
        folder.mkdir(parents=True)
    rows = [_row(0.01 * i) | {"other_objects": {"two_step": 0.1}, "r": 0} for i in range(8)]
    for shard in range(2):
        (data / f"measure/measure-{shard}.json").write_text(json.dumps(rows[shard::2]))
    (data / "samples.json").write_text(json.dumps({"group": {g: [i, i + 4] for i, g in enumerate(GROUPS)}, "matched": {"middle": [[0, 1], [2, 3]], "high": [[4, 5], [6, 7]]}}))
    (data / "top_edges.json").write_text(json.dumps([{"index": i, "group": g, "r": 3, "paths": [[7, 0, 1, 10, 7]]} for i, g in enumerate(GROUPS)]))
    plan = [{"index": i, "group": g, "neighbours_cut": 2, "edges_cut": {"path10": 4}, "edges_s": 10, "edges_o": 10} for i, g in enumerate(GROUPS)]
    (data / "removal/plan.json").write_text(json.dumps(plan))
    for arm in ("full", *ARMS):
        for s in (1, 2, 3):
            np.savez(data / f"removal/ranks-{arm}-{s}.npz", index=np.arange(4), ranks=np.ones((4, 2)), score=np.zeros(4))
    page.main(["--data-dir", str(data), "--inputs-dir", str(inputs_dir), "--shards", "2", "--figures-dir", str(figures)])
    assert set(json.loads((data / "summary.json").read_text())) == {"groups", "groups_with_path", "groups_connected", "matched", "by_relation", "shapes", "retraining"}
    assert len(list(figures.glob("*.png"))) == 4


def test_by_relation_keeps_only_relations_with_enough_pairs():
    rows = [_row(0.05) | {"r": 0}, _row(0.0) | {"r": 0}, _row(0.05) | {"r": 1}, _row(0.05) | {"r": 1}]
    found = page.by_relation(rows, {"high": [[0, 0, 2], [1, 1, 3]]}, ["a", "b"], least=2)["high"]
    assert len(found) == 1 and found[0]["relation"] == "a" and found[0]["under_returned"] == 1 and found[0]["other_returned"] == 0
