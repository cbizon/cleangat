import csv
import gzip
import json

import numpy as np
import pytest

from cleangat import middle_edge_page as page
from cleangat import middle_edge_saved as ms

HEADER = ["TestHead", "TestHead_label", "TestRel", "TestRel_label", "TestTail", "TestTail_label", "TrainHead", "TrainHead_label", "TrainRel",
          "TrainRel_label", "TrainTail", "TrainTail_label", "TracInScore"]


def _write_saved(path, rows, test=("N:0", "biolink:treats", "N:1")):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for head, rel, tail, score in rows:
            writer.writerow([test[0], "drug", "predicate:1", test[1], test[2], "disease", head, f"label {head}", "predicate:9", rel, tail, f"label {tail}", score])
    return path


def _rows():
    """S = N:0, O = N:1. Head side far nodes N:2..N:13 and a new node X:1; tail side N:20..N:33; one unrelated middle edge N:2 - N:20."""
    rows = [("N:0", "biolink:causes", f"N:{i}", 1.0 - i / 100) for i in range(2, 14)]
    rows += [("N:0", "biolink:causes", "X:1", 0.5)]
    rows += [(f"N:{i}", "biolink:treats", "N:1", 1.0 - i / 100) for i in range(20, 34)]
    rows += [("N:2", "biolink:affects", "N:20", 0.02), ("X:40", "biolink:affects", "X:41", 0.01), ("X:42", "biolink:affects", "X:43", 0.015)]
    rows += [("N:2", "biolink:affects", "N:20", 0.0199999)]  # a repeat with a slightly different score
    return rows


def test_load_saved_merges_repeated_edges_and_strips_predicates(tmp_path):
    saved = ms.load_saved(_write_saved(tmp_path / "a.csv", _rows()))
    assert saved.rows == len(_rows()) and len(saved.score) == len(_rows()) - 1
    assert saved.relation == "treats" and set(saved.predicate) == {"causes", "treats", "affects"}
    i = np.flatnonzero((saved.head == "N:2") & (saved.tail == "N:20"))[0]
    assert saved.score[i] == 0.02 and saved.labels["X:1"] == "label X:1"
    assert ms.base_predicate("affects:abundance") == "affects" and ms.base_predicate("biolink:treats") == "treats"


def test_load_saved_refuses_empty_and_mixed_files(tmp_path):
    with pytest.raises(ValueError, match="no rows"):
        ms.load_saved(_write_saved(tmp_path / "e.csv", []))
    path = _write_saved(tmp_path / "m.csv", _rows())
    with open(path, "a", newline="") as handle:
        csv.writer(handle).writerow(["N:5", "x", "predicate:1", "biolink:treats", "N:1", "y", "N:2", "a", "p", "biolink:causes", "N:3", "b", 0.1])
    with pytest.raises(ValueError, match="more than one"):
        ms.load_saved(path)


def test_stand_in_appends_new_nodes_and_file_edges(inputs_dir, tmp_path):
    saved = ms.load_saved(_write_saved(tmp_path / "a.csv", _rows()))
    graph = ms.stand_in(inputs_dir, [saved])
    assert graph.graph_nodes == 60 and graph.index["X:1"] >= 60 and graph.names[graph.index["X:1"]] == "label X:1"
    assert len(graph.src) == graph.graph_edges + len(saved.score)
    assert "affects" in graph.predicates and "interacts_with" in graph.predicates


def test_dump_pairs_and_coverage(inputs_dir, tmp_path):
    saved = ms.load_saved(_write_saved(tmp_path / "a.csv", _rows()))
    dump = tmp_path / "dump.tsv.gz"
    with gzip.open(dump, "wt") as handle:
        handle.write("N:0\tcauses\tN:2\nN:20\tfoo\tN:2\nZ:9\tbar\tN:2\n")
    found = ms.dump_pairs(dump, set(saved.head) | set(saved.tail))
    assert found == {("N:0", "N:2"), ("N:2", "N:20")}
    graph = ms.stand_in(inputs_dir, [saved])
    cov = ms.coverage(saved, graph, found)
    assert cov["edges_in_dump"] == pytest.approx(2 / len(saved.score))
    assert 0 < cov["nodes_in_graph"] < 1 and 0 <= cov["edges_in_graph"] <= 1


def test_compute_and_page_end_to_end(inputs_dir, tmp_path):
    files = [_write_saved(tmp_path / f"{n}.csv", _rows()) for n in ("a", "b")]
    result = ms.compute(files, inputs_dir, None)
    assert len(result["predictions"]) == 2
    assert result["shared_edges"][0]["shared"] == len(_rows()) - 1 and result["shared_edges"][0]["pearson"] == pytest.approx(1.0)
    p = result["predictions"][0]
    assert p["scored_head_far"] == 13 and p["scored_tail_far"] == 14
    assert "edges_in_dump" not in p["coverage"]
    u = p["unrelated"]
    assert u["kinds"]["unrelated"]["edges"] == 3 and u["unrelated_middle"] == 1
    assert u["middle_auc"] == pytest.approx(1.0) and u["middle_share_by_decile"] == []
    assert any(path["x_id"] == "N:2" and path["y_id"] == "N:20" and path["kind"] == "linked" for path in p["paths"])
    assert "5" in p["all"]["joins"]

    # the page reads held-out results of the same shape
    heldout = {"ks": [5, 50], "hubs": 0, "hub_degree": 1000, "predictions": [], "full": [], "relation_names": ["r0", "r1", "r2"]}
    for treats in (True, False):
        entry = json.loads(json.dumps(p))
        entry["treats_like"] = treats
        heldout["predictions"].append(entry)
    one = {"head": {"max": 1.0, "max_abs": 1.0}, "tail": {"max": 2.0, "max_abs": 2.0}, "unrelated": {"edges": 10, "nonzero": 3, "max": 0.5, "max_abs": 0.5},
           "middle": {"auc_vs_other_unrelated": 0.5}, "top1000_kinds": [1, 1, 0, 3], "top1000_middle": 1}
    heldout["full"] = [{v: one for v in page.FULL_VERSIONS}]
    summary = page.summarise(heldout, result)
    entry = summary["joins"]["all|treats-like|5"]
    assert entry["n"] == 1 and entry["top_minus_random"]["mean"] == pytest.approx(entry["top"]["mean"] - entry["random"]["mean"])
    assert summary["joins"]["all|treats-like|50"] is None
    assert summary["full"]["true_edges_only"]["unrelated_max_over_end_max"] == [0.25]
    hj, sj = tmp_path / "h.json", tmp_path / "s.json"
    hj.write_text(json.dumps(heldout))
    sj.write_text(json.dumps(result))
    page.main(["--heldout", str(hj), "--saved", str(sj), "--summary", str(tmp_path / "sum.json"), "--figures", str(tmp_path / "fig")])
    assert sorted(f.name for f in (tmp_path / "fig").iterdir()) == ["middle-edge-joins.png", "middle-edge-saved.png",
                                                                    "middle-edge-unrelated.png"]
    # the comparison across runs: a run with treats-like edges is split in two; one without is a single group
    other = json.loads(json.dumps(heldout))
    for entry in other["predictions"]:
        entry["treats_like"] = False
    oj = tmp_path / "o.json"
    oj.write_text(json.dumps(other))
    page.main(["--heldout", str(hj), "--saved", str(sj), "--summary", str(tmp_path / "sum.json"), "--figures", str(tmp_path / "fig"),
               "--run", f"one={hj}", "--run", f"two={oj}"])
    compared = json.loads((tmp_path / "sum.json").read_text())["comparison"]["5"]
    table = page.joining_relations_table({"relation_names": ["r0", "r1"], "predictions": [
        {"treats_like": True, "all": {"joins": {"5": {"relations": {"top": {"1": 3}, "random": {"0": 0.5}, "relation": {}, "degree": {"1": 1.5}}}}}},
        {"treats_like": False, "all": {"joins": {"5": {"relations": {"top": {"0": 9}, "random": {}, "relation": {}, "degree": {}}}}}}]}, "5", True)
    assert table["rows"][0] == {"name": "r1", "top": 3, "random": 0.0, "relation": 0.0, "degree": 1.5}
    assert table["total"] == {"top": 3, "random": 0.5, "relation": 0, "degree": 1.5}
    assert [(c["run"], c["group"]) for c in compared] == [("one", "treats-like"), ("one", "other relations"), ("two", "all edges")]
    assert compared[2]["head_to_o"]["n"] == 2 and "stand_in" in compared[2]["tail_to_s"]
    assert (tmp_path / "fig" / "middle-edge-graphs.png").exists()
    page.main(["--heldout", str(hj), "--saved", str(sj), "--summary", str(tmp_path / "sum.json"), "--figures", str(tmp_path / "fig"),
               "--unfiltered", f"two={oj}"])
    pooled = json.loads((tmp_path / "sum.json").read_text())["unfiltered"]["two"]["5"]
    assert pooled["n"] == 2 and pooled["top_minus_degree"]["mean"] == pytest.approx(pooled["top"]["mean"] - pooled["degree"]["mean"])
    ms.main([str(files[0]), "--inputs-dir", str(inputs_dir), "--output", str(tmp_path / "o.json")])
    assert json.loads((tmp_path / "o.json").read_text())["predictions"][0]["name"] == "a"


def test_bootstrap_mean_brackets_the_mean():
    out = page.bootstrap_mean(np.array([1.0, 2.0, 3.0, 4.0]), np.random.default_rng(0))
    assert out["low"] <= out["mean"] == 2.5 <= out["high"] and out["n"] == 4
    assert page.bootstrap_mean(np.array([]), np.random.default_rng(0))["mean"] is None
