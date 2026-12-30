import json

import numpy as np
import pytest

from cleangat.graph_surgery_page import (
    KINDS,
    THINNINGS,
    attention_table,
    candidate_table,
    clone_group_table,
    clone_table,
    doses,
    second_seeds,
    thinned_rows,
    thinned_table,
    write_page,
)
from cleangat.graph_surgery_report import GROUPS, main


def _bins(key_values):
    return [{"low": b / 10, "high": (b + 1) / 10, "edges": 100, **key_values} for b in range(10)]


def _variant(copy, share, gat, lookup):
    group = {"edges": 1000, "gat": gat, "lookup": lookup, "gap": gat - lookup, "gap_se": 0.01}
    return {
        "copy": copy, "share": share, "clones": int(share * 100), "train_edges": int(1000 * (1 + share)), "nodes_with_twin": 0.1 + share / 2,
        "twin_share": 0.07 + share / 2, "median_overlap": 0.2 + share / 2, "no_stand_in": 0.02, "overlap_shares": [0.1] * 10,
        "groups": {name: dict(group) for name in GROUPS} | ({"gained": {"edges": 0}} if copy is None else {}),
        "by_overlap": _bins({"gat": gat, "lookup": lookup, "gap": gat - lookup}),
        "not_gained_by_original_overlap": _bins({"gat": gat, "lookup": lookup, "gap": gat - lookup}),
        "training": {"epochs": 150, "best_epoch": 90, "best_logged_valid_mrr": gat, "best_in_last_tenth": False, "seconds_per_epoch": 40.0},
    }


@pytest.fixture
def clones():
    variants = {"seed0": _variant(None, 0.0, 0.39, 0.26), "seed1": _variant(None, 0.0, 0.38, 0.26)}
    for kind in KINDS:
        for share in (1.0, 0.25):
            variants[f"{kind}_{share}"] = _variant(kind, share, 0.39 + share / 10, 0.26 + (share / 2 if kind == "all" else 0))
    return {"original": "seed0", "variants": variants}


def _scores(mrr, edges=5000):
    return {"mrr": mrr, "ranked_edges": edges, "mrr_without_twin": mrr / 2, "mrr_with_twin": mrr * 1.5,
            "by_overlap": [{"low": b / 10, "high": (b + 1) / 10, "edges": 100 if b < 6 else 10, "mrr": mrr} for b in range(10)]}


def _lookalikes(scores, twin=0.45):
    return {"edges": {"train": 9000, "valid": 500, "test": 500}, "scores": scores,
            "held_out": {"sampled": 500, "with_twin": twin, "median_overlap": 0.4, "with_no_stand_in": 0.02, "by_overlap": [{"low": b / 10, "high": (b + 1) / 10, "edges": 50} for b in range(10)]}}


@pytest.fixture
def originals():
    return {"robokop": _lookalikes({"gat_residual": _scores(0.386), "similarity": _scores(0.374), "gat_residual_random": _scores(0.298)}),
            "fb15k237": _lookalikes({"gat_residual": _scores(0.388), "similarity": _scores(0.263)}, twin=0.07)}


@pytest.fixture
def thinned():
    return {"families_050": _lookalikes({"gat_text_full": _scores(0.197), "gat_text_thinned": _scores(0.201), "lookup_full": _scores(0.21), "lookup_thinned": _scores(0.15),
                                         "gat_random_full": _scores(0.12), "gat_random_thinned": _scores(0.13)}, twin=0.05),
            "families_080": _lookalikes({"gat_text_full": _scores(0.257), "gat_text_thinned": _scores(0.26), "lookup_full": _scores(0.27), "lookup_thinned": _scores(0.25)}, twin=0.3)}


def test_doses_are_the_unchanged_graph_and_then_one_kind_in_order(clones):
    assert [name for name, _ in doses(clones, "all")] == ["seed0", "all_0.25", "all_1.0"]
    assert [v["share"] for _, v in doses(clones, "train")] == [0.0, 0.25, 1.0]
    assert [v["groups"]["all"]["gat"] for v in second_seeds(clones)] == [0.38]


def test_clone_tables_have_a_row_per_run(clones):
    table = clone_table(clones)
    assert len(table) == 2 + 6 and table[2].startswith("| Unchanged | 0%") and table[3].startswith("| Unchanged, second seed")
    assert "| Twins | 25% |" in table[4] and "+0.030 ± 0.010" in table[4] and "90 of 150" in table[4]
    groups = clone_group_table(clones)
    assert len(groups) == 2 + 5 and "0 | | " in groups[2] and "1,000 | 0.415 | 0.385" in groups[3]


def test_thinned_rows_pair_each_gat_with_the_lookup_read_from_the_same_graph(thinned, originals):
    rows = thinned_rows(thinned, originals["robokop"])
    assert [row["graph"] for row in rows[:2]] == ["Whole graph", "Whole graph"] and rows[0]["gap"] == pytest.approx(0.012)
    by_what = {(row["graph"], row["what"]): row for row in rows}
    row = by_what[(THINNINGS["families_050"], "GAT with text, both from the thinned graph")]
    assert (row["gat"], row["lookup"]) == (0.201, 0.15) and row["gap"] == pytest.approx(0.051) and row["gat_no_twin"] == pytest.approx(0.1005)
    assert by_what[(THINNINGS["families_050"], "GAT with random vectors, both from the whole graph")]["lookup"] == 0.21
    assert not any("random" in row["what"] for row in rows if row["graph"] == THINNINGS["families_080"])
    table = thinned_table(rows)
    assert len(table) == 2 + len(rows) == 2 + 2 + 4 + 2 and "+0.051" in "".join(table)


def test_candidate_and_attention_tables(thinned, originals):
    table = candidate_table(thinned, {"families_050": 96694}, originals)
    assert "| ROBOKOP, whole |  | 9,000 |" in table[2] and "96,694" in table[3] and table[-1].startswith("| FB15k-237 |")
    paths = ["uniform, two steps", "attention, layers 3 and 2"]
    row = {"label": "no twin", "nodes": 10, "median_degree": 8.0} | {p: {"twins": 0.25, "self": 0.1, "others": 0.65, "overlap_weighted": 0.5} for p in paths}
    out = attention_table({"paths": paths, "by_twins": [row, {"label": "1 to 9 twins", "nodes": 0}]})
    assert len(out) == 3 and "25.0% / 10.0%" in out[2] and "0.500" in out[2]


def test_write_page_draws_what_it_has_results_for(tmp_path, clones, thinned, originals):
    results, other = tmp_path / "results", tmp_path / "other"
    results.mkdir()
    other.mkdir()
    for name, value in originals.items():
        (other / f"{name}.json").write_text(json.dumps(value))
    for name, value in thinned.items():
        (results / f"thin_{name}.json").write_text(json.dumps(value | {"scores": {}}))
    figures = tmp_path / "docs" / "pilot" / "figures"
    write_page(results, other, tmp_path / "docs")
    assert not list(figures.glob("*.png")) and "## Thinning candidates" in (results / "graph-surgery-tables.md").read_text()
    for name, value in thinned.items():
        (results / f"robokop_{name}.json").write_text(json.dumps(value))
    (results / "clones.json").write_text(json.dumps(clones))
    (results / "excluded.json").write_text(json.dumps({"families_050": 10, "families_080": 5}))
    paths = ["uniform, two steps", "uniform, one step", "attention, layers 3 and 2", "attention, layers 2 and 1", "attention, layer 3"]
    row = {"label": "no twin", "nodes": 10, "median_degree": 8.0} | {p: {"twins": 0.25, "self": 0.1, "others": 0.65, "overlap_weighted": 0.5} for p in paths}
    (results / "twin_attention.json").write_text(json.dumps({"paths": paths, "by_twins": [row]}))
    main(["write", "--results-dir", str(results), "--other-graphs", str(other), "--docs-dir", str(tmp_path / "docs")])
    assert {p.name for p in figures.glob("*.png")} == {f"graph-surgery-{name}.png" for name in (
        "clone-gap", "clone-curves-all", "clone-curves-train", "clone-untouched", "distributions", "thinned-gap", "thinned-curves", "attention")}
    tables = (results / "graph-surgery-tables.md").read_text()
    assert all(f"## {section}" in tables for section in ("Clones", "Thinning candidates", "Thinned", "Attention"))
