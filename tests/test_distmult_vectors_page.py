import json

import matplotlib
import numpy as np
import pytest

from cleangat import distmult_vectors_page as page

matplotlib.use("Agg")
UNITS = 12


def measures(rng, units=UNITS, ends=("1", "-1")):
    kappa = np.linspace(0.05, 0.9, units).tolist()
    found = {"kappa": kappa, "concept": (np.arange(units) // 2).tolist()}
    makeup = {name: rng.random(units).tolist() for name in ("lipid", "one_family")}
    return {"all": found, "one_per_family": found, "ends": {end: {"strongest": makeup, "one_percent": makeup} for end in ends}}


@pytest.fixture
def results(tmp_path):
    rng = np.random.default_rng(0)
    cell = {"per_prediction": np.linspace(5, 60, 101).tolist(), "per_relation": [3.0, 5.0], "keep": [1, 4, 12], "kept": {"query": [0.1, 0.2, 0.5]}, "removed": rng.random(UNITS).tolist()}
    files = {"scores_seed0": {"mrr": 0.5, "controls": {"untrained": 0.01}, "untrained": cell, "bases": {"positions": [cell], "random": [cell, cell], "principal": [cell]},
                              "rotations": [{"block": b, "grouping": g, "scale": "equal", "mrr": m} for b in (2, 4) for g in ("alike", "at random") for m in (0.1, 0.3)]
                              + [{"block": 4, "grouping": "at random", "scale": "as trained", "mrr": 0.9}]}}
    files["scores_seed0"] |= {"train_edges": [5000, 10, 2000, 3000], "relation_names": ["a", "small", "b", "c"], "weights": rng.standard_normal((4, UNITS)).tolist()}
    for name in {file for file, *_ in page.CONCEPT_SETS}:
        files[f"concepts_{name}"] = {"block_share": 0.15, "sets": {kind: measures(rng) for kind in ("units", "random", "shuffled within type")}}
    files["concepts_distmult"] |= {"names": [f"set|{i}" for i in range(UNITS)], "examples": {"units": {end: [["x", "y|z", "w", "v", "u"]] * UNITS for end in ("1", "-1")}}}
    values = {name: rng.random(UNITS).tolist() for name in ("matched", "matched_random_basis", "predicted", "profile")}
    files["agreement"] = {"pairs": [{"first": 0, "second": 1, **values}, {"first": 1, "second": 0, **values}]}
    for name in ("random", "seed0-all", "seed0-one"):
        for size in page.SIZES:
            for k in page.SPARSITY:
                files[f"sae_{name}-{size}-{k}"] = {"mrr": 0.5, "mrr_off_lipids": 0.4, "active_nodes": [0] + [10] * (UNITS - 1), "sets": {"units": measures(rng, ends=("1",))},
                                                   "rebuilds": {r: {"mrr": 0.2, "mrr_off_lipids": 0.1, "unexplained": 0.3} for r in ("sae", "largest positions", "principal, each node's own")}}
    for nodes in page.TRAINED_ON:
        for size in page.SIZES:
            files[f"sae_agreement-{nodes}-{size}"] = {"pairs": [{"matched": rng.random(UNITS).tolist()} for _ in range(4)]}
    folder = tmp_path / "results"
    for name, content in files.items():
        path = folder / "clean" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content))
    return folder


def labelled():
    return {"units": [{"model": model, "kind": kind, "channel": 10 * n + i, "source_channel": i, "added_r2": 0.1 * i, "precision": {"positive": {"precision_at_top": 0.2 * i}, "negative": {"precision_at_top": 0.3}} if i else {}}
                      for n, (model, kind, _, _) in enumerate(page.LABELLED) for i in range(3)]}


def test_a_label_is_scored_at_its_better_end_and_one_without_a_rule_at_zero():
    found = page.label_scores([r | {"lipid": 0.9} for r in labelled()["units"]])
    assert found["distmult", "channel"]["precision"].tolist() == [0, 0.3, 0.4] and found["distmult", "channel"]["added"] == pytest.approx([0, 0.1, 0.2])
    with pytest.raises(ValueError, match="No labelled unit"):
        page.label_scores([])


def test_every_figure_is_drawn(results, tmp_path):
    (tmp_path / "pass-key").mkdir()
    (tmp_path / "pass-key" / "key.json").write_text(json.dumps({"features": {"trained": [7, 8, 9], "untrained": [4, 5, 6]}}))
    (tmp_path / "pass" / "labels" / "batch1").mkdir(parents=True)
    for unit in labelled()["units"]:
        text = {"positive": {"text": "high | nodes"}, "negative": None}
        (tmp_path / "pass" / "labels" / "batch1" / f"L1_C{unit['channel']:03d}.json").write_text(json.dumps(text))
    (tmp_path / "pass-key" / "scores_fit.json").write_text(json.dumps(labelled()))
    (tmp_path / "pass-key" / "lipids.json").write_text(json.dumps({str(u["channel"]): 0.9 if u["channel"] % 10 == 1 else 0.1 for u in labelled()["units"]}))
    page.main(["--results-dir", str(results), "--figures-dir", str(tmp_path / "figures"), "--positions-page", str(tmp_path / "positions.md"), "--label-keys", str(tmp_path / "pass-key"), "--labels-page", str(tmp_path / "labels.md")])
    assert {path.stem for path in (tmp_path / "figures").iterdir()} == {*page.FIGURES, "distmult-vectors-labels"}
    written = (tmp_path / "labels.md").read_text()
    assert "# The 12 blind labels" in written and written.count("high / nodes") == 12 and written.count("| yes |") == 4 and "direction 9" in written and "no explanation found" in written
    rows = [line for line in (tmp_path / "positions.md").read_text().splitlines() if line.startswith("| ") and line[2].isdigit()]
    assert len(rows) == UNITS and all(row.count("|") == 7 for row in rows)
    lost = [float(row.split("|")[2]) for row in rows]
    assert lost == sorted(lost, reverse=True) and "small" not in "".join(rows)


def test_rotations_average_over_draws_and_leave_the_other_scale_out(results):
    rows = page.rotation_rows(page.load(results, "clean")["scores_seed0"])
    assert rows["at random"] == ([1, 2, 4], pytest.approx([0.5, 0.2, 0.2]))


def test_matched_counts_units_and_different_sets(results):
    found = {"one_per_family": {"kappa": [0.9, 0.6, 0.7, 0.2], "concept": [3, 3, 5, 6]}}
    assert page.matched(found) == (3, 2, 4)
    assert page.matched(found, np.array([True, False, False, True])) == (1, 1, 2)


def test_no_results_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        page.load(tmp_path, "clean")
