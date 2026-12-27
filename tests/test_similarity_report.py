import json

import numpy as np
import pytest
import torch

from cleangat import evaluate, similarity
from cleangat.graph_data import KnownTriples, RelationPools, load_inputs
from cleangat.model import GATLinkPredictor, ModelConfig
from cleangat.relation_scores import LIPID_RELATIONS
from cleangat.similarity import GRID, VARIANTS
from cleangat.similarity_report import chosen_setting, compute, cross, group_scores, main, overlap_bins, page
from tests.conftest import write_inputs

CANDIDATES = 30
# the fixture's relation names do not include the lipid relations, so this one does
NAMES = ["subclass_of", "treats", *LIPID_RELATIONS]


def _baseline(inputs_dir, out, split):
    common = ["--inputs-dir", str(inputs_dir), "--shards-dir", str(out / "shards"), "--num-shards", "1", "--num-candidates", str(CANDIDATES), "--split", split]
    similarity.main(["run", *common, "--shard", "0"])
    similarity.main(["merge", *common, "--output", str(out / "ranks.npz"), "--summary", str(out / "summary.json"), "--exclude-relations", *LIPID_RELATIONS])
    return out


def _gat(inputs_dir, out, split):
    """Ranks from an untrained model, saved as cleangat.evaluate saves them, and its metrics."""
    inputs = load_inputs(inputs_dir)
    pools = RelationPools.from_train(inputs.triples["train"], inputs.num_relations)
    known = KnownTriples.from_triples(list(inputs.triples.values()), inputs.num_nodes, inputs.num_relations)
    torch.manual_seed(0)
    model = GATLinkPredictor(ModelConfig(in_dim=inputs.feature_dim, num_relations=inputs.num_relations, hidden=8, heads=2, layers=1))
    triples = inputs.triples[split]
    metrics = evaluate.ranking_metrics(evaluate.embedding_scorer(model, torch.randn(inputs.num_nodes, 8)), triples, pools, known, np.random.default_rng(0), num_candidates=CANDIDATES)
    np.savez(out / f"gat_{split}.npz", src=triples.src, rel=triples.rel, dst=triples.dst, ranks=metrics.ranks, rivals=metrics.rivals)
    (out / f"gat_{split}.json").write_text(json.dumps({"split": split, **metrics.to_dict()}))
    return out / f"gat_{split}.npz", out / f"gat_{split}.json"


@pytest.fixture
def run(tmp_path):
    inputs_dir = write_inputs(tmp_path / "inputs", num_nodes=120, num_relations=5, num_edges=1500, seed=2)
    (inputs_dir / "edge_types.json").write_text(json.dumps([{"name": name, "count": 0} for name in NAMES]))
    valid, test = (_baseline(inputs_dir, tmp_path / split, split) for split in ("valid", "test"))
    gat_ranks, _ = _gat(inputs_dir, tmp_path, "valid")
    _, gat_test = _gat(inputs_dir, tmp_path, "test")
    return {"inputs": inputs_dir, "valid": valid, "test": test, "gat_ranks": gat_ranks, "gat_test": gat_test, "tmp": tmp_path}


def test_chosen_setting_is_the_best_graded_score():
    cell = lambda edge, relation: {"mrr": {"edge": edge, "relation": relation}}
    summary = {"thresholds": [
        {"any": cell(0.9, 0.9), "count": cell(0.2, 0.5), "sum": cell(0.3, 0.1), "sum_squared": cell(0.1, 0.1)},
        {"any": cell(0.9, 0.9), "count": cell(0.1, 0.1), "sum": cell(0.1, 0.1), "sum_squared": cell(0.4, 0.2)},
    ]}
    assert chosen_setting(summary) == ("sum_squared", 1)
    assert chosen_setting(summary, "relation") == ("count", 0)


def test_overlap_bins_keep_edges_without_a_look_alike_apart():
    overlap = np.array([0.0, 0.0, 0.05, 0.1, 0.95, 1.0])
    bins = overlap_bins(overlap, {"x": np.array([1.0, 3.0, 5.0, 7.0, 9.0, 11.0])})
    assert [b["label"] for b in bins][:3] == ["none", "0.0 to 0.1", "0.1 to 0.2"] and len(bins) == 11
    assert [b["edges"] for b in bins] == [2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 2]
    assert bins[0]["x"] == 2.0 and bins[1]["x"] == 5.0 and bins[3]["x"] is None and bins[10]["x"] == 10.0


def test_group_scores_and_cross():
    gat = np.array([[1.0, 2.0], [10.0, 20.0]])
    baseline = np.array([[2.0, 1.0], [5.0, 20.0]])
    rivals = np.full((2, 2), 99.0)
    top = group_scores(np.array([[True, True], [False, False]]), gat, baseline, rivals)
    assert top["queries"] == 2 and top["share"] == 0.5 and top["gat_mrr"] == 0.75 and top["baseline_mrr"] == 0.75
    assert top["gat_hits_at_1"] == 0.5 and top["gat_hits_at_10"] == 1.0
    assert top["share_of_gat_score"] == pytest.approx(1.5 / 1.65)
    # a random rank among 100: the mean of 1/rank is the 100th harmonic number over 100
    assert top["chance_mrr"] == pytest.approx(sum(1 / i for i in range(1, 101)) / 100, rel=1e-4)
    with pytest.raises(ValueError, match="No queries"):
        group_scores(np.zeros((2, 2), dtype=bool), gat, baseline, rivals)
    assert cross(gat, baseline, 1) == {"both": 0.0, "gat_only": 0.25, "baseline_only": 0.25, "neither": 0.5}
    assert cross(gat, baseline, 10) == {"both": 0.75, "gat_only": 0.0, "baseline_only": 0.0, "neither": 0.25}


def test_compute_compares_the_two_query_by_query(run):
    result = compute(run["valid"], run["gat_ranks"], run["test"], run["gat_test"])
    with np.load(run["valid"] / "ranks.npz") as saved:
        base = {key: saved[key] for key in saved.files}
    with np.load(run["gat_ranks"]) as saved:
        gat = saved["ranks"]
    v, k = VARIANTS.index(result["chosen"]["variant"]), result["chosen"]["index"]
    assert result["chosen"]["variant"] != "any" and result["chosen"]["threshold"] == GRID[k]
    b = base["rank"][:, :, v, k]
    assert result["queries"] == gat.size == 2 * result["triples"]
    assert result["gat"]["mrr"]["edge"] == pytest.approx((1 / gat).mean())
    compared = result["queries_compared"]
    assert compared["baseline_better"] == pytest.approx((b < gat).mean()) and sum(compared.values()) == pytest.approx(1)
    assert sum(result["cross"]["10"].values()) == pytest.approx(1)
    # the two support groups split the queries, and the relation rows add up to them
    support = result["support"]
    assert support["none"]["queries"] + support["some"]["queries"] == result["queries"]
    assert support["none"]["queries"] == (~base["true_support"][:, :, 0]).sum()
    assert support["none"]["share_of_gat_score"] + support["some"]["share_of_gat_score"] == pytest.approx(1)
    assert support["gat_first_without_support"] <= support["gat_first"] == (gat <= 1).sum()
    assert sum(b["edges"] for b in result["curve"]) == result["triples"]
    for r in result["relations"]:
        assert r["baseline_better"] + r["gat_better"] <= 2 * r["edges"] and r["no_support_gat_first"] <= r["no_support_gat_top10"] <= r["no_support"]
        assert r["lipid"] == (r["name"] in LIPID_RELATIONS)
    facts = result["per_relation"]
    assert facts["baseline_ahead"] + facts["gat_ahead"] + facts["level"] == len(result["relations"])
    assert result["other"]["split"] == "test" and set(result["other"]["gat"]) == {"mrr", "hits_at_1", "hits_at_10"}
    json.dumps(result)
    assert "other" not in compute(run["valid"], run["gat_ranks"])


def test_compute_refuses_ranks_of_other_edges_or_candidates(run):
    with np.load(run["gat_ranks"]) as saved:
        gat = {key: saved[key] for key in saved.files}
    np.savez(run["tmp"] / "other.npz", **(gat | {"rivals": gat["rivals"] - 1}))
    with pytest.raises(ValueError, match="same edges against the same candidates: rivals"):
        compute(run["valid"], run["tmp"] / "other.npz")
    # the GAT's metrics for the other split must be of that split
    with pytest.raises(ValueError, match="is not the GAT on the test split"):
        compute(run["valid"], run["gat_ranks"], run["test"], run["gat_ranks"].with_suffix(".json"))


def test_compute_needs_the_lipid_relations_set_aside(run):
    summary = json.loads((run["valid"] / "summary.json").read_text())
    (run["valid"] / "summary.json").write_text(json.dumps(summary | {"excluded_relations": []}))
    with pytest.raises(ValueError, match="without setting aside"):
        compute(run["valid"], run["gat_ranks"])


def test_page_and_cli_write_the_page_and_figures(run, capsys):
    docs = run["tmp"] / "docs"
    (docs / "figures").mkdir(parents=True)
    args = ["--baseline-dir", str(run["valid"]), "--gat-ranks", str(run["gat_ranks"]), "--other-dir", str(run["test"]), "--gat-other-metrics", str(run["gat_test"]),
            "--output", str(run["tmp"] / "comparison.json"), "--docs-dir", str(docs)]
    main(args)
    assert "wrote" in capsys.readouterr().out
    text = (docs / "similarity-baseline.md").read_text()
    for heading in ("## The answer", "## 2. The sweep", "## 3. Coverage", "## 4. By relation", "## 5. Edge by edge", "## 6. The same setting on the test split", "## Limits"):
        assert heading in text
    for name in ("sweep", "literal", "overlap", "relations"):
        assert (docs / "figures" / f"similarity-{name}.png").stat().st_size > 0 and f"figures/similarity-{name}.png" in text
    assert "(lipid)" in text and "validation MRR" in text
    # every table row has as many cells as its header
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("|---"):
            width = lines[i - 1].count("|")
            j = i + 1
            while j < len(lines) and lines[j].startswith("|"):
                assert lines[j].count("|") == width, lines[j]
                j += 1
    # a second call reads the saved comparison instead of computing it again
    saved = json.loads((run["tmp"] / "comparison.json").read_text())
    main(args)
    assert page(saved) == (docs / "similarity-baseline.md").read_text()
    del saved["other"]
    assert "## 6." not in page(saved)
