import json

import numpy as np
import pytest

from cleangat import other_graphs
from cleangat.graph_lookalikes import compute, load_triples
from cleangat.other_graphs import best_epoch, findings, headline_row, headline_rows, load, main, number, page
from tests.conftest import write_inputs


@pytest.fixture
def results_dir(tmp_path):
    """Results for two graphs: one with a GAT rank file, a baseline sweep, a log and a full ranking, one with structure only."""
    results = tmp_path / "results"
    for graph, seed in (("robokop", 0), ("fb15k237", 1)):
        inputs = write_inputs(tmp_path / f"inputs_{graph}", num_nodes=150, num_edges=9000, seed=seed)
        valid = load_triples(inputs)["valid"]
        ranks = {}
        if graph == "fb15k237":
            rng = np.random.default_rng(seed)
            np.savez(tmp_path / "ranks.npz", src=valid.src, rel=valid.rel, dst=valid.dst, ranks=rng.integers(1, 40, size=(len(valid), 2)), rivals=np.full((len(valid), 2), 900))
            ranks = {"gat_residual": tmp_path / "ranks.npz"}
        (results / graph).mkdir(parents=True)
        (results / graph / "lookalikes.json").write_text(json.dumps(compute(inputs, ranks, sample=2000)))
    fb = results / "fb15k237"
    (fb / "provenance.json").write_text(json.dumps({"split": {"unit": "as published"}, "node_types": {"Entity": 150}}))
    (fb / "metrics_residual_layernorm.jsonl").write_text(
        "\n".join(json.dumps({"epoch": e, "seconds": 10.0 * e, **({"valid": {"mrr": m}} if m else {})}) for e, m in ((1, 0.1), (2, None), (3, 0.3), (4, 0.2))) + "\n"
    )
    (fb / "full_ranking_test_residual_layernorm_all.json").write_text(json.dumps({"epoch": 3, "mrr": 0.05, "hits_at_10": 0.4}))
    (fb / "full_ranking_test_residual_layernorm_relation.json").write_text(json.dumps({"epoch": 3, "mrr": 0.25, "hits_at_10": 0.5}))
    (fb / "full_ranking_test_residual_layernorm_uniform100_all.json").write_text(json.dumps({"epoch": 7, "mrr": 0.22, "hits_at_10": 0.41}))
    sweep = {"variants": ["any", "sum_squared"], "thresholds": [
        {"threshold": 0.0, "any": {"mrr": {"edge": 0.1}}, "sum_squared": {"mrr": {"edge": 0.2}}},
        {"threshold": 0.1, "any": {"mrr": {"edge": 0.15}}, "sum_squared": {"mrr": {"edge": 0.31}}},
    ]}
    (fb / "similarity_summary.json").write_text(json.dumps(sweep))
    return results


def test_load_finds_graphs_with_results_only(results_dir):
    data = load(results_dir)
    assert list(data) == ["robokop", "fb15k237"]  # in the page's order; Hetionet and PrimeKG have nothing
    assert list(data["fb15k237"]["logs"]) == ["residual_layernorm"] and data["fb15k237"]["full_ranking"]["residual_layernorm"]["relation"]["mrr"] == 0.25
    assert set(data["fb15k237"]["full_ranking"]) == {"residual_layernorm", "residual_layernorm_uniform100"}
    assert data["robokop"]["logs"] == {} and "provenance" not in data["robokop"]


def test_headline_row_with_and_without_a_model(results_dir):
    data = load(results_dir)
    scored = headline_row("fb15k237", data["fb15k237"])
    main_scores = data["fb15k237"]["lookalikes"]["scores"]["gat_residual"]
    assert scored["mrr"] == main_scores["mrr"] and scored["mrr_gat_residual"] == main_scores["mrr"]
    assert scored["left_without_twin"] == pytest.approx(main_scores["mrr_without_twin"] / main_scores["mrr"])
    assert scored["mrr_gat_plain"] is None and scored["mrr_similarity"] is None
    assert 0 <= scored["nodes_with_twin"] <= 1 and 0 <= scored["edges_with_twin"] <= 1
    assert scored["relations_reported"] == len(data["fb15k237"]["lookalikes"]["relations_reported"]) > 0
    bare = headline_row("robokop", data["robokop"])
    assert bare["mrr"] is None and bare["left_without_twin"] is None and bare["nodes"] == 150


def test_headline_rows_add_a_row_for_a_random_vector_run(results_dir):
    data = load(results_dir)
    assert [(r["graph"], r["features"]) for r in headline_rows(data)] == [("robokop", "text embeddings"), ("fb15k237", "random vectors")]
    scores = data["fb15k237"]["lookalikes"]["scores"]
    scores["gat_residual_random"] = dict(scores["gat_residual"], mrr=0.123)
    rows = headline_rows(data)
    assert len(rows) == 3 and rows[2]["mrr"] == 0.123 and rows[2]["features"] == "random vectors"
    assert 0 <= rows[0]["edges_overlap_080"] <= 1 and rows[0]["largest_family"] >= 0


def test_findings_quote_the_results(results_dir):
    data = load(results_dir)
    rows = headline_rows(data)
    text = "\n".join(findings(data, rows))
    assert text.startswith("## The answer")
    assert f"FB15k-237 {rows[1]['correlation_with_twin_share']:.2f}" in text and "ROBOKOP not run" in text
    assert "PrimeKG is not done" not in text and "OptimusKG is not done" in text and "has no per-edge ranks yet" in text


def test_best_epoch_and_number():
    log = [{"epoch": 1, "valid": {"mrr": 0.1}}, {"epoch": 2}, {"epoch": 3, "valid": {"mrr": 0.3}}]
    assert best_epoch(log)["epoch"] == 3 and best_epoch([{"epoch": 1}]) is None
    assert number(None) == "not run" and number(0.5, ".0%") == "50%" and number(0.12345) == "0.123"


def test_page_has_a_row_per_graph_and_reports_missing_ones(results_dir, monkeypatch):
    monkeypatch.setattr(other_graphs, "NOT_FINISHED", {"primekg": "the download was refused"})
    text = page(load(results_dir))
    headline = text.split("## 1.")[1].split("## 2.")[0]
    assert headline.count("\n| ROBOKOP |") == 1 and headline.count("\n| FB15k-237 |") == 1 and "| Hetionet |" not in headline
    assert "not run" in headline  # the graph with no model
    assert "not finished: the download was refused" in text and "not finished: no results" in text  # PrimeKG and Hetionet
    assert "as published" in text and "fixed random vectors |" in text  # one node type: no type flags claimed
    assert "## 5. FB15k-237 against published numbers" in text and "| GAT, residual + LayerNorm | 3 | 0.050 | 0.400 | 0.250 | 0.300 |" in text
    assert "## The answer" in text and "## 7. How it was run" in text and "No look-alike |" in text
    assert "| GAT, residual + LayerNorm, all negatives uniform | 7 | 0.220 | 0.410 | not run | not run |" in text
    assert "0.310 (sum squared, overlap at least 0.1)" in text
    assert "| FB15k-237 | GAT, residual + LayerNorm | 4 | 2 | 3 | 0.300 | 0.200 |" in text
    assert "figures/other-graphs-overlap.png" in text


def test_main_writes_page_and_figures(results_dir, tmp_path):
    docs = tmp_path / "docs"
    (docs / "figures").mkdir(parents=True)
    main(["--results-dir", str(results_dir), "--docs-dir", str(docs)])
    assert (docs / "other-graphs.md").read_text().startswith("# Is it a ROBOKOP problem?")
    assert (docs / "figures" / "other-graphs-overlap.png").stat().st_size > 10_000
    assert (docs / "figures" / "other-graphs-relations.png").stat().st_size > 10_000
    with pytest.raises(FileNotFoundError):
        main(["--results-dir", str(tmp_path / "nothing"), "--docs-dir", str(docs)])


def test_primekg_findings_come_from_its_results(results_dir):
    """PrimeKG's own paragraphs: what its two large relations hold, and what folding its undirected edges does."""
    look = json.loads((results_dir / "fb15k237" / "lookalikes.json").read_text())
    names = ["anatomy_protein_present", "drug_drug", *(f"other_{i}" for i in range(len(look["relations_reported"]) - 2))]
    for relation, name, share in zip(look["relations_reported"], names, [0.9, 0.8] + [0.6] * len(names)):
        relation.update(name=name, twin_share=share)
    scores = look["scores"]["gat_residual"]
    look["scores"]["similarity"] = scores
    look["held_out"]["ignoring_direction"] = {"share_of_train": 0.44, "with_twin": 0.81}
    directory = results_dir / "primekg"
    directory.mkdir()
    drug = str(look["relations_reported"][1]["id"])
    for name in ("lookalikes", "direction_primekg", "reversed_primekg"):
        (directory / f"{name}.json").write_text(json.dumps(look))
    (directory / "provenance.json").write_text(json.dumps({"notes": {"edge_rows": 8100498}}))
    (directory / "metrics_residual_layernorm.jsonl").write_text(
        "\n".join(json.dumps({"epoch": e, "seconds": 1.0, "valid": {"mrr": m, "per_relation_mrr": {drug: m}}}) for e, m in ((1, 0.41), (2, 0.13))) + "\n")
    text = page(load(results_dir))
    assert "**PrimeKG is mostly two relations.**" in text and "at least half of the held-out edges have a look-alike" in text
    assert "8,100,498 rows" in text and "44% of training edges" in text and "81% with the direction" in text and "from 0.41 to 0.13" in text
    assert "not finished: it could not be downloaded yet" in text, "OptimusKG is still reported as missing"


def test_corrected_section_shows_both_rankings_and_the_relations_moved(results_dir):
    assert other_graphs.corrected_section(load(results_dir)) == []
    moved = [{"name": "drug_drug", "undirected": True, "edges": 1200, "removed_per_query": 7.25, "mrr": 0.3, "mrr_filtered": 0.6}]
    (results_dir / "corrected").mkdir()
    for graph, relations in (("robokop", []), ("fb15k237", moved)):
        scores = {m: {"mrr": 0.5, "mrr_corrected": 0.625, "queries_affected": 0.125, "relations": relations} for m in ("similarity", "gat_residual", "rotate", "distmult")}
        (results_dir / "corrected" / f"{graph}.json").write_text(json.dumps({"undirected_share_of_edges": 0.4, "scores": scores}))
    text = page(load(results_dir))
    assert "| FB15k-237 | 40% | 12.5% | 0.500 | 0.625 |" in text
    assert "| FB15k-237 | drug_drug | yes | 1,200 | 7.2 | 0.300 | 0.600 |" in text and "| ROBOKOP | none |" in text
