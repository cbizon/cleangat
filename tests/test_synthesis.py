import json

import numpy as np

from cleangat import synthesis


def _curve(values):
    return [{"low": i / 10, "high": (i + 1) / 10, "edges": 500, "mrr": v} for i, v in enumerate(values)]


def _models():
    def model(level):
        return {"curve": _curve(np.linspace(0.1, 0.9, 10) * level), "all": {"edge": {"mrr": 0.4 * level}},
                "groups": {"no_twin": {"edge": {"mrr": 0.2 * level}}}, "correlation": {"twins": 0.8, "size": 0.1}}

    relations = [{"name": name, "lipid": name == "affects:abundance", "twin_share": share, "train_edges": 10_000 * (i + 1),
                  "mrr": {key: share for key in synthesis.MODELS}}
                 for i, (name, share) in enumerate([("regulates", 0.01), ("subclass_of", 0.1), ("affects:abundance", 0.99), ("expressed_in", 0.6)])]
    return {"split": "test", "models": {key: model(1 + i / 10) for i, key in enumerate(synthesis.MODELS)}, "relations": relations}


def _comparison():
    grid = [0.0, 0.1, 0.5, 1.0]
    row = {key: {"mrr": {"edge": 0.3}} for key in ("any", "count", "sum", "sum_squared")}
    curve = [{"label": "none", "gat": 0.6, "baseline": 0.0}] + [{"label": f"{i / 10} to {(i + 1) / 10}", "gat": i / 10, "baseline": i / 9} for i in range(3)]
    return {"grid": grid, "sweep": [row for _ in grid], "gat": {"mrr": {"edge": 0.39}}, "curve": curve}


def _graph(share):
    bands = [{"label": label, "share": 0.2} for label in ("no twin", "1 to 9 twins", "10 to 99 twins", "100 to 999 twins", "1,000 or more twins")]
    score = {"mrr_with_twin": 0.6, "mrr_without_twin": 0.2, "by_overlap": _curve(np.linspace(0.1, 0.9, 10))}
    return {"held_out": {"with_twin": share}, "scores": {"gat_residual": score, "gat_residual_random": score, "similarity": score}, "node_structure": {"twin_counts": {"bands": bands}}}


def test_midpoints_are_the_centres_of_the_bins():
    assert np.allclose(synthesis.midpoints(_curve([0.1, 0.2])), [0.05, 0.15])


def test_every_figure_is_written_from_the_command_line(tmp_path):
    data = tmp_path / "data"
    files = {"similarity/robokop-valid/comparison.json": _comparison(), "other_models/test.json": _models(), "other_models/valid.json": _models() | {"split": "valid"},
             "other_models/lookup_valid.json": {"curve": _curve(np.linspace(0.05, 0.95, 10))},
             "no_twins_thinnings.json": {"all": {k: 0.2 for k in ("first", "no_twins", "no_twins_050")},
                                         "by_full_overlap": {k: _curve(np.linspace(0.1, 0.6, 10)) for k in ("first", "no_twins", "no_twins_050")}},
             "lipids.json": {"redundancy": [{"family": "Lipid chemicals", "median_twins": 13906.0}, {"family": "Gene, NCBIGene", "median_twins": 0.0},
                                            {"family": "Everything else", "median_twins": 3.0}]}}
    files |= {f"other_graphs/{file}/lookalikes.json": _graph(0.4) for file in {row[0] for row in synthesis.GRAPHS.values()}}
    degrees = [{"low": low, "high": 2 * low or 1, "edges": 400} for low in (0, 1, 2, 4, 8)]
    spread = {"lower": [row | {"median_overlap": 0.4, "q25_overlap": 0.2, "q75_overlap": 0.6, "twin_share": 0.4} for row in degrees]}
    score = {"mrr": 0.4, "by_overlap": _curve(np.linspace(0.1, 0.9, 10)),
             "by_degree": {"lower": [row | {"mrr": 0.4, "edges_with_twin": 160, "mrr_with_twin": 0.7, "mrr_without_twin": 0.2} for row in degrees]}}
    files |= {f"other_graphs/models/{graph}.json": {"scores": {key: score for key in synthesis.METHODS},
                                                    "held_out": {"sampled": 5000, "with_twin": 0.5, "with_no_stand_in": 0.01, "median_overlap": 0.45, "by_degree": spread,
                                                                 "correlation_overlap_with_degree": {"lower": -0.2},
                                                                 "by_overlap": [{k: b[k] for k in ("low", "high", "edges")} for b in score["by_overlap"]]}} for graph in synthesis.GRAPH_NAMES}
    files |= {f"other_graphs/corrected/{graph}.json": {"scores": {key: {"mrr": 0.4, "mrr_corrected": 0.45} for key in synthesis.METHODS}} for graph in synthesis.GRAPH_NAMES}
    for name, content in files.items():
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        (data / name).write_text(json.dumps(content))
    synthesis.main(["--data-dir", str(data), "--figures-dir", str(tmp_path / "figures")])
    written = sorted(p.name for p in (tmp_path / "figures").iterdir())
    assert written == ["learned-degree-overlap.png", "learned-graph-degree.png", "learned-graph-lookup.png", "learned-graph-models.png", "learned-graphs.png", "learned-model-bars.png", "learned-model-curves.png", "learned-overlap-distribution.png",
                       "learned-redundancy.png",
                       "learned-relations.png", "learned-similarity.png", "learned-thinning.png"]
    assert all((tmp_path / "figures" / name).stat().st_size > 10_000 for name in written)
