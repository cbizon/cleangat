import json

import numpy as np
import pytest

from cleangat.graph_data import Triples
from cleangat.undirected import compare, listed_both_ways, main, undirected_relations


def _edges():
    # relation 0 lists both directions of 0-1 and one of 2-3; relation 1 lists one direction only
    return Triples(np.array([0, 1, 2, 4]), np.array([0, 0, 0, 1]), np.array([1, 0, 3, 5]))


def _ranks(ranks, rivals, rel=(0, 1)):
    return {"src": np.array([0, 4]), "rel": np.array(rel), "dst": np.array([1, 5]), "ranks": np.array(ranks, dtype=float), "rivals": np.array(rivals)}


def test_undirected_relations_come_from_the_listing_or_from_the_source():
    assert listed_both_ways(_edges(), 6, 3).tolist() == [pytest.approx(2 / 3), 0, 0]
    assert undirected_relations("fb15k237", _edges(), 6, ["a", "b", "c"]).tolist() == [0]
    names = ["treats", "drug_drug"]
    with pytest.raises(ValueError, match="Not relations of primekg"):
        undirected_relations("primekg", _edges(), 6, names)


def test_compare_corrects_only_the_undirected_relations():
    usual, filtered = _ranks([[4, 4], [2, 2]], [[9, 9], [9, 9]]), _ranks([[1, 1], [1, 1]], [[6, 9], [8, 9]])
    out = compare(usual, filtered, np.array([0]), ["a", "b"])
    assert out["mrr"] == pytest.approx((1 / 4 + 1 / 2) / 2)
    assert out["mrr_corrected"] == pytest.approx((1 + 1 / 2) / 2) and out["mrr_filtered_everywhere"] == 1
    assert out["queries_affected"] == 1 / 4
    assert [(row["name"], row["undirected"], row["removed_per_query"]) for row in out["relations"]] == [("a", True, 1.5), ("b", False, 0.5)]
    with pytest.raises(ValueError, match="same edges"):
        compare(usual, _ranks([[1, 1], [1, 1]], [[6, 9], [8, 9]], rel=(1, 1)), np.array([0]), ["a", "b"])
    with pytest.raises(ValueError, match="added rivals"):
        compare(filtered, usual, np.array([0]), ["a", "b"])


def test_command_line_writes_every_predictor(inputs_dir, tmp_path):
    from cleangat.graph_lookalikes import load_triples
    from cleangat.similarity import GRID, VARIANTS

    valid = load_triples(inputs_dir)["valid"]
    same = {"src": valid.src, "rel": valid.rel, "dst": valid.dst, "rivals": np.full((len(valid), 2), 9)}
    np.savez(tmp_path / "gat.npz", ranks=np.full((len(valid), 2), 2), **same)
    np.savez(tmp_path / "lookup.npz", rank=np.full((len(valid), 2, len(VARIANTS), len(GRID)), 4), **same)
    pairs = [f"{name}={tmp_path / file},{tmp_path / file}" for name, file in (("gat_residual", "gat.npz"), ("similarity", "lookup.npz"))]
    main(["--graph", "synthetic", "--inputs-dir", str(inputs_dir), "--ranks", *pairs, "--output", str(tmp_path / "out.json")])
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["scores"]["gat_residual"]["mrr_corrected"] == 0.5 and out["scores"]["similarity"]["mrr"] == 0.25
    assert out["scores"]["similarity"]["relations"] == [] and 0 <= out["undirected_share_of_edges"] <= 1
    with pytest.raises(ValueError, match="NAME=USUAL,FILTERED"):
        main(["--graph", "synthetic", "--inputs-dir", str(inputs_dir), "--ranks", "gat=only.npz", "--output", str(tmp_path / "x.json")])
