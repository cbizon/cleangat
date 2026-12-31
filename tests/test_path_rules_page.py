"""The overlap sample and the score summary of the DistMult rules page."""

import json

import numpy as np
import pytest

from cleangat import path_rules, path_rules_page
from cleangat.graph_lookalikes import held_out_sample
from cleangat.graph_data import Triples
from tests.test_path_rules import N, R, random_graph


@pytest.fixture
def inputs(tmp_path):
    triples = random_graph(7)
    folder = tmp_path / "inputs"
    folder.mkdir()
    join = lambda field: np.concatenate([getattr(t, field) for t in triples.values()])
    np.savez(folder / "edges.npz", src=join("src"), dst=join("dst"), edge_type=join("rel"), split=np.repeat(np.arange(3, dtype=np.uint8), [len(t) for t in triples.values()]))
    np.save(folder / "node_categories.npy", np.ones((N, 1), dtype=np.uint8))
    return folder, triples


def test_the_sample_is_the_one_graph_lookalikes_draws():
    valid = Triples(np.zeros(500, dtype=int), np.zeros(500, dtype=int), np.zeros(500, dtype=int))
    chosen, uniform = held_out_sample(valid, 1, np.random.default_rng(0), 40, 10)
    np.testing.assert_array_equal(path_rules_page.sampled_edges(500, 40), chosen[uniform])


def test_overlap_shards_cover_the_sample(inputs):
    folder, triples = inputs
    whole = path_rules_page.overlap_shard(folder, "valid", 0, 1)
    parts = [path_rules_page.overlap_shard(folder, "valid", i, 3) for i in range(3)]
    edge, overlap = (np.concatenate([p[k] for p in parts]) for k in ("edge", "overlap"))
    assert len(edge) == len(triples["valid"])
    np.testing.assert_allclose(overlap[np.argsort(edge)], whole["overlap"])


def test_scores_command(inputs, tmp_path):
    folder, triples = inputs
    valid = triples["valid"]
    rng = np.random.default_rng(0)
    rank = rng.integers(1, 9, (len(valid), 2, 1 + 36 * 6)).astype(np.int16)
    edges = {"src": valid.src, "rel": valid.rel, "dst": valid.dst}
    np.savez(tmp_path / "ranks.npz", **edges, rank=rank, reached=np.ones((len(valid), 2), dtype=bool))
    np.savez(tmp_path / "saved.npz", **edges, ranks=rank[:, :, 0], rivals=rank[:, :, 0])
    for shard in ("0", "1"):
        path_rules_page.main(["overlap", "--inputs-dir", str(folder), "--shards-dir", str(tmp_path / "o"), "--split", "valid", "--shard", shard, "--num-shards", "2"])
    command = ["scores", "--ranks", str(tmp_path / "ranks.npz"), "--overlap-dir", str(tmp_path / "o"), "--num-shards", "2", "--output", str(tmp_path / "out.json")]
    path_rules_page.main([*command, "--saved-distmult", str(tmp_path / "saved.npz")])
    result = json.loads((tmp_path / "out.json").read_text())
    assert result["agreement_with_evaluate"] == 1.0
    column = 1 + 36 + path_rules.configurations(list(path_rules_page.SET_NAMES)).index(("distmult", 20, "paths"))
    assert result["scores"]["distmult/20/paths+0.3"]["mrr"] == pytest.approx((1 / rank[:, :, column]).mean())
    np.savez(tmp_path / "other.npz", src=valid.dst, rel=valid.rel, dst=valid.src, ranks=rank[:, :, 0])
    with pytest.raises(ValueError, match="other edges"):
        path_rules_page.main([*command, "--saved-distmult", str(tmp_path / "other.npz")])
    with pytest.raises(ValueError, match="scores, expected"):
        path_rules_page.score_table({"rank": rank[:, :, :5], "reached": None}, None, None, {})
