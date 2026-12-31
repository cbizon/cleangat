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
    rank = rng.integers(1, 9, (len(valid), 2, 1 + 48 * (1 + len(path_rules.MIXES)))).astype(np.int16)
    edges = {"src": valid.src, "rel": valid.rel, "dst": valid.dst}
    np.savez(tmp_path / "ranks.npz", **edges, rank=rank, reached=np.ones((len(valid), 2), dtype=bool))
    np.savez(tmp_path / "saved.npz", **edges, ranks=rank[:, :, 0], rivals=rank[:, :, 0])
    for shard in ("0", "1"):
        path_rules_page.main(["overlap", "--inputs-dir", str(folder), "--shards-dir", str(tmp_path / "o"), "--split", "valid", "--shard", shard, "--num-shards", "2"])
    command = ["scores", "--ranks", str(tmp_path / "ranks.npz"), "--overlap-dir", str(tmp_path / "o"), "--num-shards", "2", "--output", str(tmp_path / "out.json")]
    path_rules_page.main([*command, "--saved-distmult", str(tmp_path / "saved.npz")])
    result = json.loads((tmp_path / "out.json").read_text())
    assert result["agreement_with_evaluate"] == 1.0
    column = 1 + 48 + path_rules.configurations(list(path_rules.SET_NAMES["main"])).index(("distmult", 20, "paths"))
    assert result["scores"]["distmult/20/paths+0.3"]["mrr"] == pytest.approx((1 / rank[:, :, column]).mean())
    path_rules_page.main(command)
    assert json.loads((tmp_path / "out.json").read_text())["agreement_with_evaluate"] is None
    gain, error = result["scores"]["distmult/20/paths+0.3"]["gain"]
    change = (1 / rank[:, :, column] - 1 / rank[:, :, 0]).mean(axis=1)
    assert gain == pytest.approx(change.mean()) and error == pytest.approx(change.std() / len(change) ** 0.5)
    best = path_rules_page.chosen(result, "shuffled", mixed=True)
    assert result["scores"][best]["mrr"] == max(v["mrr"] for k, v in result["scores"].items() if k.startswith("shuffled/") and "+" in k)
    np.savez(tmp_path / "other.npz", src=valid.dst, rel=valid.rel, dst=valid.src, ranks=rank[:, :, 0])
    with pytest.raises(ValueError, match="other edges"):
        path_rules_page.main([*command, "--saved-distmult", str(tmp_path / "other.npz")])
    with pytest.raises(ValueError, match="scores, expected"):
        path_rules_page.score_table({"rank": rank[:, :, :5], "reached": None}, None, None, {})


def test_auc():
    score = np.array([3.0, 1.0, 2.0, 2.0])
    assert path_rules_page.auc(score, np.array([True, False, False, False])) == 1.0
    assert path_rules_page.auc(score, np.array([False, False, True, False])) == pytest.approx(0.5)  # above one, tied with one, below one
    with pytest.raises(ValueError):
        path_rules_page.auc(score, np.zeros(4, dtype=bool))


@pytest.fixture
def mined(inputs, tmp_path, monkeypatch):
    """A graph directory with counts for a graph where relation 2 is relation 0 then relation 1, and relation 3 is relation 0 plus noise."""
    monkeypatch.setattr(path_rules, "MIN_RELATION_EDGES", 1)
    monkeypatch.setattr(path_rules_page, "SHUFFLES", 3)
    rng = np.random.default_rng(0)
    n = 200
    first, last, middle = rng.integers(0, 40, 300), rng.integers(100, 200, 300), 40 + np.arange(300) % 50
    joined = np.array(sorted({(s, o) for s, m in zip(first, middle) for o in last[middle == m]}))
    noise = np.concatenate([rng.integers(0, n, (2, 600)), [first, middle]], axis=1)  # relation 3 also repeats every edge of relation 0
    src = np.r_[first, middle, joined[:, 0], noise[0]]
    dst = np.r_[middle, last, joined[:, 1], noise[1]]
    rel = np.r_[np.zeros(300, int), np.ones(300, int), np.full(len(joined), 2), np.full(900, 3)]
    split = np.where(rng.random(len(rel)) < np.where(rel == 2, 0.2, 0.02), rng.integers(1, 3, len(rel)), 0).astype(np.uint8)
    folder = tmp_path / "graph"
    folder.mkdir()
    np.savez(folder / "edges.npz", src=src, dst=dst, edge_type=rel, split=split)
    np.save(folder / "node_categories.npy", np.ones((n, 1), dtype=np.uint8))
    (folder / "nodes.tsv").write_text("index\tid\tprimary_type\tname\n" + "".join(f"{i}\tX:{i}\tbiolink:Thing\tnode {i}\n" for i in range(n)))
    (folder / "categories.json").write_text('["biolink:Thing"]')
    (folder / "edge_types.json").write_text(json.dumps([{"name": name, "count": 1} for name in ("first", "second", "both", "noise")]))
    common = ["--inputs-dir", str(folder), "--shards-dir", str(folder / "shards")]
    path_rules.main(["count", *common])
    for name in ("counts.npz", "counts_collapsed.npz"):
        path_rules.main(["merge", *common, "--output", str(folder / name)])
    weights = rng.normal(size=(4, 32))
    weights[2] = weights[0] * weights[1]
    np.savez(folder / "weights.npz", weights=weights, node_square=np.ones(32))
    return folder


def test_quality_and_listing(mined, monkeypatch):
    monkeypatch.setattr(path_rules_page, "head_auc", lambda table, score, by: path_rules_page.auc(score, by >= np.quantile(by, 0.9)))
    monkeypatch.setitem(path_rules_page.LISTED, "lift", 1.5)
    path_rules_page.main(["quality", "--graph-dir", str(mined), "--inputs-dir", str(mined), "--derived", "Thing", "first", "second", "both"])
    found = json.loads((mined / "convincing.json").read_text())["derived"]
    assert found["edges_reached"] == found["pairs_that_are_edges"] == 1.0 > found["train_edges_reached"]  # relation "both" was made as exactly that path
    result = json.loads((mined / "quality.json").read_text())
    assert result["heads"] == 4 and len(result["first_rules"]["shuffled"]) == len(path_rules_page.PER_HEAD)
    assert 0 <= result["proposals"]["distmult"][0] <= 1
    assert result["proposals"]["without_head"]["compositions"] < result["proposals"]["compositions"]
    assert json.loads((mined / "quality_collapsed.json").read_text()) == result  # nothing was collapsed here
    top = json.loads((mined / "convincing.json").read_text())["shown"][0]
    assert (top["first"], top["second"], top["implies"]) == ("first", "second", "both")
    assert top["distmult_place"] == 0.0 and top["confidence"] > 0.7 and top["held_out_lift"] > 5
    x, z, y = (int(name.split()[1]) for name in top["example"])
    with np.load(mined / "edges.npz") as saved:
        edges = set(zip(saved["src"].tolist(), saved["edge_type"].tolist(), saved["dst"].tolist(), (saved["split"] > 0).tolist()))
    assert {(x, 0, z, False), (z, 1, y, False), (x, 2, y, True)} <= edges


def test_head_auc_averages_heads():
    table = {"r": np.repeat([0, 1], 40)}
    by = np.tile(np.arange(40.0), 2)
    assert path_rules_page.head_auc(table, np.r_[np.arange(40), -np.arange(40)], by) == pytest.approx(0.5)
    assert path_rules_page.head_auc(table, by, by) == 1.0


def test_collapse_and_same_fact():
    table = {"a": np.array([0, 1]), "b": np.array([2, 2]), "r": np.array([1, 0])}
    key = path_rules.pack_key(table["a"], table["b"], table["r"], 2)
    collapsed = {"key": key[:1], "train": np.array([3.0]), "body": np.array([6.0])}
    np.testing.assert_allclose(path_rules_page.collapse(table, collapsed, 2), [0.5, 0])
    counts = {"one_train": np.zeros(8), "one_body": np.full(8, 30.0)}
    counts["one_train"][3] = 25  # signed relation 1 (relation 0 backwards) implies relation 1
    assert path_rules.same_fact(counts, 2).all()
    counts["one_train"][3] = 5
    assert path_rules.same_fact(counts, 2).tolist() == [[True, False], [False, True]]


def test_figures(inputs, mined, tmp_path, monkeypatch):
    monkeypatch.setattr(path_rules_page, "head_auc", lambda table, score, by: path_rules_page.auc(score, by >= np.quantile(by, 0.9)))
    path_rules_page.main(["quality", "--graph-dir", str(mined), "--inputs-dir", str(mined)])
    rng = np.random.default_rng(0)
    ranked = {"rank": rng.integers(1, 9, (400, 2, 1 + 48 * (1 + len(path_rules.MIXES)))), "reached": np.ones((400, 2), dtype=bool), "rel": rng.integers(0, 3, 400)}
    overlap = rng.random(400)
    scores = path_rules_page.score_table(ranked, np.arange(400), overlap, {"lookup": ranked["rank"][:, :, 3]})
    ranked["rank"] = rng.integers(1, 9, (400, 2, 1 + 72 * (1 + len(path_rules.MIXES))))
    controls = path_rules_page.score_table(ranked, np.arange(400), overlap, {}, "controls")
    for graph in ("robokop", "fb15k237"):
        (tmp_path / "data" / graph).mkdir(parents=True)
        for name in ("quality.json", "quality_collapsed.json"):
            (tmp_path / "data" / graph / name).write_text((mined / name).read_text())
        for split in ("valid", "test"):
            (tmp_path / "data" / graph / f"scores_{split}.json").write_text(json.dumps(scores))
            (tmp_path / "data" / graph / f"scores_{split}_controls.json").write_text(json.dumps(controls))
    path_rules_page.main(["figures", "--data-dir", str(tmp_path / "data"), "--inputs-dir", str(mined), "--docs-dir", str(tmp_path / "figures")])
    assert len(list((tmp_path / "figures").glob("*.png"))) == 7


def test_prune_then_count(monkeypatch):
    monkeypatch.setattr(path_rules_page, "PREDICTIONS", (10, 30, 1000))
    table = {"a": np.array([0, 0, 0, 2]), "b": np.array([0, 2, 0, 0]), "r": np.array([2, 2, 2, 1]), "confidence": np.array([0.2, 0.9, 0.5, 1.0]),
             "new_pairs": np.array([20.0, 10.0, 10.0, 5.0]), "valid": np.array([2.0, 5.0, 1.0, 5.0]), "test": np.array([0.0, 1.0, 0.0, 0.0])}
    # the last rule's body holds its own head, so it is never used; keeping two of three leaves the first two by score
    kept = path_rules_page.prune_then_count(table, np.array([3.0, 2.0, 1.0, 9.0]), kept=2 / 3)
    np.testing.assert_allclose(kept, [6 / 10, 8 / 30, 8 / 30])


def test_beyond_confidence():
    rng = np.random.default_rng(0)
    confidence, extra = rng.normal(size=(2, 4000))
    table = {"r": np.repeat([0, 1], 2000), "held_out_precision": confidence + extra}
    assert path_rules_page.beyond_confidence(table, extra, confidence)["mean"] > 0.9
    nothing = path_rules_page.beyond_confidence(table, confidence + rng.normal(size=4000), confidence)
    assert nothing["heads"] == 2 and abs(nothing["mean"]) < 0.06
    assert path_rules_page.beyond_confidence(table, extra, confidence, min_rules=5000) == {"heads": 0}
