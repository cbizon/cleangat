import json

import numpy as np
import pytest
import torch

from cleangat import distmult_probe as probe
from cleangat.evaluate import evaluate_checkpoint
from cleangat.graph_data import KnownTriples, Triples
from cleangat.kge import KGEConfig, train_kge
from cleangat.similarity import incidence, load_edges
from cleangat.train import TrainConfig, train


def _jaccard(train, num_nodes, a, b):
    hood = lambda n: {(int(r), 0, int(o)) for s, r, o in zip(train.src, train.rel, train.dst) if s == n} | {(int(r), 1, int(s)) for s, r, o in zip(train.src, train.rel, train.dst) if o == n}
    left, right = hood(a), hood(b)
    return len(left & right) / len(left | right) if left | right else 0.0


def test_unit_rows_leave_a_zero_row_alone():
    unit = probe.unit_rows(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(unit, [[0.6, 0.8], [0.0, 0.0]])


def test_nearest_orders_by_cosine_and_never_returns_the_node_itself():
    vectors = np.array([[1.0, 0.0], [2.0, 0.1], [0.0, 1.0], [-1.0, 0.0]])
    index, cosine = probe.nearest(vectors, k=3, chunk=2)
    assert index[0].tolist() == [1, 2, 3] and index[3, -1] == 0
    assert not (index == np.arange(4)[:, None]).any()
    assert np.all(np.diff(cosine, axis=1) <= 0) and cosine[0, 0] == pytest.approx(2 / np.hypot(2, 0.1))
    assert probe.nearest(vectors, k=10)[0].shape == (4, 3)


def test_ranks_ignore_filtered_candidates_and_break_ties_like_the_evaluation():
    scores = np.array([[1.0, 2.0, 2.0, 0.0], [1.0, 1.0, 1.0, 5.0]])
    filtered = np.array([[False, True, False, False], [False, False, False, True]])
    assert probe.ranks_from_scores(scores, filtered, np.array([0.0, 0.0])).tolist() == [2, 1]
    assert probe.ranks_from_scores(scores, filtered, np.array([0.99, 0.99])).tolist() == [2, 3]


def test_a_node_with_the_same_vector_as_another_is_given_its_edges():
    # Nodes 0 and 1 are the same vector; 1 has (1, r0, 5) in training, so ranking (0, r0, ?) puts 5 first.
    train = Triples(np.array([1, 2, 3]), np.array([0, 0, 0]), np.array([5, 6, 7]))
    vectors = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.5, 0.5], [0.3, 0.1], [0.2, 0.9], [0.9, 0.9]])
    neighbours, cosine = probe.nearest(vectors, k=1)
    queries = {"edge": np.array([0, 0]), "side": np.array([0, 1]), "node": np.array([0, 5]), "rel": np.array([0, 0]),
               "nodes": np.array([[5, 6, 7], [0, 2, 3]], dtype=np.int32), "filtered": np.zeros((2, 3), dtype=bool), "tie": np.array([0.5, 0.5])}
    ranks = probe.vector_lookup(train, queries, neighbours, cosine, 8, 1, variants=((1, 1),))
    assert ranks[0, 0] == 1
    # Ranking the subject of (?, r0, 5): node 5's nearest node holds no r0 edge as an object, so nothing is supported and all three tie.
    assert ranks[1, 0] == 2


def test_the_vector_lookup_matches_a_direct_count(inputs_dir):
    triples, num_nodes, num_relations = load_edges(inputs_dir)
    vectors = np.random.default_rng(0).standard_normal((num_nodes, 6)).astype(np.float32)
    queries = probe.all_queries(triples, "valid", num_nodes, num_relations, seed=0, num_candidates=10)
    neighbours, cosine = probe.nearest(vectors, k=7)
    variants = ((3, 1), (7, 2))
    ranks = probe.vector_lookup(triples["train"], queries, neighbours, cosine, num_nodes, num_relations, variants, chunk=5)
    train = triples["train"]
    held = {(int(s), int(r), int(o)) for s, r, o in zip(train.src, train.rel, train.dst)}
    for v, (k, power) in enumerate(variants):
        for q in range(len(queries["edge"])):
            node, r, side = int(queries["node"][q]), int(queries["rel"][q]), int(queries["side"][q])
            scores = np.zeros(10)
            for j in range(k):
                other, weight = int(neighbours[node, j]), max(float(cosine[node, j]), 0.0) ** power
                for c, candidate in enumerate(queries["nodes"][q]):
                    scores[c] += weight * (((other, r, int(candidate)) if side == 0 else (int(candidate), r, other)) in held)
            expected = probe.ranks_from_scores(np.round(scores, 9)[None], queries["filtered"][q : q + 1], queries["tie"][q : q + 1])[0]
            assert ranks[q, v] == expected


def test_the_lookup_ranks_the_edges_and_candidates_the_evaluation_ranks(inputs_dir, tmp_path):
    train_kge(KGEConfig(inputs_dir=inputs_dir, output_dir=tmp_path / "run", model="distmult", dim=8, epochs=2, batch_size=64, eval_triples=20, eval_candidates=10, device="cpu"))
    checkpoint = next((tmp_path / "run").glob("checkpoint_epoch_*.pt"))
    evaluate_checkpoint(inputs_dir, checkpoint, "valid", torch.device("cpu"), num_candidates=10, seed=0, limit=None, ranks_output=tmp_path / "model.npz")
    vectors = probe.checkpoint_vectors(inputs_dir, checkpoint, torch.device("cpu"))
    assert vectors.shape == (60, 8) and vectors.dtype == np.float32
    summary = probe.run_lookup(inputs_dir, vectors, tmp_path / "lookup", num_candidates=10, variants=((5, 1), (20, 2)))
    assert [row["name"] for row in summary["variants"]] == ["k5_p1", "k20_p2"] and summary["best"] in ("k5_p1", "k20_p2")
    assert json.loads((tmp_path / "lookup" / "summary.json").read_text()) == summary
    model, lookup = np.load(tmp_path / "model.npz"), np.load(tmp_path / "lookup" / "k5_p1.npz")
    for key in ("src", "rel", "dst", "rivals"):
        assert np.array_equal(model[key], lookup[key])
    assert lookup["ranks"].shape == model["ranks"].shape and lookup["ranks"].min() >= 1
    assert summary["variants"][0]["mrr"] == pytest.approx((1 / lookup["ranks"]).mean())


def test_vectors_of_a_rotate_model_join_its_two_halves_and_a_gnns_are_its_final_layer(inputs_dir, tmp_path):
    train_kge(KGEConfig(inputs_dir=inputs_dir, output_dir=tmp_path / "rotate", model="rotate", dim=4, epochs=1, batch_size=64, eval_triples=20, eval_candidates=10, device="cpu"))
    assert probe.checkpoint_vectors(inputs_dir, next((tmp_path / "rotate").glob("*.pt")), torch.device("cpu")).shape == (60, 8)
    train(TrainConfig(inputs_dir=inputs_dir, output_dir=tmp_path / "gat", epochs=1, batch_size=64, hidden=8, heads=2, layers=2, fanouts=[3, 2], eval_every=0, device="cpu"))
    vectors = probe.checkpoint_vectors(inputs_dir, tmp_path / "gat" / "checkpoint_epoch_0001.pt", torch.device("cpu"))
    assert vectors.shape == (60, 8) and np.isfinite(vectors).all()


def _twin_graph():
    """Nodes 0 and 1 have the same four edges; 2 shares two of them; 3 to 5 share none with them."""
    src = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 4, 5, 3])
    dst = np.array([6, 7, 8, 9, 6, 7, 8, 9, 6, 7, 10, 11, 11, 12, 12])
    return Triples(src, np.zeros(len(src), dtype=np.int64), dst), 13


def test_svd_vectors_are_the_same_for_nodes_with_the_same_edges():
    train, num_nodes = _twin_graph()
    vectors = probe.svd_vectors(train, num_nodes, dim=4)
    assert vectors.shape == (13, 4) and np.allclose(vectors[0], vectors[1], atol=1e-4)
    unit = probe.unit_rows(vectors)
    assert unit[0] @ unit[2] > unit[0] @ unit[3]


def test_overlap_of_pairs_is_the_jaccard_overlap_of_their_neighbourhoods():
    train, num_nodes = _twin_graph()
    matrix = incidence(train, num_nodes)[0].astype(np.float32)
    degree = np.diff(matrix.indptr).astype(np.float64)
    a, b = np.array([0, 0, 0, 3]), np.array([1, 2, 3, 4])
    assert np.allclose(probe.overlap_of(matrix, degree, a, b, chunk=3), [_jaccard(train, num_nodes, x, y) for x, y in zip(a, b)])
    assert probe.overlap_of(matrix, degree, a, b)[:2].tolist() == [1.0, pytest.approx(2 / 5)]


def test_sampled_pairs_cover_the_overlaps_and_include_pairs_that_share_nothing(inputs_dir):
    triples, num_nodes, _ = load_edges(inputs_dir)
    matrix = incidence(triples["train"], num_nodes)[0].astype(np.float32)
    pairs = probe.sample_pairs(matrix, np.arange(0, num_nodes, 2), np.random.default_rng(0), per_bin=30, chunk=7)
    assert (pairs["a"] != pairs["b"]).all() and (pairs["a"] % 2 == 0).all()
    for a, b, overlap in zip(pairs["a"][:200], pairs["b"][:200], pairs["overlap"][:200]):
        assert overlap == pytest.approx(_jaccard(triples["train"], num_nodes, a, b))
    which = np.where(pairs["overlap"] == 0, -1, np.minimum((pairs["overlap"] * 10).astype(int), 9))
    assert np.bincount(which + 1).max() <= 30 and (which == -1).any() and (which == 0).any()


def test_cosine_by_overlap_puts_pairs_that_share_nothing_first():
    rows = probe.cosine_by_overlap(np.array([0.0, 0.0, 0.05, 0.95, 1.0]), np.array([0.1, 0.3, 0.4, 0.8, 1.0]))
    assert len(rows) == 11 and rows[0] == {"low": 0.0, "high": 0.0, "pairs": 2, "median": pytest.approx(0.2), "q25": pytest.approx(0.15), "q75": pytest.approx(0.25)}
    assert rows[1]["pairs"] == 1 and rows[10]["pairs"] == 2 and rows[10]["median"] == pytest.approx(0.9)
    assert rows[5] == {"low": 0.4, "high": 0.5, "pairs": 0}


def test_likeness_finds_twins_with_vectors_made_from_the_edges_and_not_with_random_ones():
    train, num_nodes = _twin_graph()
    from_edges = incidence(train, num_nodes)[0].toarray().astype(np.float32)
    random = np.random.default_rng(1).standard_normal((num_nodes, 16)).astype(np.float32)
    result = probe.likeness(train, num_nodes, {"edges": from_edges, "random": random}, sample=3, per_bin=50, k=1, min_degree=3)
    assert result["sampled_nodes"] == 3 and result["nodes_with_twin"] == pytest.approx(2 / 3)
    edges, noise = result["vectors"]["edges"], result["vectors"]["random"]
    assert edges["dim"] == 13 and edges["nearest"]["closest_by_overlap_found"] == 1.0
    assert edges["rank_correlation"] > 0.9 and edges["rank_correlation"] > noise["rank_correlation"]
    assert edges["nearest"]["mean_overlap"] >= noise["nearest"]["mean_overlap"]
    top = [row for row in edges["by_overlap"] if row["pairs"]][-1]
    assert top["high"] == 1.0 and top["median"] == pytest.approx(1.0)


def test_reverse_rivals_are_candidates_whose_edge_the_other_way_round_was_trained_on():
    train = Triples(np.array([3, 4, 9]), np.array([0, 0, 0]), np.array([1, 1, 7]))
    known = KnownTriples.from_triples([train], 10, 1)
    # Ranking the object of (1, r, ?): candidates 3 and 4 have (3, r, 1) and (4, r, 1) in training; 4 is filtered. Ranking the subject of (?, r, 9): 7 has (9, r, 7).
    queries = {"side": np.array([0, 1]), "node": np.array([1, 9]), "rel": np.array([0, 0]), "nodes": np.array([[5, 3, 4, 6], [2, 7, 8, 3]], dtype=np.int32),
               "filtered": np.array([[False, False, True, False], [False, False, False, False]])}
    assert probe.reverse_rivals(queries, known).tolist() == [1, 1]


def test_relation_structure_tells_a_symmetric_relation_from_a_one_way_one():
    src, dst = np.array([0, 1, 2, 3, 0, 1]), np.array([1, 0, 3, 2, 5, 6])
    rel = np.array([0, 0, 0, 0, 1, 1])
    rows = probe.relation_structure({"train": Triples(src, rel, dst), "valid": Triples(src[:0], rel[:0], dst[:0])}, 7, 2)
    assert rows[0]["both_ways"] == 1.0 and rows[0]["pool_overlap"] == 1.0
    assert rows[1]["both_ways"] == 0.0 and rows[1]["pool_overlap"] == 0.0 and rows[1]["subjects"] == 2


@pytest.fixture
def distmult_run(inputs_dir, tmp_path):
    train_kge(KGEConfig(inputs_dir=inputs_dir, output_dir=tmp_path / "distmult", model="distmult", dim=8, epochs=3, batch_size=64, eval_triples=20, eval_candidates=10, device="cpu"))
    return next((tmp_path / "distmult").glob("checkpoint_epoch_*.pt"))


def test_relations_split_each_models_mrr_by_whether_a_query_has_a_reverse_rival(inputs_dir, distmult_run, tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "MIN_RELATION_EDGES", 1)
    evaluate_checkpoint(inputs_dir, distmult_run, "valid", torch.device("cpu"), num_candidates=10, seed=0, limit=None, ranks_output=tmp_path / "ranks.npz")
    result = probe.relations(inputs_dir, {"distmult": tmp_path / "ranks.npz"}, num_candidates=10)
    saved = np.load(tmp_path / "ranks.npz")
    assert result["mrr"]["distmult"] == pytest.approx((1 / saved["ranks"]).mean())
    share = result["queries_with_reverse_rival"]
    assert 0 < share < 1
    assert result["mrr"]["distmult"] == pytest.approx(share * result["mrr_with_reverse_rival"]["distmult"] + (1 - share) * result["mrr_without_reverse_rival"]["distmult"])
    assert sum(row["held_out_edges"] for row in result["relations"]) == result["held_out_edges"]
    assert {"name", "both_ways", "pool_overlap", "queries_with_reverse_rival"} <= set(result["relations"][0])
    evaluate_checkpoint(inputs_dir, distmult_run, "valid", torch.device("cpu"), num_candidates=10, seed=0, limit=20, ranks_output=tmp_path / "some.npz")
    with pytest.raises(ValueError, match="does not rank every valid edge"):
        probe.relations(inputs_dir, {"distmult": tmp_path / "some.npz"}, num_candidates=10)


def test_filtering_reversed_candidates_keeps_the_candidates_and_removes_exactly_the_reverse_rivals(inputs_dir, distmult_run, tmp_path):
    usual = evaluate_checkpoint(inputs_dir, distmult_run, "valid", torch.device("cpu"), num_candidates=10, seed=0, limit=None, ranks_output=tmp_path / "usual.npz")
    fewer = evaluate_checkpoint(inputs_dir, distmult_run, "valid", torch.device("cpu"), num_candidates=10, seed=0, limit=None, ranks_output=tmp_path / "fewer.npz",
                                filter_reversed=True)
    assert fewer["filter_reversed"] and not usual["filter_reversed"]
    a, b = np.load(tmp_path / "usual.npz"), np.load(tmp_path / "fewer.npz")
    triples, num_nodes, num_relations = load_edges(inputs_dir)
    queries = probe.all_queries(triples, "valid", num_nodes, num_relations, seed=0, num_candidates=10)
    rivals = np.zeros(a["rivals"].shape)
    rivals[queries["edge"], queries["side"]] = probe.reverse_rivals(queries, KnownTriples.from_triples([triples["train"]], num_nodes, num_relations))
    assert np.array_equal(a["rivals"] - b["rivals"], rivals) and rivals.sum() > 0
    unchanged = rivals == 0
    assert np.array_equal(a["ranks"][unchanged], b["ranks"][unchanged]) and (b["ranks"] <= a["ranks"]).all()


def test_only_edges_that_could_run_either_way_are_asked_their_direction():
    # r0: 0 -> 1 and 1 -> 2 in training, so 1 is both a subject and an object. Held out: (1, r0, 1') cases below.
    train = Triples(np.array([0, 1, 5]), np.array([0, 0, 0]), np.array([1, 2, 6]))
    valid = Triples(np.array([1, 0, 5, 1]), np.array([0, 0, 0, 0]), np.array([1, 2, 1, 0]))
    test = Triples(np.array([2]), np.array([0]), np.array([0]))
    asked = probe.direction_edges({"train": train, "valid": valid, "test": test}, "valid", 7, 1)
    # (1,1) is a loop; (0,2) has its reverse (2,0) in test; (5,1): 5 is never an object; (1,0): 1 is an object, 0 a subject, and (0,1) is known -> not asked.
    assert asked.tolist() == []
    valid = Triples(np.array([1]), np.array([0]), np.array([5]))
    train = Triples(np.array([0, 1, 5, 6]), np.array([0, 0, 0, 0]), np.array([1, 2, 6, 5]))
    assert probe.direction_edges({"train": train, "valid": valid, "test": test}, "valid", 7, 1).tolist() == [0]


def test_a_symmetric_score_cannot_tell_direction_and_an_asymmetric_one_can():
    edges = Triples(np.array([0, 1, 2]), np.array([0, 0, 0]), np.array([3, 4, 5]))
    forward, backward = probe.direction_scores(lambda s, r, o: (s * o).float(), edges, torch.device("cpu"), batch=2)
    assert np.array_equal(forward, backward)
    forward, backward = probe.direction_scores(lambda s, r, o: (o - s).float(), edges, torch.device("cpu"))
    assert (forward > backward).all()


def test_direction_reports_a_half_for_distmult(inputs_dir, distmult_run, tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "MIN_RELATION_EDGES", 1)
    train_kge(KGEConfig(inputs_dir=inputs_dir, output_dir=tmp_path / "mlp", model="mlp", dim=8, epochs=2, batch_size=64, eval_triples=20, eval_candidates=10, device="cpu"))
    result = probe.direction(inputs_dir, {"distmult": distmult_run, "mlp": next((tmp_path / "mlp").glob("*.pt"))}, torch.device("cpu"))
    assert 0 < result["edges_asked"] <= result["held_out_edges"]
    assert result["models"]["distmult"]["right_way"] == pytest.approx(0.5, abs=0.02) and result["models"]["distmult"]["ties"] > 0.9
    assert result["models"]["mlp"]["ties"] < 0.1 and 0 <= result["models"]["mlp"]["right_way"] <= 1
    assert sum(row["edges_asked"] for row in result["relations"]) == result["edges_asked"]
    assert set(result["models"]["mlp"]["by_relation"]) == {str(row["id"]) for row in result["relations"]}


def test_the_command_line_runs_every_step(inputs_dir, distmult_run, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(probe, "MIN_RELATION_EDGES", 1)
    monkeypatch.setattr(probe, "LOOKUP_VARIANTS", ((5, 1),))
    out = tmp_path / "out"
    probe.main(["vectors", "--inputs-dir", str(inputs_dir), "--checkpoint", str(distmult_run), "--output", str(out / "distmult.npy")])
    probe.main(["svd", "--inputs-dir", str(inputs_dir), "--dim", "6", "--output", str(out / "svd.npy")])
    assert np.load(out / "distmult.npy").shape == (60, 8) and np.load(out / "svd.npy").shape == (60, 6)
    probe.main(["likeness", "--inputs-dir", str(inputs_dir), "--vectors", f"distmult={out / 'distmult.npy'}", f"svd={out / 'svd.npy'}", "--output", str(out / "likeness.json"),
                "--sample", "20", "--per-bin", "40"])
    assert set(json.loads((out / "likeness.json").read_text())["vectors"]) == {"distmult", "svd"}
    probe.main(["lookup", "--inputs-dir", str(inputs_dir), "--vectors", str(out / "distmult.npy"), "--output-dir", str(out / "lookup"), "--num-candidates", "10"])
    assert (out / "lookup" / "k5_p1.npz").exists()
    evaluate_checkpoint(inputs_dir, distmult_run, "valid", torch.device("cpu"), num_candidates=10, seed=0, limit=None, ranks_output=out / "ranks.npz")
    probe.main(["relations", "--inputs-dir", str(inputs_dir), "--ranks", f"distmult={out / 'ranks.npz'}", f"lookup={out / 'lookup' / 'k5_p1.npz'}", "--output", str(out / "relations.json"),
                "--num-candidates", "10"])
    assert set(json.loads((out / "relations.json").read_text())["mrr"]) == {"distmult", "lookup"}
    probe.main(["direction", "--inputs-dir", str(inputs_dir), "--checkpoints", f"distmult={distmult_run}", "--output", str(out / "direction.json")])
    assert json.loads((out / "direction.json").read_text())["models"]["distmult"]["ties"] > 0.9
    assert "edges_asked" in capsys.readouterr().out
    with pytest.raises(ValueError, match="NAME=PATH"):
        probe.main(["relations", "--inputs-dir", str(inputs_dir), "--ranks", "nopath", "--output", str(out / "x.json")])
