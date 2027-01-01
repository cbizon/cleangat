import numpy as np
import pytest

from cleangat import similarity
from cleangat.candidate_support import (
    ENDS,
    NEAR,
    SCORERS,
    better_and_equal,
    collect,
    expected_reciprocal,
    first_drawn,
    main,
    run_shard,
    sample_edges,
    undirected_neighbours,
)
from cleangat.graph_data import KnownTriples, RelationPools, Triples
from cleangat.similarity import incidence, load_edges, shard_queries

CANDIDATES = 30


def test_first_drawn_marks_one_of_each_node():
    nodes = np.array([[3, 1, 3, 2, 1], [5, 5, 5, 5, 5]])
    assert first_drawn(nodes).tolist() == [[True, True, False, True, False], [True, False, False, False, False]]


def test_better_and_equal_counts_draws_and_distinct_nodes():
    nodes = np.array([[9, 1, 1, 2, 3, 4]])
    score = np.array([[2.0, 5.0, 5.0, 2.0, 1.0, 7.0]])
    filtered = np.array([[False, False, False, False, False, True]])
    # node 1 is better and drawn twice; node 2 is level; node 4 would be better but is a true answer
    assert better_and_equal(score, filtered, first_drawn(nodes)).tolist() == [[[2, 1], [1, 1]]]


def test_expected_reciprocal_is_the_mean_over_the_places_it_can_land():
    better, equal = np.array([0, 2, 4]), np.array([0, 0, 2])
    assert expected_reciprocal(better, equal) == pytest.approx([1.0, 1 / 3, (1 / 5 + 1 / 6 + 1 / 7) / 3])


def test_undirected_neighbours_joins_relations_and_directions():
    train = Triples(np.array([0, 1, 0]), np.array([0, 1, 1]), np.array([1, 0, 2]))
    assert undirected_neighbours(train, 3).toarray().tolist() == [[0, 1, 1], [1, 0, 0], [1, 0, 0]]


@pytest.fixture
def measured(inputs_dir):
    """Every validation edge of the fixture graph, with the copying ranks ``cleangat.similarity`` gives it."""
    triples, n, r = load_edges(inputs_dir)
    sampled = np.arange(len(triples["valid"]))
    shards = [run_shard(triples, n, r, sampled, shard, 3, num_candidates=CANDIDATES) for shard in range(3)]
    saved = similarity.merge([similarity.run_shard(triples, n, r, "valid", 0, 1, num_candidates=CANDIDATES)], len(sampled))
    valid = triples["valid"]
    copying = {"src": valid.src, "rel": valid.rel, "dst": valid.dst, "rivals": saved["rivals"],
               "ranks": saved["rank"][:, :, similarity.VARIANTS.index("sum_squared"), 0].astype(float)}
    return triples, n, r, sampled, shards, copying, saved


def test_collect_agrees_with_the_saved_copying_run(measured):
    triples, n, r, sampled, shards, copying, saved = measured
    out = collect(shards, sampled, triples["valid"], copying, saved["best_overlap"], {"model": copying}, n, r)
    near = similarity.GRID.index(NEAR)
    assert np.array_equal(out["near_supported"][:, :, 0], saved["supported_rivals"][:, :, near])
    assert np.array_equal(out["near_holders"] > 0, saved["true_support"][:, :, near])
    rank = saved["rank"][:, :, similarity.VARIANTS.index("sum_squared"), near]
    better, equal = (out["counts"][:, :, SCORERS.index("near"), k, 0] for k in (0, 1))
    assert ((rank >= better + 1) & (rank <= better + equal + 1)).all()
    assert np.array_equal(out["rank_model"], out["rank_copying"])


def test_support_from_the_answers_end_matches_a_direct_count(measured):
    triples, n, r, sampled, shards, copying, saved = measured
    train, valid = triples["train"], triples["valid"]
    a, _ = incidence(train, n)
    alike = (a @ a.T).toarray().astype(float)
    size = np.diag(alike)
    alike = np.divide(alike, size[:, None] + size[None, :] - alike, out=np.zeros_like(alike), where=alike > 0)
    np.fill_diagonal(alike, 0)
    linked = np.zeros((r, n, n))
    linked[train.rel, train.src, train.dst] = 1
    known = KnownTriples.from_triples(list(triples.values()), n, r)
    every = shard_queries(valid, RelationPools.from_train(train, r), known, np.random.default_rng(0), CANDIDATES, 0, 1)
    out = collect(shards, sampled, valid, copying, saved["best_overlap"], {}, n, r)
    for i in range(len(every["edge"])):
        kept, rel, nodes, side = every["node"][i], every["rel"][i], every["nodes"][i], every["side"][i]
        edge_to = linked[rel][kept] if side == 0 else linked[rel][:, kept]  # which nodes have the edge to the kept node
        held = linked[rel] if side == 0 else linked[rel].T
        for near in (False, True):
            weight = np.where(alike >= NEAR, alike, 0) ** 2 if near else alike**2
            answer, kept_side = weight[nodes] @ edge_to, weight[kept] @ held[:, nodes]
            for name, score in (("answer", answer), ("both", answer + kept_side)):
                score, usable = score.round(5), ~every["filtered"][i][1:]
                got = out["counts"][every["edge"][i], side, len(SCORERS) + ENDS.index(name + "_near" * near), :, 0]
                assert got.tolist() == [int(((score[1:] > score[0]) & usable).sum()), int(((score[1:] == score[0]) & usable).sum())]


def test_collect_rejects_ranks_of_other_candidates(measured):
    triples, n, r, sampled, shards, copying, saved = measured
    with pytest.raises(ValueError, match="do not match"):
        collect(shards, sampled, triples["valid"], copying | {"rivals": copying["rivals"] + 1}, saved["best_overlap"], {}, n, r)
    with pytest.raises(ValueError, match="each sampled edge once"):
        collect(shards[:2], sampled, triples["valid"], copying, saved["best_overlap"], {}, n, r)


def test_paths_and_popularity_match_a_direct_count(measured):
    triples, n, r, sampled, shards, *_ = measured
    train = triples["train"]
    beside = undirected_neighbours(train, n).toarray()
    rare = 1.0 / np.maximum(beside.sum(axis=1), 1)
    known = KnownTriples.from_triples(list(triples.values()), n, r)
    queries = shard_queries(triples["valid"], RelationPools.from_train(train, r), known, np.random.default_rng(0), CANDIDATES, 0, 3)
    for i in range(len(queries["edge"])):
        nodes, out = queries["nodes"][i], queries["filtered"][i]
        both = beside[queries["node"][i]] * beside[nodes]
        of_relation = np.unique(np.stack([train.src, train.rel, train.dst]), axis=1)
        popular = np.array([((of_relation[1] == queries["rel"][i]) & (of_relation[2 if queries["side"][i] == 0 else 0] == c)).sum() for c in nodes])
        for name, score in (("shared", both.sum(axis=1)), ("shared_rare", both @ rare), ("popular", popular)):
            score = np.round(score, 9)
            expected = [[int(((score[1:] > score[0]) & ~out[1:]).sum())], [int(((score[1:] == score[0]) & ~out[1:]).sum())]]
            assert shards[0]["counts"][i, SCORERS.index(name), :, :1].tolist() == expected


def test_main_runs_shards_and_collects_them(inputs_dir, tmp_path):
    triples, n, r = load_edges(inputs_dir)
    common = ["--inputs-dir", str(inputs_dir), "--shards-dir", str(tmp_path / "copying"), "--num-shards", "1"]
    similarity.main(["run", *common, "--shard", "0"])
    similarity.main(["merge", *common, "--output", str(tmp_path / "copying.npz"), "--summary", str(tmp_path / "summary.json")])
    ours = ["--inputs-dir", str(inputs_dir), "--shards-dir", str(tmp_path / "ours"), "--num-shards", "2"]
    for shard in range(2):
        main(["run", *ours, "--shard", str(shard)])
    ranks = np.load(tmp_path / "copying.npz")
    np.savez(tmp_path / "model.npz", src=ranks["src"], rel=ranks["rel"], dst=ranks["dst"], ranks=ranks["rank"][:, :, 3, 0].astype(float), rivals=ranks["rivals"])
    main(["collect", *ours, "--copying", str(tmp_path / "copying.npz"), "--ranks", f"rotate={tmp_path / 'model.npz'}", "--output", str(tmp_path / "out.npz")])
    with np.load(tmp_path / "out.npz") as out:
        sampled, uniform = sample_edges(triples["valid"], r)
        assert len(out["src"]) == len(sampled) and np.array_equal(out["uniform"], uniform)
        assert np.array_equal(out["rank_rotate"], out["rank_copying"])


def test_incidence_columns_count_the_nodes_that_hold_an_entry():
    train = Triples(np.array([0, 1, 1]), np.array([0, 0, 0]), np.array([2, 2, 0]))
    a, codes = incidence(train, 3)
    assert dict(zip(codes.tolist(), np.asarray(a.sum(axis=0)).ravel().tolist()))[2] == 2
