import inspect
import json

import numpy as np
import pytest
import torch

from cleangat import evaluate, similarity
from cleangat.graph_data import KnownTriples, RelationPools, Triples, load_inputs
from cleangat.model import GATLinkPredictor, ModelConfig
from cleangat.relation_scores import neighbourhoods
from cleangat.similarity import (
    GRID,
    VARIANTS,
    averages,
    columns_of,
    grid_bin,
    incidence,
    load_edges,
    look_up,
    main,
    merge,
    overlaps,
    pack,
    ranks_from_support,
    replay_candidates,
    run_shard,
    shard_queries,
    summarise,
)
from cleangat.twins import jaccard
from tests.conftest import write_inputs

CANDIDATES = 30


def _triples(rows):
    src, rel, dst = (np.array(column, dtype=np.int64) for column in zip(*rows))
    return Triples(src, rel, dst)


def _run(triples, num_nodes, num_relations, num_shards=1, **kwargs):
    kwargs.setdefault("num_candidates", CANDIDATES)
    shards = [run_shard(triples, num_nodes, num_relations, "valid", shard, num_shards, **kwargs) for shard in range(num_shards)]
    return merge(shards, len(triples["valid"]) if kwargs.get("limit") is None else kwargs["limit"])


# --------------------------------------------------------------------------- loading and the incidence matrix


def test_load_edges_agrees_with_load_inputs(inputs_dir):
    triples, num_nodes, num_relations = load_edges(inputs_dir)
    inputs = load_inputs(inputs_dir)
    assert (num_nodes, num_relations) == (inputs.num_nodes, inputs.num_relations)
    for name, part in inputs.triples.items():
        assert all(np.array_equal(getattr(part, f), getattr(triples[name], f)) for f in ("src", "rel", "dst"))


def test_load_edges_rejects_endpoints_outside_the_nodes_and_unknown_splits(inputs_dir):
    with np.load(inputs_dir / "edges.npz") as saved:
        edges = {key: saved[key].copy() for key in saved.files}
    np.savez(inputs_dir / "edges.npz", **(edges | {"src": np.where(np.arange(len(edges["src"])) == 0, 10_000, edges["src"])}))
    with pytest.raises(ValueError, match="outside"):
        load_edges(inputs_dir)
    np.savez(inputs_dir / "edges.npz", **(edges | {"split": np.full_like(edges["split"], 7)}))
    with pytest.raises(ValueError, match="Unknown split"):
        load_edges(inputs_dir)


def test_incidence_holds_the_neighbourhoods_relation_scores_builds(inputs_dir):
    triples, num_nodes, _ = load_edges(inputs_dir)
    a, codes = incidence(triples["train"], num_nodes)
    ptr, code = neighbourhoods(triples["train"], num_nodes)
    for node in range(num_nodes):
        assert sorted(codes[a[node].indices].tolist()) == sorted(code[ptr[node] : ptr[node + 1]].tolist())
    assert (a.data == 1).all()


def test_a_repeated_training_edge_is_one_entry():
    a, _ = incidence(_triples([(0, 0, 1), (0, 0, 1), (2, 0, 1)]), 3)
    assert a.toarray().max() == 1 and a.sum() == 4


def test_columns_of_marks_entries_no_node_has():
    codes = np.array([3, 8, 20])
    assert columns_of(codes, np.array([8, 4, 20, 99])).tolist() == [1, -1, 2, -1]


def test_overlaps_are_the_jaccard_overlaps_twins_computes(inputs_dir):
    triples, num_nodes, _ = load_edges(inputs_dir)
    a, _ = incidence(triples["train"], num_nodes)
    ptr, code = neighbourhoods(triples["train"], num_nodes)
    nodes = np.array([5, 0, 17, 40])
    row, lookalike, overlap = overlaps(a, a.T.tocsr(), np.diff(a.indptr), nodes, 0.0)
    assert (np.diff(row) >= 0).all() and (lookalike != nodes[row]).all()
    found = {(int(nodes[i]), int(n)): j for i, n, j in zip(row, lookalike, overlap)}
    for node in nodes:
        for other in range(num_nodes):
            if other == node or ptr[node] == ptr[node + 1] or ptr[other] == ptr[other + 1]:
                continue
            expected = jaccard(ptr, code, int(node), other)
            assert found.get((int(node), other), 0.0) == pytest.approx(expected)
    floor = 0.1
    row, lookalike, overlap = overlaps(a, a.T.tocsr(), np.diff(a.indptr), nodes, floor)
    assert len(overlap) == sum(j >= floor for j in found.values()) and (overlap >= floor).all()


def test_grid_bin_is_the_highest_threshold_reached():
    grid = np.array([0.0, 0.1, 0.5, 1.0])
    assert grid_bin(np.array([0.05, 0.1, 0.3, 0.5, 0.99, 1.0]), grid).tolist() == [0, 1, 1, 2, 2, 3]
    # an overlap that is a fraction lands on the threshold written as a decimal
    assert grid_bin(np.array([3 / 10, 1 / 5, 3 / 20]), np.array([0.15, 0.2, 0.3])).tolist() == [2, 1, 0]


def test_look_up_returns_zero_for_absent_keys():
    keys, values = np.array([2, 5, 9]), np.array([1.5, 2.5, 3.5])
    assert look_up(keys, values, np.array([[5, 4], [9, 100]])).tolist() == [[2.5, 0.0], [3.5, 0.0]]
    assert look_up(np.zeros(0, dtype=np.int64), np.zeros(0), np.array([1, 2])).tolist() == [0.0, 0.0]


def test_pack_fills_runs_up_to_the_budget_and_lets_a_large_item_go_alone():
    assert pack(np.array([1, 1, 1, 5, 1, 1]), 3) == [(0, 3), (3, 4), (4, 6)]
    assert pack(np.array([]), 3) == []
    assert pack(np.array([0, 0]), 3) == [(0, 2)]


# --------------------------------------------------------------------------- ranking


def test_ranks_from_support_puts_an_unsupported_true_node_below_every_supported_candidate():
    count = np.array([[[0], [2], [0], [0], [1]]])  # the true node and four candidates, one threshold
    total = count * 0.5
    ranks = [ranks_from_support(count, total, total**2, np.zeros((1, 5), dtype=bool), np.array([tie]))[0, :, 0] for tie in (0.0, 0.4, 0.99)]
    # two candidates are supported; the true node ties with the other two
    assert [r.tolist() for r in ranks] == [[3] * len(VARIANTS), [4] * len(VARIANTS), [5] * len(VARIANTS)]


def test_ranks_from_support_grades_and_filters():
    count = np.array([[[1], [3], [1], [5]]])
    total = np.array([[[0.9], [0.6], [0.2], [5.0]]])
    filtered = np.array([[False, False, False, True]])  # the strongest candidate is a known true edge
    ranks = ranks_from_support(count, total, total**2, filtered, np.array([0.0]))[0, :, 0]
    # any: ties with both left; count: one better and one tie; sums: the true node leads
    assert dict(zip(VARIANTS, ranks.tolist())) == {"any": 1, "count": 2, "sum": 1, "sum_squared": 1}
    last = ranks_from_support(count, total, total**2, filtered, np.array([0.99]))[0, :, 0]
    assert dict(zip(VARIANTS, last.tolist())) == {"any": 3, "count": 3, "sum": 1, "sum_squared": 1}


def test_sums_that_differ_only_in_rounding_tie():
    count = np.ones((1, 2, 1), dtype=np.int64)
    total = np.array([[[0.1 + 0.2 + 0.3], [0.3 + 0.2 + 0.1]]])
    assert total[0, 0, 0] != total[0, 1, 0]
    ranks = [ranks_from_support(count, total, total, np.zeros((1, 2), dtype=bool), np.array([tie]))[0, 2, 0] for tie in (0.0, 0.9)]
    assert ranks == [1, 2]


def test_the_replay_draws_the_candidates_and_ties_of_the_gat_evaluation(inputs_dir):
    """A scorer that ties everything is ranked by the tie numbers alone, and rivals depend on the candidates alone."""
    inputs = load_inputs(inputs_dir)
    valid = inputs.triples["valid"]
    pools = RelationPools.from_train(inputs.triples["train"], inputs.num_relations)
    known = KnownTriples.from_triples(list(inputs.triples.values()), inputs.num_nodes, inputs.num_relations)

    class Constant(GATLinkPredictor):
        def score(self, h_src, h_dst, rel):
            return torch.zeros(len(rel))

    model = Constant(ModelConfig(in_dim=inputs.feature_dim, num_relations=inputs.num_relations, hidden=8, heads=2, layers=1))
    batch = 16  # several batches, so the order of draws across batches is tested
    gat = evaluate.ranking_metrics(evaluate.embedding_scorer(model, torch.zeros(inputs.num_nodes, 8)), valid, pools, known, np.random.default_rng(3),
                                   num_candidates=CANDIDATES, batch_size=batch)
    seen = 0
    for start, stop, corrupt_object, candidates, tie in replay_candidates(valid, pools, np.random.default_rng(3), CANDIDATES, batch):
        true = (valid.dst if corrupt_object else valid.src)[start:stop]
        fixed = (valid.src if corrupt_object else valid.dst)[start:stop, None].repeat(CANDIDATES - 1, axis=1)
        rel = valid.rel[start:stop, None].repeat(CANDIDATES - 1, axis=1)
        is_true = known.contains(*((fixed, rel, candidates) if corrupt_object else (candidates, rel, fixed)))
        rivals = (CANDIDATES - 1) - (is_true | (candidates == true[:, None])).sum(axis=1)
        side = 0 if corrupt_object else 1
        assert np.array_equal(rivals, gat.rivals[start:stop, side])
        assert np.array_equal(1 + (tie * (rivals + 1)).astype(np.int64), gat.ranks[start:stop, side])
        seen += stop - start
    assert seen == 2 * len(valid)


def test_the_batch_size_replayed_is_the_evaluation_default():
    assert similarity.EVALUATE_BATCH == inspect.signature(evaluate.ranking_metrics).parameters["batch_size"].default
    assert similarity.MIN_RELATION_TRIPLES == evaluate.MIN_RELATION_TRIPLES
    assert similarity.DEFAULT_NUM_CANDIDATES == evaluate.DEFAULT_NUM_CANDIDATES


def test_shard_queries_cover_every_query_once_and_filter_known_edges(inputs_dir):
    triples, num_nodes, num_relations = load_edges(inputs_dir)
    pools = RelationPools.from_train(triples["train"], num_relations)
    known = KnownTriples.from_triples(list(triples.values()), num_nodes, num_relations)
    valid = triples["valid"]
    parts = [shard_queries(valid, pools, known, np.random.default_rng(0), CANDIDATES, shard, 4) for shard in range(4)]
    place = np.concatenate([p["edge"] * 2 + p["side"] for p in parts])
    assert sorted(place.tolist()) == list(range(2 * len(valid)))
    for shard, p in enumerate(parts):
        assert (p["node"] % 4 == shard).all()
        fixed = np.where(p["side"] == 0, valid.src[p["edge"]], valid.dst[p["edge"]])
        true = np.where(p["side"] == 0, valid.dst[p["edge"]], valid.src[p["edge"]])
        assert np.array_equal(p["node"], fixed) and np.array_equal(p["nodes"][:, 0], true)
        assert not p["filtered"][:, 0].any()
        for q in range(len(p["edge"])):
            for c in range(1, CANDIDATES):
                s, o = (fixed[q], p["nodes"][q, c]) if p["side"][q] == 0 else (p["nodes"][q, c], fixed[q])
                is_known = bool(known.contains(np.array([s]), np.array([p["rel"][q]]), np.array([o]))[0])
                assert p["filtered"][q, c] == (is_known or p["nodes"][q, c] == true[q])
    empty = shard_queries(valid.take(np.zeros(0, dtype=np.int64)), pools, known, np.random.default_rng(0), CANDIDATES, 0, 1)
    assert empty["nodes"].shape == (0, CANDIDATES) and len(empty["edge"]) == 0


def _reference(triples, num_nodes, num_relations, seed=0):
    """The same ranks, support and literal counts from sets and loops."""
    train, valid = triples["train"], triples["valid"]
    hood = [set() for _ in range(num_nodes)]
    for s, r, o in zip(train.src.tolist(), train.rel.tolist(), train.dst.tolist()):
        hood[s].add((r, 0, o))
        hood[o].add((r, 1, s))
    like = {}
    for a in range(num_nodes):
        for b in range(num_nodes):
            shared = len(hood[a] & hood[b])
            if a != b and shared:
                like[a, b] = shared / len(hood[a] | hood[b])
    pools = RelationPools.from_train(train, num_relations)
    known = KnownTriples.from_triples(list(triples.values()), num_nodes, num_relations)
    queries = shard_queries(valid, pools, known, np.random.default_rng(seed), CANDIDATES, 0, 1)
    shape = (len(valid), 2, len(VARIANTS), len(GRID))
    ranks, true_support, best = np.zeros(shape, dtype=np.int64), np.zeros((len(valid), 2, len(GRID)), dtype=bool), np.zeros((len(valid), 2))
    for q in range(len(queries["edge"])):
        edge, side, node, rel = (int(queries[key][q]) for key in ("edge", "side", "node", "rel"))
        supporters = [[like[node, n] for n in range(num_nodes) if (node, n) in like and (rel, side, int(c)) in hood[n]] for c in queries["nodes"][q]]
        best[edge, side] = max(supporters[0], default=0.0)
        for k, threshold in enumerate(GRID):
            at = [[j for j in found if j >= threshold] for found in supporters]
            scores = [[float(len(f) > 0) for f in at], [float(len(f)) for f in at], [round(sum(f), 9) for f in at], [round(sum(j * j for j in f), 9) for f in at]]
            true_support[edge, side, k] = len(at[0]) > 0
            for v, score in enumerate(scores):
                rivals = [s for s, out in zip(score[1:], queries["filtered"][q, 1:]) if not out]
                ties = sum(s == score[0] for s in rivals)
                ranks[edge, side, v, k] = 1 + sum(s > score[0] for s in rivals) + int(queries["tie"][q] * (ties + 1))
    # the literal rule, over every node
    held = {name: {(s, r, 0, o) for s, r, o in zip(t.src.tolist(), t.rel.tolist(), t.dst.tolist())} | {(o, r, 1, s) for s, r, o in zip(t.src.tolist(), t.rel.tolist(), t.dst.tolist())}
            for name, t in triples.items() if name != "train"}
    predicted, hits = np.zeros(len(GRID), dtype=np.int64), {name: np.zeros(len(GRID), dtype=np.int64) for name in held}
    for k, threshold in enumerate(GRID):
        for node in range(num_nodes):
            handed = set().union(*[hood[n] for n in range(num_nodes) if like.get((node, n), -1.0) >= threshold]) - hood[node]
            predicted[k] += len(handed)
            for name in held:
                hits[name][k] += sum((node, *entry) in held[name] for entry in handed)
    return ranks, true_support, best, predicted, hits


@pytest.mark.parametrize("num_shards", [1, 3])
def test_run_shard_matches_a_reference_built_from_sets(tmp_path, num_shards):
    # few nodes and many edges, so nodes overlap and candidates are supported
    triples, num_nodes, num_relations = load_edges(write_inputs(tmp_path / "dense", num_nodes=24, num_relations=2, num_edges=260, seed=1))
    ranks, true_support, best, predicted, hits = _reference(triples, num_nodes, num_relations)
    # small budgets, so nodes are split over several chunks, blocks and query batches
    merged = _run(triples, num_nodes, num_relations, num_shards, overlap_budget=200, support_budget=300, query_batch=3)
    assert np.array_equal(merged["rank"], ranks)
    assert np.array_equal(merged["true_support"], true_support)
    assert np.allclose(merged["best_overlap"], best)
    # cumulative from the top threshold down, as summarise reads them
    assert np.array_equal(merged["predicted"][::-1].cumsum()[::-1], predicted)
    for name in hits:
        assert np.array_equal(merged[f"hits_{name}"][::-1].cumsum()[::-1], hits[name])
        assert merged[f"total_{name}"] == 2 * len(triples[name])
    assert true_support[:, :, 0].mean() > 0.3 and len(np.unique(ranks)) > 5  # the comparison is not vacuous
    assert predicted[0] > predicted[4] > 0 and hits["valid"][0] > hits["valid"][4] > 0


def test_results_do_not_depend_on_the_budgets_or_the_sharding(inputs_dir):
    triples, num_nodes, num_relations = load_edges(inputs_dir)
    one = _run(triples, num_nodes, num_relations)
    other = _run(triples, num_nodes, num_relations, 5, overlap_budget=50, support_budget=50, query_batch=2)
    assert set(one) == set(other)
    for key in one:
        assert np.array_equal(one[key], other[key]), key


def test_a_node_gets_the_edge_of_its_look_alike_and_nothing_without_one():
    # Node 1 has everything node 0 has plus the edge held out for 0, so they overlap by 2/3; 9 and 10 resemble nothing.
    train = [(0, 0, 5), (0, 0, 6), (1, 0, 5), (1, 0, 6), (1, 1, 7), (2, 1, 8), (3, 1, 4), (9, 0, 11), (12, 1, 10)]
    valid = [(0, 1, 7), (9, 1, 10)]
    triples = {"train": _triples(train), "valid": _triples(valid), "test": _triples([(2, 0, 5)])}
    merged = _run(triples, 13, 2, num_candidates=40)
    reached = np.array(GRID) <= 2 / 3
    # (0, 1, ?): node 1 has (1, 1, 7), so 7 is the only supported tail up to a threshold of 2/3, and unsupported above it
    assert (merged["rank"][0, 0][:, reached] == 1).all()
    assert np.array_equal(merged["true_support"][0, 0], reached)
    assert merged["best_overlap"][0, 0] == pytest.approx(2 / 3)
    assert (merged["supported_rivals"] == 0).all()
    # (?, 1, 7): 7 would need a look-alike that node 0 points to, and has none
    assert not merged["true_support"][0, 1].any() and merged["best_overlap"][0, 1] == 0.0
    # (9, 1, ?) and (?, 1, 10): no look-alike has the edge
    assert not merged["true_support"][1].any()
    # the rule hands out one new entry in the whole graph: 7 to node 0, at the highest threshold 2/3 reaches. It is the held-out edge.
    expected = np.zeros(len(GRID), dtype=np.int64)
    expected[GRID.index(0.6)] = 1
    assert np.array_equal(merged["predicted"], expected) and np.array_equal(merged["hits_valid"], expected)
    assert merged["hits_test"].sum() == 0 and merged["total_test"] == 2


def test_a_node_with_no_training_edge_is_ranked_at_random_not_skipped():
    train = [(0, 0, 1), (2, 0, 1), (3, 0, 4)]
    triples = {"train": _triples(train), "valid": _triples([(5, 0, 1)]), "test": _triples([(0, 0, 4)]).take(np.zeros(0, dtype=np.int64))}
    merged = _run(triples, 6, 1, num_candidates=10)
    assert (merged["rank"] >= 1).all() and not merged["true_support"][0, 0].any()
    # ranking the subject of (?, 0, 1): node 5 has no neighbourhood, and the other subjects of 1 are known true edges or supported
    assert merged["rivals"].shape == (1, 2)


def test_a_limit_ranks_the_sample_the_evaluation_would(inputs_dir):
    triples, num_nodes, num_relations = load_edges(inputs_dir)
    limit = 12
    merged = _run(triples, num_nodes, num_relations, 2, limit=limit, seed=4)
    ranked = similarity.ranked_triples(triples, "valid", 4, limit)
    picked = triples["valid"].take(np.random.default_rng(4).choice(len(triples["valid"]), size=limit, replace=False))
    assert np.array_equal(ranked.src, picked.src) and merged["rank"].shape[0] == limit
    assert len(similarity.ranked_triples(triples, "valid", 4, None)) == len(triples["valid"])


def test_merge_refuses_missing_or_repeated_shards(inputs_dir):
    triples, num_nodes, num_relations = load_edges(inputs_dir)
    shards = [run_shard(triples, num_nodes, num_relations, "valid", shard, 2, num_candidates=CANDIDATES) for shard in range(2)]
    with pytest.raises(ValueError, match="expected"):
        merge(shards[:1], len(triples["valid"]))
    with pytest.raises(ValueError, match="distinct"):
        merge([shards[0], shards[0], shards[1]][:2] if len(shards[0]["edge"]) == len(shards[1]["edge"]) else [shards[0]] * 2, len(shards[0]["edge"]))


# --------------------------------------------------------------------------- averages and the sweep


def test_averages_weigh_edges_or_relations_and_leave_relations_out():
    # relation 0: three triples all ranked first; relation 1: one triple ranked 4th and 2nd; relation 2: one ranked 10th
    ranks = np.array([[1, 1], [1, 1], [1, 1], [4, 2], [10, 10]], dtype=np.float64)
    rel = np.array([0, 0, 0, 1, 2])
    out = averages(ranks, rel, np.array([0]), min_triples=1)
    assert out["mrr"]["edge"] == pytest.approx((3 + 0.375 + 0.1) / 5)
    assert out["mrr"]["relation"] == pytest.approx((1 + 0.375 + 0.1) / 3)
    assert out["mrr"]["edge_without_excluded"] == pytest.approx((0.375 + 0.1) / 2)
    assert out["mrr"]["relation_without_excluded"] == pytest.approx((0.375 + 0.1) / 2)
    assert out["hits_at_1"]["edge"] == pytest.approx(0.6) and out["hits_at_10"]["edge"] == 1.0
    assert out["per_relation_mrr"] == {"0": 1.0, "1": pytest.approx(0.375), "2": pytest.approx(0.1)}
    # a relation with too few triples counts in the edge average and not in the relation average
    few = averages(ranks, rel, np.zeros(0, dtype=np.int64), min_triples=2)
    assert few["relations"] == 1 and few["mrr"]["relation"] == 1.0 and few["mrr"]["edge"] == out["mrr"]["edge"]


def test_averages_of_nothing_are_none():
    out = averages(np.zeros((0, 2)), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    assert out["mrr"] == {"edge": None, "edge_without_excluded": None, "relation": None, "relation_without_excluded": None}


def test_summarise_reports_every_threshold_with_cumulative_precision_and_recall(inputs_dir):
    triples, num_nodes, num_relations = load_edges(inputs_dir)
    merged = _run(triples, num_nodes, num_relations)
    summary = summarise(merged, triples["valid"].rel, np.array([0]), "valid")
    rows = summary["thresholds"]
    assert [row["threshold"] for row in rows] == list(GRID) and summary["triples"] == len(triples["valid"])
    assert all(set(VARIANTS) <= set(row) for row in rows)
    # lowering the threshold only adds look-alikes
    for lower, higher in zip(rows, rows[1:]):
        assert lower["predicted"] >= higher["predicted"] and lower["recall"] >= higher["recall"]
        assert lower["true_supported"] >= higher["true_supported"] and lower["any_supported"] >= higher["any_supported"]
    assert all(row["any_supported"] >= row["true_supported"] for row in rows)
    first = rows[0]
    hits = merged["hits_valid"].sum() + merged["hits_test"].sum()
    assert first["precision"] == pytest.approx(hits / merged["predicted"].sum())
    assert first["recall"] == pytest.approx(merged["hits_valid"].sum() / (2 * len(triples["valid"])))
    assert first["sum"]["mrr"]["edge"] == pytest.approx((1 / merged["rank"][:, :, VARIANTS.index("sum"), 0]).mean())
    json.dumps(summary)
    empty = dict(merged, predicted=np.zeros_like(merged["predicted"]))
    assert summarise(empty, triples["valid"].rel, np.array([0]), "valid")["thresholds"][0]["precision"] is None


def test_cli_runs_shards_and_merges_them(inputs_dir, tmp_path, capsys):
    shards = tmp_path / "shards"
    common = ["--inputs-dir", str(inputs_dir), "--shards-dir", str(shards), "--num-shards", "2", "--num-candidates", str(CANDIDATES)]
    for shard in range(2):
        main(["run", *common, "--shard", str(shard)])
    main(["merge", *common, "--output", str(tmp_path / "ranks.npz"), "--summary", str(tmp_path / "summary.json"), "--exclude-relations", "treats"])
    assert "best edge-averaged MRR" in capsys.readouterr().out
    triples, num_nodes, num_relations = load_edges(inputs_dir)
    expected = _run(triples, num_nodes, num_relations)
    with np.load(tmp_path / "ranks.npz") as saved:
        assert np.array_equal(saved["rank"], expected["rank"]) and np.array_equal(saved["src"], triples["valid"].src)
        assert saved["grid"].tolist() == list(GRID)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["excluded_relations"] == ["treats"] and summary["variants"] == list(VARIANTS)
    assert summary["thresholds"][0]["sum"]["relations_without_excluded"] <= summary["thresholds"][0]["sum"]["relations"]
    with pytest.raises(ValueError, match="--shard"):
        main(["run", *common, "--shard", "2"])
    with pytest.raises(FileNotFoundError):
        main(["merge", "--inputs-dir", str(inputs_dir), "--shards-dir", str(shards), "--num-shards", "3", "--output", str(tmp_path / "x.npz"),
              "--summary", str(tmp_path / "x.json")])


def test_ranking_on_another_graph_takes_its_edges_and_candidates_and_keeps_the_look_alikes(inputs_dir):
    from cleangat.graph_data import triples_without_nodes

    triples, num_nodes, num_relations = load_edges(inputs_dir)
    excluded = np.arange(0, 15)
    thinned = triples_without_nodes(triples, excluded, num_nodes, num_relations)
    assert 0 < len(thinned["valid"]) < len(triples["valid"])
    same = run_shard(triples, num_nodes, num_relations, "valid", 0, 1, num_candidates=CANDIDATES, ranked_from=triples)
    assert np.array_equal(same["rank"], run_shard(triples, num_nodes, num_relations, "valid", 0, 1, num_candidates=CANDIDATES)["rank"])
    # look-alikes from the whole graph, ranked on the thinned graph's edges against its candidates
    across = merge([run_shard(triples, num_nodes, num_relations, "valid", 0, 1, num_candidates=CANDIDATES, ranked_from=thinned)], len(thinned["valid"]))
    # the thinned graph alone: the same edges and the same candidates, so the same number of rivals, but fewer look-alikes
    alone = merge([run_shard(thinned, num_nodes, num_relations, "valid", 0, 1, num_candidates=CANDIDATES)], len(thinned["valid"]))
    assert np.array_equal(across["rivals"], alone["rivals"])
    assert across["true_support"][:, :, 0].sum() > alone["true_support"][:, :, 0].sum()
    # and they are the candidates the GAT evaluation draws when it leaves the same nodes out of the ranking
    pools = RelationPools.from_train(thinned["train"], num_relations)
    known = KnownTriples.from_triples(list(triples.values()), num_nodes, num_relations)
    score = lambda src, rel, dst: torch.zeros(len(src))
    metrics = evaluate.ranking_metrics(score, thinned["valid"], pools, known, np.random.default_rng(0), num_candidates=CANDIDATES)
    assert np.array_equal(metrics.rivals, across["rivals"])


def test_cli_leaves_nodes_out_of_the_graph_or_of_the_ranking(inputs_dir, tmp_path):
    from cleangat.graph_data import triples_without_nodes

    np.save(tmp_path / "excluded.npy", np.arange(0, 15))
    triples, num_nodes, num_relations = load_edges(inputs_dir)
    thinned = triples_without_nodes(triples, np.arange(0, 15), num_nodes, num_relations)
    saved = {}
    for option in ("--exclude-nodes", "--candidates-exclude-nodes"):
        common = ["--inputs-dir", str(inputs_dir), "--shards-dir", str(tmp_path / option), "--num-shards", "1", "--num-candidates", str(CANDIDATES),
                  option, str(tmp_path / "excluded.npy")]
        main(["run", *common, "--shard", "0"])
        main(["merge", *common, "--output", str(tmp_path / f"{option}.npz"), "--summary", str(tmp_path / f"{option}.json")])
        with np.load(tmp_path / f"{option}.npz") as ranks:
            saved[option] = {key: ranks[key] for key in ("src", "dst", "rank", "rivals", "true_support")}
        assert np.array_equal(saved[option]["src"], thinned["valid"].src) and np.array_equal(saved[option]["dst"], thinned["valid"].dst)
    assert np.array_equal(saved["--exclude-nodes"]["rivals"], saved["--candidates-exclude-nodes"]["rivals"])
    alone = merge([run_shard(thinned, num_nodes, num_relations, "valid", 0, 1, num_candidates=CANDIDATES)], len(thinned["valid"]))
    assert np.array_equal(saved["--exclude-nodes"]["rank"], alone["rank"])
    assert saved["--candidates-exclude-nodes"]["true_support"].sum() > saved["--exclude-nodes"]["true_support"].sum()


def test_filter_reversed_drops_the_candidates_the_evaluation_drops(inputs_dir):
    triples, num_nodes, num_relations = load_edges(inputs_dir)
    train = triples["train"]
    usual = _run(triples, num_nodes, num_relations)
    dropped = _run(triples, num_nodes, num_relations, filter_reversed=True)
    pools = RelationPools.from_train(train, num_relations)
    known = KnownTriples.from_triples([*triples.values(), Triples(train.dst, train.rel, train.src)], num_nodes, num_relations)
    metrics = evaluate.ranking_metrics(lambda src, rel, dst: torch.zeros(len(src)), triples["valid"], pools, known, np.random.default_rng(0), num_candidates=CANDIDATES)
    assert np.array_equal(metrics.rivals, dropped["rivals"])
    assert (dropped["rivals"] <= usual["rivals"]).all() and dropped["rivals"].sum() < usual["rivals"].sum()
    assert (dropped["rank"] <= usual["rank"][:, :, :, :]).all(), "removing rivals cannot make a rank worse"
