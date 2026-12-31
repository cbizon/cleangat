"""Rule counts against a brute-force count, and rule ranks against ``cleangat.evaluate``, on small random graphs."""

import json
from itertools import product

import numpy as np
import pytest
import torch
from scipy import sparse

from cleangat import path_rules
from cleangat.evaluate import ranking_metrics
from cleangat.graph_data import KnownTriples, RelationPools, Triples
from cleangat.kge import build_kge

N, R = 30, 4


def random_graph(seed=0, edges=260):
    """A random typed multigraph split like ROBOKOP, self-loops included."""
    rng = np.random.default_rng(seed)
    key = np.unique(rng.integers(0, N * R * N, edges))
    rng.shuffle(key)
    src, rel, dst = key // (R * N), key // N % R, key % N
    split = np.where(np.arange(len(key)) < 0.7 * len(key), 0, np.where(np.arange(len(key)) < 0.85 * len(key), 1, 2))
    return {name: Triples(src[split == i], rel[split == i], dst[split == i]) for i, name in enumerate(("train", "valid", "test"))}


def brute_force(triples):
    """The counts of ``count_shard`` from their definition, one pair at a time."""
    edge = {name: {(s, r, o) for s, r, o in zip(t.src.tolist(), t.rel.tolist(), t.dst.tolist()) if s != o} for name, t in triples.items()}
    train = edge["train"]
    step = {(s, 2 * r, o) for s, r, o in train} | {(o, 2 * r + 1, s) for s, r, o in train}
    after = {}
    for x, a, z in step:
        after.setdefault((x, a), set()).add(z)
    subject = lambda x, r: sum((x, r, o) in train for o in range(N))
    object_ = lambda y, r: sum((s, r, y) in train for s in range(N))
    subjects = np.array([[subject(x, r) for r in range(R)] for x in range(N)])
    objects = np.array([[object_(y, r) for r in range(R)] for y in range(N)])
    out = {name: np.zeros((2 * R, 2 * R, R)) for name in path_rules.COUNTS}
    for x, a, b in product(range(N), range(2 * R), range(2 * R)):
        ends = {y for z in after.get((x, a), ()) for y in after.get((z, b), ())} - {x}
        for y, r in product(ends, range(R)):
            if any(e[0] == x and e[1] == r for part in edge.values() for e in part) and any(e[2] == y and e[1] == r for part in edge.values() for e in part):
                out["reach"][a, b, r] += 1
                for name in ("valid", "test"):
                    out[name][a, b, r] += (x, r, y) in edge[name]
            if subjects[x, r] and objects[y, r]:
                out["body"][a, b, r] += 1
                out["expected"][a, b, r] += subjects[x, r] * objects[y, r] / sum(e[1] == r for e in train)
                out["train"][a, b, r] += (x, r, y) in train
    return out


@pytest.mark.parametrize("budget", [1, 1e9])
def test_counts_match_the_definition(budget):
    triples = random_graph()
    counted = path_rules.count_shard(triples, N, R, budget=budget)
    for name, value in brute_force(triples).items():
        np.testing.assert_allclose(counted[name].reshape(2 * R, 2 * R, R), value, atol=1e-9, err_msg=name)


def test_shards_add_up():
    triples = random_graph(1)
    whole = path_rules.sparse_counts(path_rules.count_shard(triples, N, R))
    merged = path_rules.merge_counts([path_rules.sparse_counts(path_rules.count_shard(triples, N, R, i, 3)) for i in range(3)])
    for name in whole:
        np.testing.assert_allclose(merged[name], whole[name], err_msg=name)


@pytest.mark.parametrize("chunk", [1, 100])
def test_one_step_counts(chunk):
    # 0 and 1 are joined by relation 0 and, turned round, by relation 1; 2 and 3 by relation 0 only
    train = Triples(np.array([0, 1, 2]), np.array([0, 1, 0]), np.array([1, 0, 3]))
    held = Triples(np.array([4, 5]), np.array([0, 1]), np.array([5, 4]))
    counts = path_rules.one_step_counts({"train": train, "valid": held, "test": held.take(np.array([0]))}, 6, 2, chunk=chunk)
    at = lambda name, a, r: counts[name].reshape(4, 2)[a, r]
    assert at("train", 0, 0) == 2
    assert at("train", 1, 1) == 1 and at("train", 0, 1) == 0  # relation 0 walked backwards implies relation 1
    assert at("body", 1, 1) == 1  # 3 -> 2 is not counted: 3 is never a subject of relation 1
    assert at("valid", 1, 1) == 1 and at("test", 1, 1) == 0
    assert at("expected", 1, 1) == pytest.approx(1.0)


def test_closeness_finds_an_exact_composition():
    rng = np.random.default_rng(0)
    weights = rng.normal(size=(5, 64))
    weights[4] = 3 * weights[0] * weights[1]
    near = path_rules.closeness(weights)
    assert near.shape == (5, 5, 5)
    assert near[0, 1, 4] == pytest.approx(1.0) and np.argmax(near[..., 4]) in (1, 5)
    np.testing.assert_allclose(near, near.transpose(1, 0, 2))
    weights[4] /= 3
    assert path_rules.closeness(weights, "euclidean")[0, 1, 4] == pytest.approx(0.0, abs=1e-6)
    direct = -np.linalg.norm(weights[2] * weights[3] - weights[1])
    assert path_rules.closeness(weights, "euclidean")[2, 3, 1] == pytest.approx(direct)
    square = np.zeros(64)
    square[:2] = 1  # only the first two positions count in the composition
    composed = weights[0] * weights[1] * square
    assert path_rules.closeness(weights, node_square=square)[0, 1, 2] == pytest.approx(composed @ weights[2] / np.linalg.norm(composed) / np.linalg.norm(weights[2]))
    with pytest.raises(ValueError):
        path_rules.closeness(weights, "manhattan")
    assert path_rules.one_step_closeness(weights)[2, 2] == pytest.approx(1.0)


def test_node_types_rule_out_only_what_cannot_occur():
    triples = random_graph(2)
    kind = np.arange(N) % 3
    # keep edges that respect a schema: relation r joins type r % 3 to type (r + 1) % 3
    keep = {name: t.take(np.flatnonzero((kind[t.src] == t.rel % 3) & (kind[t.dst] == (t.rel + 1) % 3))) for name, t in triples.items()}
    possible = path_rules.type_possible(keep["train"], kind, R)
    body = path_rules.count_shard(keep, N, R)["body"].reshape(2 * R, 2 * R, R)
    assert possible[body > 0].all()
    assert possible[0, 2, 1] == False and possible[0, 2, 0] == False  # 0 -> 1 -> 2 ends on type 2, which is no object of relation 0 or 1's subject type  # noqa: E712
    assert possible[0, 2].sum() == 0 and possible[1, 0].sum() == 0
    assert possible[0, 1].sum() == 0  # there and back ends on the type it started from


def small_table(triples, min_support=1):
    counts = path_rules.sparse_counts(path_rules.count_shard(triples, N, R))
    return path_rules.rule_table(counts, R, np.full(R, 1000), min_support=min_support)


def test_rule_table_and_rates():
    triples = random_graph(3)
    table = small_table(triples, min_support=3)
    assert (table["train"] >= 3).all()
    np.testing.assert_allclose(table["confidence"], table["train"] / table["body"])
    rates = path_rules.rates(table, np.full(R, 100), np.full(R, 10), np.full(R, 600))
    held = table["valid"] + table["test"]
    np.testing.assert_allclose(rates["held_out_lift"], held / (table["reach"] - table["train"]) * 50)
    counts = path_rules.sparse_counts(path_rules.count_shard(triples, N, R))
    small = path_rules.rule_table(counts, R, np.array([1000, 1000, 1000, 5]), min_support=1)
    assert not ((small["r"] == 3) | (small["a"] // 2 == 3) | (small["b"] // 2 == 3)).any()


def test_top_rules_are_the_best_of_each_head():
    table = {"r": np.array([0, 1, 0, 0, 1])}
    score = np.array([0.1, 0.5, 0.9, 0.4, 0.2])
    chosen, place = path_rules.top_rules(table, score, 2, np.random.default_rng(0))
    assert chosen.tolist() == [2, 3, 1, 4] and place.tolist() == [0, 1, 0, 1]


def test_pair_paths_and_fit():
    triples = random_graph(8)
    train = path_rules.without_loops(triples["train"])
    dense = np.zeros((2 * R, N, N))
    dense[2 * train.rel, train.src, train.dst] = 1
    dense[1::2] = dense[::2].transpose(0, 2, 1)
    steps = {s: sparse.csr_matrix(dense[s]) for s in range(2 * R)}
    a, b, x, y = np.array([0, 3, 5]), np.array([1, 2, 6]), np.array([0, 4, 7, 9]), np.array([1, 5, 2, 8])
    expected = np.stack([(dense[i] @ dense[j])[x, y] for i, j in zip(a, b)], axis=1)
    np.testing.assert_allclose(path_rules.pair_paths(steps, a, b, x, y), expected)

    rng = np.random.default_rng(0)
    features = rng.normal(size=(5000, 3))
    label = (rng.random(5000) < 1 / (1 + np.exp(-(features @ [2.0, 0.0, -1.0] - 1)))).astype(float)
    np.testing.assert_allclose(path_rules.fit_logistic(features, label), [2.0, 0.0, -1.0], atol=0.15)


def test_fitted_weights_favour_the_rule_that_explains_the_relation():
    # relation 2 holds exactly where relation 0 then relation 1 leads; relation 3 is noise
    rng = np.random.default_rng(0)
    n = 200
    first, last = rng.integers(0, 40, 150), rng.integers(100, 200, 150)
    middle = np.arange(40, 40 + 50).repeat(3)
    noise = rng.integers(0, n, (2, 400))
    joined = {(s, o) for s, m in zip(first, middle) for o in last[middle == m]}
    s, o = np.array(sorted(joined)).T
    train = Triples(np.r_[first, middle, s, noise[0]], np.r_[np.zeros(150, int), np.ones(150, int), np.full(len(s), 2), np.full(400, 3)], np.r_[middle, last, o, noise[1]])
    rules = {2: {"a": np.array([0, 6]), "b": np.array([2, 7]), "weight": np.array([[0.9, 0.1], [0.0, 0.1]])}}
    fitted = path_rules.fit_rules({"train": train}, n, 4, rules, [2])[2]
    assert fitted[0, 0] > 1 > abs(fitted[0, 1]) and fitted[1, 0] == 0


def test_aggregate():
    paths = np.array([[1, 0], [0, 3], [2, 1], [0, 0]])
    weight = np.array([[0.5, 0.2], [0.0, 0.4]])
    best, noisy, by_paths, fitted = path_rules.aggregate(paths, weight, np.array([[-1.0, 2.0], [0, 0]]))[0]
    np.testing.assert_allclose(noisy, [-np.log(0.5), -np.log(0.8), -np.log(0.4), 0], atol=1e-6)
    assert best[2] > best[0] > best[1] > best[3] == 0  # the tie between 0 and 2 on the best rule goes to the one with more rules
    np.testing.assert_allclose(by_paths, [0.5 * np.log(2), 0.2 * np.log(4), 0.5 * np.log(3) + 0.2 * np.log(2), 0], atol=1e-6)
    np.testing.assert_allclose(fitted, [-np.log(2), 2 * np.log(4), -np.log(3) + 2 * np.log(2), 0], atol=1e-6)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return build_kge("distmult", N, R, 16, margin=9.0)


def predicted(triples, model, num_shards):
    table = small_table(triples)
    vectors, weights = model.node_emb.weight.detach().numpy(), model.rel_emb.weight.detach().numpy()
    sets = path_rules.rule_sets(table, weights)
    rules = path_rules.head_rules(table, sets, R)
    for r, weight in path_rules.fit_rules(triples, N, R, rules, list(rules)).items():
        rules[r]["fitted"] = weight
    parts = [path_rules.predict_shard(triples, N, R, "valid", rules, len(sets), vectors, weights, i, num_shards, num_candidates=20, budget=500) for i in range(num_shards)]
    return table, sets, path_rules.merge_ranks(parts, len(triples["valid"]))


def test_ranks_match_the_shared_protocol(model):
    triples = random_graph(4)
    table, sets, merged = predicted(triples, model, 3)
    known, pools = KnownTriples.from_triples(list(triples.values()), N, R), RelationPools.from_train(triples["train"], R)
    evaluate = lambda score: ranking_metrics(score, triples["valid"], pools, known, np.random.default_rng(0), num_candidates=20).ranks
    np.testing.assert_array_equal(merged["rank"][:, :, 0], evaluate(model))

    # the first set at its smallest size under "noisy_or", scored edge by edge from the rules themselves
    train = path_rules.without_loops(triples["train"])
    step = np.zeros((2 * R, N, N), dtype=int)
    step[2 * train.rel, train.src, train.dst] = 1
    step[1::2] = step[::2].transpose(0, 2, 1)
    rows, place = sets["counting"]
    score = np.zeros((R, N, N))
    for k in rows[place < path_rules.SET_SIZES[0]]:
        score[table["r"][k]] -= np.log1p(-table["train"][k] / (table["body"][k] + path_rules.UNSEEN)) * ((step[table["a"][k]] @ step[table["b"][k]]) > 0)
    score = torch.as_tensor(score.round(path_rules.SCORE_DECIMALS))
    column = 1 + path_rules.configurations(list(sets)).index(("counting", path_rules.SET_SIZES[0], "noisy_or"))
    np.testing.assert_array_equal(merged["rank"][:, :, column], evaluate(lambda s, r, o: score[r, s, o]))


def test_sharding_does_not_change_ranks(model):
    triples = random_graph(5)
    one, many = (predicted(triples, model, k)[2] for k in (1, 4))
    np.testing.assert_array_equal(one["rank"], many["rank"])
    np.testing.assert_array_equal(one["reached"], many["reached"])


def test_merge_ranks_refuses_a_missing_shard():
    part = {"edge": np.array([0]), "side": np.array([0]), "rank": np.ones((1, 2), dtype=np.int16), "reached": np.ones(1, dtype=bool)}
    with pytest.raises(ValueError, match="not ranked"):
        path_rules.merge_ranks([part], 1)


def test_commands_end_to_end(tmp_path, model, monkeypatch, capsys):
    monkeypatch.setattr(path_rules, "MIN_RELATION_EDGES", 1)
    monkeypatch.setattr(path_rules, "MIN_SUPPORT", 1)
    triples = random_graph(6)
    inputs, run = tmp_path / "inputs", tmp_path / "run"
    inputs.mkdir(), run.mkdir()
    join = lambda field: np.concatenate([getattr(t, field) for t in triples.values()])
    np.savez(inputs / "edges.npz", src=join("src"), dst=join("dst"), edge_type=join("rel"), split=np.repeat(np.arange(3, dtype=np.uint8), [len(t) for t in triples.values()]))
    np.save(inputs / "node_categories.npy", np.ones((N, 1), dtype=np.uint8))
    torch.save({"kind": "kge", "model_config": {"model": "distmult"}, "model_state": model.state_dict()}, run / "checkpoint_epoch_0001.pt")
    (run / "metrics.jsonl").write_text(json.dumps({"epoch": 1, "valid": {"mrr": 0.1}}) + "\n")
    np.save(tmp_path / "excluded.npy", np.array([0, 1]))
    common = ["--inputs-dir", str(inputs), "--num-shards", "2"]
    for shard in ("0", "1"):
        path_rules.main(["count", *common, "--shards-dir", str(tmp_path / "c"), "--shard", shard, "--exclude-nodes", str(tmp_path / "excluded.npy")])
        path_rules.main(["count", *common, "--shards-dir", str(tmp_path / "counts"), "--shard", shard])
    path_rules.main(["merge", *common, "--shards-dir", str(tmp_path / "counts"), "--output", str(tmp_path / "counts.npz")])
    counts = path_rules.load_arrays(tmp_path / "counts.npz")
    assert counts["edges_train"].sum() == len(triples["train"])
    assert counts["subjects"][0] == len({s for t in triples.values() for s in t.src[t.rel == 0].tolist()})
    model_and_counts = ["--counts", str(tmp_path / "counts.npz"), "--checkpoint-of", str(run)]
    for shard in ("0", "1"):
        path_rules.main(["fit", *common, "--shards-dir", str(tmp_path / "fit"), "--shard", shard, *model_and_counts])
    for shard in ("0", "1"):
        path_rules.main(["predict", *common, "--fitted-dir", str(tmp_path / "fit"), "--fitted-shards", "2", *model_and_counts, "--shards-dir", str(tmp_path / "ranks"), "--shard", shard, "--split", "test"])
    path_rules.main(["merge-ranks", *common, "--shards-dir", str(tmp_path / "ranks"), "--split", "test", "--output", str(tmp_path / "ranks.npz")])
    ranked = path_rules.load_arrays(tmp_path / "ranks.npz")
    assert ranked["rank"].shape == (len(triples["test"]), 2, 1 + 48 * (1 + len(path_rules.MIXES))) and (ranked["rank"] >= 1).all()
    with pytest.raises(FileNotFoundError):
        path_rules.shard_paths(tmp_path / "ranks", 3)
    torch.save({"kind": "gat"}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="not a DistMult"):
        path_rules.load_relation_weights(tmp_path / "other.pt")


def test_control_sets():
    table = small_table(random_graph(9))
    same = np.eye(R, dtype=bool)
    sets = path_rules.rule_sets(table, np.random.default_rng(0).normal(size=(R, 8)), "controls", same, per_head=5)
    assert tuple(sets) == path_rules.SET_NAMES["controls"]
    repeats = (table["a"] // 2 == table["r"]) | (table["b"] // 2 == table["r"])
    assert repeats[sets["repeats"][0]].all() and not repeats[sets["new"][0]].any() and len(sets["new"][0])
    assert set(sets["shuffled_1"][0]) != set(sets["shuffled_2"][0])


def test_fitted_weights_never_see_held_out_edges():
    """A held-out edge spared from being drawn as false would tell the fit which absent edges are true (the leak in the first DistMult runs)."""
    triples = random_graph(10)
    table = small_table(triples)
    rules = path_rules.head_rules(table, path_rules.rule_sets(table, np.random.default_rng(0).normal(size=(R, 8))), R)
    other = random_graph(11)
    changed = {"train": triples["train"], "valid": other["valid"], "test": other["test"]}
    before, after = (path_rules.fit_rules(t, N, R, rules, list(rules)) for t in (triples, changed))
    for r in rules:
        np.testing.assert_array_equal(before[r], after[r])
