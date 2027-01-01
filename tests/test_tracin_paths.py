import numpy as np

from cleangat import middle_edge as me
from cleangat import tracin_paths as tp


def test_groups_split_nothing_to_copy_from_hardly_anything():
    assert tp.group_of(np.array([0.0, 0.01, 0.1, 0.3, 0.69, 0.7, 0.9, 1.0])).tolist() == [0, 1, -1, 2, 2, -1, 3, 3]


def test_accurate_edges_need_a_good_rank_from_both_ends_and_enough_rivals(tmp_path):
    ids = np.arange(4)
    np.savez(tmp_path / "r.npz", src=ids, rel=ids, dst=ids, ranks=np.array([[1, 3], [1, 4], [1, 1], [2, 2]]), rivals=np.array([[500, 100], [500, 500], [99, 500], [900, 900]]))
    edges = tp.accurate_edges([tmp_path / "r.npz", tmp_path / "r.npz"])
    assert edges["src"].tolist() == [0, 3, 0, 3] and edges["split"].tolist() == [0, 0, 1, 1]


def test_connections_count_direct_edges_and_two_step_paths():
    # 0 and 1 share 2 and 3; 0 and 4 are joined directly and share 3
    edges = np.array([(0, 2), (2, 1), (1, 3), (3, 0), (0, 4), (4, 3)])
    adj = me.adjacency(edges[:, 0], edges[:, 1], 6)
    found = tp.connections(adj, np.array([0, 0, 0]), np.array([1, 4, 5]), chunk=2)
    assert found["direct"].tolist() == [False, True, False] and found["two_step"].tolist() == [2, 1, 0]


def test_describe_shards_cover_every_edge_once(inputs_dir, tmp_path):
    from cleangat.graph_lookalikes import load_triples

    valid = load_triples(inputs_dir)["valid"]
    n = len(valid)
    np.savez(tmp_path / "ranks.npz", src=valid.src, rel=valid.rel, dst=valid.dst, ranks=np.ones((n, 2)), rivals=np.full((n, 2), 200))
    for shard in range(3):
        tp.main(["describe", "--inputs-dir", str(inputs_dir), "--ranks", str(tmp_path / "ranks.npz"), "--output-dir", str(tmp_path / "out"), "--shard", str(shard), "--shards", "3"])
    merged = tp.merge_shards(tmp_path / "out", 3)
    key = lambda s, r, o: sorted(zip(s.tolist(), r.tolist(), o.tolist()))
    assert key(merged["src"], merged["rel"], merged["dst"]) == key(valid.src, valid.rel, valid.dst)
    assert ((merged["similarity"] >= 0) & (merged["similarity"] <= 1)).all()


def test_half_of_credit_ignores_negative_scores():
    found = tp.half_of_credit(np.array([5.0, 3.0, 2.0, -9.0]))
    assert found == {"edges": 4, "positive": 3, "half": 1, "top_share": 0.5, "credit": 10.0}
    assert tp.half_of_credit(np.ones(10))["half"] == 5
    assert tp.half_of_credit(np.array([-1.0]))["half"] is None


def test_stratified_auc_compares_only_within_a_stratum():
    score, on = np.array([9.0, 8.0, 2.0, 1.0]), np.array([True, True, False, False])
    assert tp.stratified_auc(score, on, np.zeros(4)) == 1.0
    # within each stratum the path node is the lower one, though path nodes are higher overall
    score, on, stratum = np.array([9.0, 10.0, 1.0, 2.0, 8.0]), np.array([True, False, True, False, True]), np.array([0, 0, 1, 1, 2])
    assert tp.stratified_auc(score, on, stratum) == 0.0
    assert tp.stratified_auc(score, np.ones(5, dtype=bool), stratum) is None


def test_measure_finds_planted_paths(inputs_dir, tmp_path):
    from cleangat.graph_data import KnownTriples, Triples

    # S=0 and O=1 share 2 and 3, and are joined directly; 4 and 5 are at S only, 6 and 7 at O only; 4 and 6 are joined
    edges = np.array([(0, 0, 2), (0, 0, 3), (2, 1, 1), (3, 1, 1), (0, 0, 4), (0, 0, 5), (6, 1, 1), (7, 1, 1), (4, 1, 6), (0, 1, 1), (8, 2, 9)])
    train = Triples(*edges.T)
    rng = np.random.default_rng(0)
    model = me.KGE("rotate", rng.normal(size=(10, 4)), rng.normal(size=(10, 4)), rng.normal(size=(3, 4)), 2.0)
    adj = me.adjacency(train.src, train.dst, 10)
    row = tp.measure_prediction(model, train, adj, me.degrees(adj), KnownTriples.from_triples([train], 10, 3), 0, 2, 1, rng)
    assert row["two_step"] == 2 and row["direct"]["edges"] == 1 and row["direct"]["relations"] == [1] and row["direct"]["forward"] == [True]
    assert row["pairs"] == 16 and row["three_step_pairs"] == 1  # only 4 - 6
    assert row["k"] == 2 and set(row["joins"]) >= {"top", "random", "degree", "relation"}
    assert row["prefer_s"]["on_path"] == 2 and row["prefer_s"]["nodes"] == 4 and 0 <= row["prefer_s"]["auc"] <= 1
    assert row["diffuse"]["s"]["edges"] == 5 and row["diffuse"]["o"]["edges"] == 5 and row["diffuse"]["relation"]["edges"] == 1


def test_matched_samples_agree_on_relation_and_connectedness():
    rng = np.random.default_rng(0)
    n = 4000
    edges = {"src": np.arange(n), "dst": np.arange(n) + n, "rel": rng.integers(0, 3, n), "degree_s": rng.integers(1, 40, n), "degree_o": rng.integers(1, 40, n),
             "similarity": rng.choice([0.0, 0.05, 0.5, 0.95], n)}
    chosen, samples = tp.choose(edges, 20, 50)
    cell, group = tp.matching_cell(chosen), tp.group_of(chosen["similarity"])
    for i, name in enumerate(tp.GROUPS):
        assert len(set(samples["group"][name])) == 20 and (group[samples["group"][name]] == i).all()
    for name, (under, other) in samples["matched"].items():
        assert len(under) == len(other) == 50 == len(set(under)) and (cell[under] == cell[other]).all()
        assert (group[under] <= 1).all() and (group[other] == list(tp.GROUPS).index(name)).all()


def test_each_arm_cuts_equally_many_neighbours_and_only_path_arms_cut_paths():
    far = lambda nodes, scores: me.Side(np.array(nodes), np.array(scores, dtype=float), np.zeros(len(nodes), dtype=int))
    head, tail = far([2, 3, 4, 5, 6], [5, 4, 3, 2, 1]), far([7, 3, 2, 8], [9, 8, 1, 0])
    near_s, near_o = np.isin(np.arange(10), head.far), np.isin(np.arange(10), tail.far)
    found = tp.removal_nodes(head, tail, near_s, near_o, 1, np.random.default_rng(0))
    assert found["path"][0].tolist() == [3] and found["other"][0].tolist() == [4] and found["other"][1].tolist() == [7]
    found = tp.removal_nodes(head, tail, near_s, near_o, 10, np.random.default_rng(0))
    assert all(len(a) == len(b) == 2 for a, b in found.values())
    assert not set(np.concatenate([*found["other"], *found["random"]]).tolist()) & {2, 3}
    assert tp.removal_nodes(far([4], [1]), far([7], [1]), np.isin(np.arange(10), [4]), np.isin(np.arange(10), [7]), 1, np.random.default_rng(0)) is None


def test_plan_reduce_retrain_and_rank_run_end_to_end(inputs_dir, tmp_path):
    import json

    from cleangat import kge
    from cleangat.graph_lookalikes import load_triples

    valid = load_triples(inputs_dir)["valid"]
    n = len(valid)
    np.savez(tmp_path / "chosen.npz", src=valid.src, rel=valid.rel, dst=valid.dst, similarity=np.zeros(n))
    (tmp_path / "samples.json").write_text(json.dumps({"group": {"low": list(range(n))}}))
    train = lambda inputs, out: kge.train_kge(kge.KGEConfig(inputs, out, dim=4, epochs=1, batch_size=64, device="cpu", eval_candidates=10))
    train(inputs_dir, tmp_path / "whole")
    checkpoint = next((tmp_path / "whole").glob("*.pt"))
    tp.main(["plan", "--inputs-dir", str(inputs_dir), "--checkpoint", str(checkpoint), "--chosen", str(tmp_path / "chosen.npz"), "--samples", str(tmp_path / "samples.json"),
             "--output-dir", str(tmp_path / "plan"), "--per-group", "5"])
    tp.main(["top-edges", "--inputs-dir", str(inputs_dir), "--checkpoint", str(checkpoint), "--chosen", str(tmp_path / "chosen.npz"), "--samples", str(tmp_path / "samples.json"),
             "--output", str(tmp_path / "top.json")])
    listed = json.loads((tmp_path / "top.json").read_text())
    assert len(listed) == n
    for entry in listed:
        assert [v for _, _, v in entry["head"]] == sorted((v for _, _, v in entry["head"]), reverse=True)
        for x, rank_s, rank_o, _, _ in entry["paths"]:
            assert rank_s >= 10 or entry["head"][rank_s][0] == x
            assert rank_o >= 10 or entry["tail"][rank_o][0] == x
    plan = json.loads((tmp_path / "plan/plan.json").read_text())
    assert len(plan) == 5 and all(set(p["edges_cut"]) == set(tp.ARMS) for p in plan)
    tp.main(["reduce", "--inputs-dir", str(inputs_dir), "--removed", str(tmp_path / "plan/removed.npz"), "--arm", "path1", "--output-dir", str(tmp_path / "reduced")])
    before, after = load_triples(inputs_dir), load_triples(tmp_path / "reduced")
    assert len(before["train"]) - len(after["train"]) == len(np.load(tmp_path / "plan/removed.npz")["path1"]) > 0 and len(after["valid"]) == n
    # the best path of the first prediction is gone
    p = plan[0]
    s, o, x = int(valid.src[p["index"]]), int(valid.dst[p["index"]]), p["best_path"]
    pairs = {tuple(sorted(e)) for e in zip(after["train"].src.tolist(), after["train"].dst.tolist())}
    assert tuple(sorted((s, x))) not in pairs and tuple(sorted((o, x))) not in pairs
    train(tmp_path / "reduced", tmp_path / "retrained")
    tp.main(["rank", "--inputs-dir", str(inputs_dir), "--run-dir", str(tmp_path / "retrained"), "--chosen", str(tmp_path / "chosen.npz"), "--plan", str(tmp_path / "plan/plan.json"),
             "--output", str(tmp_path / "ranks.npz")])
    with np.load(tmp_path / "ranks.npz") as z:
        assert z["ranks"].shape == (5, 2) and np.isfinite(z["score"]).all()
