import json

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from torch_geometric.nn.kge import RotatE as PygRotatE

from cleangat import middle_edge as me
from cleangat.graph_data import Triples


def _pyg_model(num_nodes=12, num_relations=3, dim=6, seed=0):
    torch.manual_seed(seed)
    model = PygRotatE(num_nodes, num_relations, dim, margin=2.0).double()
    ours = me.KGE("rotate", model.node_emb.weight.detach().numpy().copy(), model.node_emb_im.weight.detach().numpy().copy(),
                     model.rel_emb.weight.detach().numpy().copy(), 2.0)
    return model, ours


def _flat_grad(model, h, r, t, true):
    model.zero_grad()
    score = model(torch.tensor(h), torch.tensor(r), torch.tensor(t))
    F.binary_cross_entropy_with_logits(score, torch.tensor(true, dtype=torch.float64), reduction="sum").backward()
    return torch.cat([p.grad.flatten() for p in (model.node_emb.weight, model.node_emb_im.weight, model.rel_emb.weight)])


def test_scores_and_gradients_match_pytorch_geometric():
    model, ours = _pyg_model()
    h, r, t = np.array([0, 3, 5]), np.array([1, 0, 2]), np.array([4, 4, 7])
    f, _ = me.score_grads(ours, h, r, t)
    assert np.allclose(f, model(torch.tensor(h), torch.tensor(r), torch.tensor(t)).detach().numpy())
    true = np.array([True, False, True])
    grad = me.loss_gradient(ours, h, r, t, true)
    reference = _flat_grad(model, h, r, t, true).numpy()
    n, d = ours.re.shape
    dense = np.zeros(2 * n * d + ours.theta.size)
    dense.reshape(-1)[: n * d].reshape(n, d)[grad.nodes] = grad.re
    dense[n * d : 2 * n * d].reshape(n, d)[grad.nodes] = grad.im
    dense[2 * n * d :].reshape(-1, d)[grad.rels] = grad.theta
    assert np.allclose(dense, reference)


def test_tracin_is_the_dot_product_of_loss_gradients_and_zero_for_disjoint_edges():
    model, ours = _pyg_model()
    prediction = (np.array([0]), np.array([1]), np.array([4]))
    grad = me.loss_gradient(ours, *prediction, np.array([True]))
    reference = _flat_grad(model, *prediction, np.array([1.0]))
    # three training examples: shares S; shares nothing; shares nothing but has a false edge landing on O
    h, r, t = np.array([0, 2, 2, 2]), np.array([2, 0, 0, 0]), np.array([9, 3, 3, 4])
    true, owner = np.array([True, True, True, False]), np.array([0, 1, 2, 2])
    scores = me.tracin_scores(ours, grad, h, r, t, true, owner, 3)
    expected = [float(reference @ _flat_grad(model, h[owner == i], r[owner == i], t[owner == i], true[owner == i])) for i in range(3)]
    assert np.allclose(scores, expected)
    assert scores[1] == 0.0 and scores[0] != 0.0 and scores[2] != 0.0
    assert np.allclose(me.tracin_scores(ours, grad, h, r, t, true, owner, 3, chunk=1), scores)


def test_examples_with_negatives_drop_false_edges_that_are_true():
    train = Triples(np.array([0, 1]), np.array([0, 0]), np.array([2, 3]))
    negatives = Triples(np.array([0, 5, 1, 6]), np.array([0, 0, 0, 0]), np.array([7, 2, 8, 3]))
    h, r, t, true, owner = me.examples_with_negatives(train, negatives, np.array([True, False, True, True]), 2)
    assert h.tolist() == [0, 1, 0, 1, 6] and t.tolist() == [2, 3, 7, 8, 3]
    assert true.tolist() == [True, True, False, False, False] and owner.tolist() == [0, 1, 0, 1, 1]


def _graph():
    """S=0, O=1. x in 2..4 at S, y in 5..7 at O; 2-5 linked, 3 = also at O (two-step path), 4 and 6 share neighbour 8."""
    edges = [(0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (1, 7), (1, 3), (2, 5), (4, 8), (6, 8), (0, 9), (1, 9)]
    src, dst = np.array([e[0] for e in edges]), np.array([e[1] for e in edges])
    return me.adjacency(src, dst, 10), src, dst


def test_join_categories_are_exclusive_and_ignore_paths_through_s_and_o():
    adj, _, _ = _graph()
    cats = me.join_categories(adj, np.array([2, 3, 4]), np.array([5, 3, 6, 7]), (0, 1))
    name = {c: i for i, c in enumerate(me.CATEGORIES)}
    assert cats[0, 0] == name["linked"] and cats[1, 1] == name["same"] and cats[2, 2] == name["two_step"]
    # 2 and 7 share only neighbours S and O
    assert cats[0, 3] == name["none"]
    shares = me.category_shares(cats)
    assert sum(shares.values()) == pytest.approx(1.0) and shares["same"] == pytest.approx(1 / 12)


def test_adjacency_is_symmetric_binary_without_self_loops():
    adj = me.adjacency(np.array([0, 0, 1, 2]), np.array([1, 1, 0, 2]), 3)
    assert adj.toarray().tolist() == [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    assert me.degrees(adj).tolist() == [1, 1, 0]


def test_side_keeps_best_edge_per_far_node_in_score_order():
    src, rel, dst = np.array([0, 0, 5, 0, 1]), np.array([1, 2, 1, 1, 0]), np.array([4, 4, 0, 1, 0])
    s = me.side(0, src, rel, dst, np.array([0.1, 0.9, 0.5, 2.0, 3.0]), exclude={1})
    assert s.far.tolist() == [4, 5] and s.score.tolist() == [0.9, 0.5] and s.key.tolist() == [4, 3]


def test_matched_draw_prefers_equal_keys_and_counts_mismatches():
    rng = np.random.default_rng(0)
    picks, bad = me.matched_draw(np.array([3, 3, 9]), np.array([3, 1, 3, 8]), exact=True, rng=rng)
    assert sorted(picks[:2].tolist()) == [0, 2] and bad == 1
    picks, bad = me.matched_draw(np.array([9]), np.array([3, 1, 8]), exact=False, rng=rng)
    assert picks.tolist() == [2] and bad == 1
    with pytest.raises(ValueError):
        me.control_far("nonsense", me.Side(np.arange(3), np.zeros(3), np.zeros(3, dtype=np.int64)), 1, np.ones(3), rng)


def test_compare_joins_skips_small_sides_and_finds_the_planted_link():
    rng = np.random.default_rng(0)
    n = 60
    # S=0 has far nodes 2..21, O=1 has 22..41; the top 5 at each end are wired to each other, nothing else is
    src = np.r_[np.zeros(20, int), np.ones(20, int), np.arange(2, 7)]
    dst = np.r_[np.arange(2, 22), np.arange(22, 42), np.arange(22, 27)]
    adj = me.adjacency(src, dst, n)
    head = me.Side(np.arange(2, 22), -np.arange(20.0), np.zeros(20, dtype=np.int64))
    tail = me.Side(np.arange(22, 42), -np.arange(20.0), np.zeros(20, dtype=np.int64))
    out = me.compare_joins(adj, head, tail, (0, 1), me.degrees(adj), rng, ks=(5, 20), draws=3)
    assert list(out) == ["5"]
    assert out["5"]["top"]["linked"] == pytest.approx(5 / 25)
    assert out["5"]["random"]["linked"] < out["5"]["top"]["linked"]
    assert len(out["5"]["top_pairs"]) == 5 and out["5"]["relation"]["mismatch_share"] == 0.0


def test_likeness_percentile_is_high_when_top_far_nodes_resemble_the_reference():
    # reference 0 has neighbours 10..14; far nodes 1, 2 share them, 3..6 share nothing
    src = np.r_[np.zeros(5, int), np.ones(5, int), np.full(4, 2), np.arange(3, 7)]
    dst = np.r_[np.arange(10, 15), np.arange(10, 15), np.arange(10, 14), np.arange(20, 24)]
    adj = me.adjacency(src, dst, 30)
    s = me.Side(np.array([1, 2, 3, 4, 5, 6]), np.zeros(6), np.zeros(6, dtype=np.int64))
    assert me.jaccard(adj, 0, np.array([1, 3])).tolist() == [1.0, 0.0]
    assert me.likeness_percentile(adj, 0, s, 2) == pytest.approx(0.9)
    assert me.likeness_percentile(adj, 0, s, 4) is None
    assert me.likeness_means(adj, 0, s, 2) == {"top": pytest.approx(0.9), "all": pytest.approx(1.8 / 6)}


def test_edge_kinds_and_middle_edges():
    adj, src, dst = _graph()
    kinds = me.edge_kinds(src, np.zeros(len(src), int), dst, 0, 1, 5)
    assert kinds.tolist()[:7] == [0, 0, 0, 1, 1, 1, 1] and kinds[7] == 3
    middle = me.middle_edges(src, dst, adj, 0, 1)
    assert middle.tolist() == [False] * 7 + [True, False, False, False, False]


def test_auc_counts_ties_half():
    assert me.auc(np.array([2.0, 3.0]), np.array([1.0, 2.0])) == pytest.approx(0.875)
    assert me.auc(np.array([]), np.array([1.0])) is None


def test_heldout_runs_end_to_end(inputs_dir, tmp_path):
    from cleangat.evaluate import evaluate_checkpoint
    from cleangat.kge import KGEConfig, train_kge

    run = tmp_path / "run"
    train_kge(KGEConfig(inputs_dir=inputs_dir, output_dir=run, model="rotate", dim=8, epochs=2, batch_size=64, eval_triples=20, eval_candidates=10, device="cpu"))
    checkpoint = next(run.glob("checkpoint_epoch_*.pt"))
    ranks = tmp_path / "ranks.npz"
    evaluate_checkpoint(inputs_dir, checkpoint, "test", torch.device("cpu"), 10, 0, None, ranks_output=ranks)
    result = me.heldout(inputs_dir, checkpoint, ranks, tmp_path / "out.json", 1, 2, 1, 0, min_degree=1, max_rank=1000)
    saved = json.loads((tmp_path / "out.json").read_text())
    assert len(saved["predictions"]) == 3 and len(saved["full"]) == 1
    assert saved["predictions"][0]["treats_like"] and not saved["predictions"][1]["treats_like"]
    full = result["full"][0]
    assert full["true_edges_only"]["unrelated"]["nonzero"] == 0
    assert full["false_edges_in_both_losses"]["unrelated"]["nonzero"] >= full["false_edges_in_training_loss"]["unrelated"]["nonzero"]
    unstratified = me.heldout(inputs_dir, checkpoint, ranks, tmp_path / "any.json", 0, 0, 0, 0, min_degree=1, max_rank=1000, count_any=2)
    assert len(unstratified["predictions"]) == 2 and unstratified["max_rank"] == 1000
    with pytest.raises(ValueError, match="qualify"):
        me.heldout(inputs_dir, checkpoint, ranks, tmp_path / "x.json", 1000, 0, 0, 0, min_degree=1, max_rank=1000)


def test_main_parses_arguments(inputs_dir, tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(me, "heldout", lambda *a, **k: seen.update(args=a, kwargs=k))
    me.main(["--inputs-dir", str(inputs_dir), "--checkpoint", "c.pt", "--ranks", "r.npz", "--output", "o.json", "--treats", "3", "--min-degree", "5"])
    assert seen["args"][4] == 3 and seen["kwargs"] == {"min_degree": 5, "max_rank": 10, "count_any": 0}


def test_distmult_gradients_and_tracin_match_pytorch_geometric():
    from torch_geometric.nn.kge import DistMult as PygDistMult

    torch.manual_seed(1)
    model = PygDistMult(12, 3, 6).double()
    ours = me.KGE("distmult", model.node_emb.weight.detach().numpy().copy(), None, model.rel_emb.weight.detach().numpy().copy(), 0.0)
    h, r, t = np.array([0, 3, 5]), np.array([1, 0, 2]), np.array([4, 4, 7])
    f, _ = me.score_grads(ours, h, r, t)
    assert np.allclose(f, model(torch.tensor(h), torch.tensor(r), torch.tensor(t)).detach().numpy())

    def flat(hh, rr, tt, true):
        model.zero_grad()
        score = model(torch.tensor(hh), torch.tensor(rr), torch.tensor(tt))
        F.binary_cross_entropy_with_logits(score, torch.tensor(true, dtype=torch.float64), reduction="sum").backward()
        return torch.cat([model.node_emb.weight.grad.flatten(), model.rel_emb.weight.grad.flatten()])

    grad = me.loss_gradient(ours, np.array([0]), np.array([1]), np.array([4]), np.array([True]))
    assert grad.im is None
    scores = me.tracin_scores(ours, grad, h, r, t, np.array([True, False, True]), np.arange(3), 3)
    reference = flat(np.array([0]), np.array([1]), np.array([4]), np.array([1.0]))
    expected = [float(reference @ flat(h[i : i + 1], r[i : i + 1], t[i : i + 1], np.array([1.0 if i != 1 else 0.0]))) for i in range(3)]
    assert np.allclose(scores, expected)


def test_load_kge_vectors_reads_both_kinds_and_refuses_others(inputs_dir, tmp_path):
    from cleangat.kge import KGEConfig, train_kge

    for kind in ("rotate", "distmult", "mlp"):
        run = tmp_path / kind
        train_kge(KGEConfig(inputs_dir=inputs_dir, output_dir=run, model=kind, dim=4, epochs=1, batch_size=64, eval_triples=10, eval_candidates=5, device="cpu"))
        checkpoint = next(run.glob("checkpoint_epoch_*.pt"))
        if kind == "mlp":
            with pytest.raises(ValueError, match="only RotatE and DistMult"):
                me.load_kge_vectors(checkpoint)
        else:
            loaded = me.load_kge_vectors(checkpoint)
            assert loaded.kind == kind and (loaded.im is None) == (kind == "distmult") and loaded.re.shape == (60, 4)


def test_likeness_test_finds_stand_ins_and_compares_controls():
    from cleangat.lipids import neighbourhood_matrix

    rng = np.random.default_rng(0)
    # reference O = 0 has neighbours 30..33 by relation 1. Far nodes at S = 1: 2, 3 copy O exactly; 4..9 are linked to unrelated nodes.
    src = np.r_[np.zeros(4, int), np.full(4, 2), np.full(4, 3), np.arange(4, 10)]
    dst = np.r_[np.arange(30, 34), np.arange(30, 34), np.arange(30, 34), np.arange(40, 46)]
    rel = np.ones(len(src), dtype=np.int64)
    adj = me.adjacency(src, dst, 50)
    typed = neighbourhood_matrix(Triples(src, rel, dst), 50, 2)[0]
    key = np.array([0, 0, 2, 2, 2, 2, 2, 2])  # 2, 3 reached by relation 0 forwards; the rest by relation 1
    s = me.Side(np.arange(2, 10), -np.arange(8.0), key)
    out = me.likeness_test(adj, typed, 0, s, 2, 0, np.ones(50, dtype=int), rng, draws=5)
    assert out["top"] == {"neighbours": 1.0, "typed": 1.0, "same_relation": 1.0, "stand_in": 1.0}
    assert out["random"]["stand_in"] < 1.0 and out["relation"]["same_relation"] == 1.0
    assert me.likeness_test(adj, typed, 0, s, 5, 0, np.ones(50, dtype=int), rng) is None


def test_joining_relations_counts_each_relation_of_each_joined_pair():
    train = Triples(np.array([2, 5, 2, 3]), np.array([0, 1, 1, 0]), np.array([5, 2, 9, 6]))
    index = me.pair_relations(train, 10)
    linked, none = me.CATEGORIES.index("linked"), me.CATEGORIES.index("none")
    cats = np.array([[linked, none], [none, linked]], dtype=np.int8)
    # 2-5 is joined by relations 0 and 1 (one edge each way); 3-6 by relation 0
    assert me.joining_relations(index, cats, np.array([2, 3]), np.array([5, 6])) == {0: 2, 1: 1}
    assert me.joining_relations(index, np.full((1, 1), none, dtype=np.int8), np.array([2]), np.array([5])) == {}


def test_compare_joins_reports_joining_relations_for_top_and_controls():
    rng = np.random.default_rng(0)
    src = np.r_[np.zeros(20, int), np.ones(20, int), np.arange(2, 7)]
    dst = np.r_[np.arange(2, 22), np.arange(22, 42), np.arange(22, 27)]
    rel = np.r_[np.zeros(40, int), np.full(5, 3)]
    adj = me.adjacency(src, dst, 60)
    head = me.Side(np.arange(2, 22), -np.arange(20.0), np.zeros(20, dtype=np.int64))
    tail = me.Side(np.arange(22, 42), -np.arange(20.0), np.zeros(20, dtype=np.int64))
    out = me.compare_joins(adj, head, tail, (0, 1), me.degrees(adj), rng, ks=(5,), draws=4, pair_rel=me.pair_relations(Triples(src, rel, dst), 60))
    assert out["5"]["relations"]["top"] == {3: 5}
    assert set(out["5"]["relations"]["random"]) <= {3} and set(out["5"]["relations"]) == {"top", "random", "relation", "degree"}
