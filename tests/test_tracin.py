import json

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from cleangat import tracin
from cleangat.graph_data import KnownTriples, RelationPools, Triples, load_inputs
from cleangat.graph_surgery import clone
from cleangat.kge import build_kge, optimizers
from cleangat.relation_scores import neighbourhoods
from cleangat.tracin import KINDS, Settings, Trace, close_keys, completeness, pick_targets
from cleangat.train import sample_negatives
from cleangat.twins import jaccard
from tests.test_graph_surgery import random_inputs


@pytest.fixture
def cloned(tmp_path):
    source = random_inputs(tmp_path / "source", num_nodes=30, num_edges=500)
    clone(source, tmp_path / "cloned", share=0.6, copy="train", keep=0.9, seed=1)
    return tmp_path / "cloned"


def setting(cloned, count=6, rivals=2, edges_of=0):
    """The graph, some targets, and the trace's settings, with the ends close to each other worked out one pair at a time."""
    inputs = load_inputs(cloned)
    n = inputs.num_nodes
    train = inputs.triples["train"]
    known = KnownTriples.from_triples(list(inputs.triples.values()), n, inputs.num_relations)
    pools = RelationPools.from_train(train, inputs.num_relations)
    targets, owner = pick_targets(inputs.triples["valid"], pools, known, count, rivals, 0)
    clones, clone_of = np.load(cloned / "clones.npy"), np.load(cloned / "clone_of.npy")
    pairs = np.stack([clone_of, clones], axis=1)
    close = close_keys(train, np.concatenate([targets.src, targets.dst]), n, pairs, threshold=0.08)
    return inputs, pools, known, owner, Settings(targets, close, int(clones[0]), 1, edges_of)


def a_batch(inputs, pools, rng, size=200):
    train = inputs.triples["train"]
    positions = rng.permutation(len(train))[:size]
    positives = train.take(positions)
    # held-out edges may be drawn as false here, so that a target can be
    negatives, unusable = sample_negatives(positives, pools, KnownTriples.from_triples([train], inputs.num_nodes, inputs.num_relations), 4, rng)
    keep = np.concatenate([np.ones(size, bool), ~unusable])
    src, rel, dst = (torch.as_tensor(np.concatenate([getattr(positives, k), getattr(negatives, k)])[keep]) for k in ("src", "rel", "dst"))
    label = (torch.arange(len(src)) < size).float()
    return src, rel, dst, label, positions


def step(model, optimizer, trace, batch):
    src, rel, dst, label, positions = batch
    logits = model(src, rel, dst)
    loss = F.binary_cross_entropy_with_logits(logits, label)
    optimizer[0].zero_grad(set_to_none=True)
    loss.backward()
    trace.before_step(src, rel, dst, label, logits.detach(), positions)
    optimizer[0].step()
    trace.after_step()


def kind_of(example, label, target, close, n):
    """The definition of each kind, spelled out for one pair; None for the parts that depend on the vector."""
    (a, q, b), (s, r, o) = example, target
    if q == r and (a == s or b == o):
        if a == s and b == o:
            assert not label
            return "false_self"
        near = (o * n + b if a == s else s * n + a) in close
        return ("true_" if label else "false_") + ("close" if near else "far")
    return None


@pytest.mark.parametrize("adam", [False, True])
def test_credit_is_the_autograd_gradients_multiplied_and_filed_by_kind(cloned, adam):
    inputs, pools, _, _, settings = setting(cloned, count=16, edges_of=6)
    torch.manual_seed(0)
    model = build_kge("distmult", inputs.num_nodes, inputs.num_relations, 6, 1.0, "normal").double()
    train, rate = inputs.triples["train"], 0.01
    optimizer = optimizers(model, rate) if adam else [torch.optim.SGD(model.parameters(), lr=rate)]
    trace = Trace(model, optimizer, train, settings)
    torch.set_default_dtype(torch.float64)
    try:
        batch = a_batch(inputs, pools, np.random.default_rng(3))
        src, rel, dst, label, positions = batch
        before = {name: p.detach().clone().requires_grad_() for name, p in model.named_parameters()}
        step(model, optimizer, trace, batch)
    finally:
        torch.set_default_dtype(torch.float32)

    def score(s, r, o):
        return (before["node_emb.weight"][s] * before["rel_emb.weight"][r] * before["node_emb.weight"][o]).sum()

    def gradients(value):
        return torch.autograd.grad(value, [before["node_emb.weight"], before["rel_emb.weight"]])

    def scale(parameter):
        if not adam:
            return rate
        state = optimizer[0].state[parameter]
        return rate / ((state["exp_avg_sq"] / (1 - 0.999)).sqrt() + 1e-8 / (1 - 0.999) ** 0.5)

    scales = [scale(model.node_emb.weight), scale(model.rel_emb.weight)]
    examples = [gradients(F.binary_cross_entropy_with_logits(score(src[e], rel[e], dst[e]), label[e], reduction="sum") / len(src)) for e in range(len(src))]
    targets, close = settings.targets, set(settings.close.tolist())
    expected = np.zeros((len(targets), len(KINDS), 2, 3))
    single = {}
    for v in range(len(targets)):
        target = (int(targets.src[v]), int(targets.rel[v]), int(targets.dst[v]))
        g_node, g_rel = gradients(score(*target))
        for e in range(len(src)):
            example = (int(src[e]), int(rel[e]), int(dst[e]))
            node_part = -(scales[0] * g_node * examples[e][0]).sum(dim=1)
            if target[0] == target[2]:  # one vector in both places: autograd gives the two gradients added, which are equal
                node_part = node_part / 2
            parts = [float(node_part[target[0]]), float(-(scales[1] * g_rel * examples[e][1]).sum()), float(node_part[target[2]])]
            kind = kind_of(example, bool(label[e]), target, close, inputs.num_nodes)
            truth = "true_" if label[e] else "false_"
            names = [kind] * 3 if kind else [truth + "end", truth + "rel", truth + "end"]
            for slot in range(3):
                expected[v, KINDS.index(names[slot]), int(max(example[0], example[2]) >= settings.num_original), slot] += parts[slot]
            if label[e]:
                for end, node in enumerate((target[0], target[2])):
                    if node in (example[0], example[2]):
                        single[(v, int(positions[e]), end)] = sum(parts)
    assert np.allclose(trace.credit.numpy(), expected, rtol=1e-5, atol=1e-8)
    seen = {kind for i, kind in enumerate(KINDS) if np.abs(expected[:, i]).sum() > 0}
    assert seen == set(KINDS), "every kind should occur, or this proves less than it says"
    got = trace.single_edges()
    nonzero = {(int(v), int(p), int(end)): c for v, p, end, c in zip(*(got[k] for k in ("edge_target", "edge_position", "edge_end", "edge_credit"))) if c != 0}
    assert set(nonzero) == {key for key, value in single.items() if key[0] < 6}
    assert all(np.isclose(nonzero[key], single[key], rtol=1e-4) for key in nonzero)
    # every true edge at either end is listed once per end, whether or not the batch held it
    for v in range(6):
        for end, node in enumerate((targets.src[v], targets.dst[v])):
            listed = got["edge_position"][(got["edge_target"] == v) & (got["edge_end"] == end)]
            assert sorted(listed) == sorted(np.concatenate([np.flatnonzero(train.src == node), np.flatnonzero(train.dst == node)]))


def test_one_small_sgd_step_changes_each_score_by_the_sum_of_the_credits(cloned):
    inputs, pools, _, _, settings = setting(cloned, count=20)
    errors = []
    for rate in (0.1, 0.01):
        torch.manual_seed(0)
        model = build_kge("distmult", inputs.num_nodes, inputs.num_relations, 6, 1.0, "normal").double()
        optimizer = [torch.optim.SGD(model.parameters(), lr=rate)]
        trace = Trace(model, optimizer, inputs.triples["train"], settings)
        torch.set_default_dtype(torch.float64)
        try:
            step(model, optimizer, trace, a_batch(inputs, pools, np.random.default_rng(0)))
        finally:
            torch.set_default_dtype(torch.float32)
        real = (trace.scores() - trace.start).numpy()
        errors.append(np.abs(trace.credit.sum(dim=(1, 2, 3)).numpy() - real).max() / np.abs(real).max())
    # what is left over is second order in the rate
    assert errors[0] < 0.05 and errors[1] < 0.15 * errors[0]


def test_a_traced_run_trains_the_same_model_and_its_credits_add_up(cloned, tmp_path):
    from cleangat.kge import KGEConfig, train_kge

    config = dict(inputs_dir=cloned, model="distmult", dim=16, epochs=12, batch_size=64, learning_rate=0.003, eval_candidates=20, device="cpu", node_init="xavier",
                  eval_exclude_nodes=cloned / "clones.npy", negative_filter="train")
    train_kge(KGEConfig(output_dir=tmp_path / "plain", **config))
    summary = tracin.run(KGEConfig(output_dir=tmp_path / "traced", **config), count=15, rivals=2, every=4, single_edges=True)
    rows = [[json.loads(line)["valid"]["mrr"] for line in (tmp_path / name / "metrics.jsonl").read_text().splitlines()] for name in ("plain", "traced")]
    assert rows[0] == rows[1]
    # so short a run is all start, where Adam's first steps are larger than its later ones and the credits overshoot
    assert summary["correlation"] > 0.98 and 0.8 < summary["slope"] < 1.25
    saved = np.load(tmp_path / "traced" / "trace.npz")
    assert saved["epoch"].tolist() == [1, 4, 8, 12] and saved["credit"].shape == (4, len(saved["src"]), len(KINDS), 2, 3)
    assert int(saved["edges"]) == 15 and np.array_equal(saved["owner"][:15], np.arange(15)) and saved["owner"].max() == 14


def test_the_command_writes_a_trace_and_refuses_other_models(cloned, tmp_path):
    common = [f"--inputs-dir={cloned}", "--dim=8", "--epochs=1", "--batch-size=64", "--eval-candidates=10", "--device=cpu", "--targets=5", "--rivals=1"]
    tracin.main([*common, f"--output-dir={tmp_path / 'run'}"])
    saved = np.load(tmp_path / "run" / "trace.npz")
    assert "edge_credit" not in saved and int(saved["edges"]) == 5
    with pytest.raises(ValueError, match="DistMult"):
        tracin.main([*common, f"--output-dir={tmp_path / 'other'}", "--model=rotate"])


def test_rivals_are_wrong_answers_at_the_end_they_replace(cloned):
    inputs, _, known, owner, settings = setting(cloned, count=20, rivals=3)
    targets = settings.targets
    assert not known.contains(targets.src[20:], targets.rel[20:], targets.dst[20:]).any()
    assert known.contains(targets.src[:20], targets.rel[:20], targets.dst[:20]).all()
    for i in range(20, len(targets)):
        same = (targets.src[i] == targets.src[owner[i]], targets.dst[i] == targets.dst[owner[i]])
        assert targets.rel[i] == targets.rel[owner[i]] and sum(same) == 1


def test_a_question_whose_every_answer_is_true_gets_no_rival():
    held_out = Triples(np.array([0]), np.array([0]), np.array([2]))
    train = Triples(np.array([0, 1]), np.array([0, 0]), np.array([3, 2]))
    complete = Triples(np.array([0, 0, 1, 1]), np.zeros(4, dtype=np.int64), np.array([2, 3, 2, 3]))
    targets, owner = pick_targets(held_out, RelationPools.from_train(train, 1), KnownTriples.from_triples([complete], 4, 1), 1, 2, 0)
    assert len(targets) == 1 and owner.tolist() == [0]


def test_close_keys_are_the_nodes_over_the_threshold_and_the_pairs_given(cloned):
    inputs = load_inputs(cloned)
    n, train = inputs.num_nodes, inputs.triples["train"]
    ptr, code = neighbourhoods(train, n)
    nodes, extra = np.array([3, 1, 3]), np.array([[1, 40], [2, 41]])
    expected = {a * n + b for a in (1, 3) for b in range(n) if a != b and jaccard(ptr, code, a, b) >= 0.3} | {1 * n + 40}
    assert set(close_keys(train, nodes, n, extra, threshold=0.3).tolist()) == expected


def test_completeness_of_credits_that_are_exactly_right():
    credit = np.zeros((1, 3, len(KINDS), 2, 3))
    credit[0, :, 0, 0, 0] = [1.0, -2.0, 0.5]
    result = {"credit": credit, "score": np.array([[1.5, -1.5, 1.0]]), "start_score": np.full(3, 0.5)}
    summary = completeness(result)
    assert summary["correlation"] == pytest.approx(1) and summary["slope"] == pytest.approx(1) and summary["mean_absolute_error"] == pytest.approx(0)
