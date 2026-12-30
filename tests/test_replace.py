import json

import numpy as np
import pytest
import torch

from cleangat.graph_data import KnownTriples, RelationPools, Triples, build_message_graph, load_inputs
from cleangat.inference import full_forward
from cleangat.model import GATLinkPredictor, ModelConfig
from cleangat.replace import (
    Harness,
    build_eval_set,
    category_groups,
    column_quantile,
    compare,
    compute_states,
    embeddings_with,
    evaluate_embeddings,
    fit_mask,
    group_mean_values,
    layer_replacements,
    main,
    mean_values,
    parse_units,
    recovered,
    unit_sweep,
    weak_ablated,
    weak_sweep,
)

CPU = torch.device("cpu")


def _setup(residual=True, layernorm=True, seed=0):
    """A random graph, a random double-precision model, its clean states and an eval set."""
    rng = np.random.default_rng(seed)
    num_nodes, num_relations = 40, 3
    src, dst, rel = rng.integers(0, num_nodes, 400), rng.integers(0, num_nodes, 400), rng.integers(0, num_relations, 400)
    keep = src != dst
    key = np.unique((src[keep] * num_relations + rel[keep]) * num_nodes + dst[keep])
    triples = Triples(key // num_nodes // num_relations, (key // num_nodes) % num_relations, key % num_nodes)
    is_valid = rng.random(len(triples)) < 0.2
    train, valid = triples.take(np.flatnonzero(~is_valid)), triples.take(np.flatnonzero(is_valid))
    graph = build_message_graph(train, num_nodes, num_relations)
    torch.manual_seed(seed)
    model = GATLinkPredictor(
        ModelConfig(in_dim=6, num_relations=num_relations, hidden=8, heads=2, layers=3, residual=residual, layernorm=layernorm)
    ).double()
    text = torch.randn(num_nodes, 4).double()
    categories = (torch.rand(num_nodes, 2) > 0.5).double()
    pools = RelationPools.from_train(train, num_relations)
    known = KnownTriples.from_triples([train, valid], num_nodes, num_relations)
    eval_set = build_eval_set(valid, pools, known, seed=1, num_loss_triples=50, num_rank_triples=20, num_candidates=15)
    states = compute_states(model, text, categories, graph, CPU, max_block_edges=30)
    return model, graph, text, categories, states, eval_set, known


def _harness(**kwargs):
    model, graph, _, _, states, eval_set, _ = _setup(**kwargs)
    reference = evaluate_embeddings(model, states.h[-1], eval_set)
    return Harness(model, graph, states, eval_set, reference, CPU, max_block_edges=30)


def test_split_scorer_matches_the_concatenated_one():
    model = GATLinkPredictor(ModelConfig(in_dim=6, num_relations=3, hidden=8, heads=2, layers=1)).double()
    h_s, h_d, rel = torch.randn(10, 8).double(), torch.randn(10, 8).double(), torch.randint(0, 3, (10,))
    direct = model.scorer(torch.cat([h_s, h_d, model.rel_emb(rel)], dim=-1)).squeeze(-1)
    assert torch.allclose(model.score(h_s, h_d, rel), direct, atol=1e-12)


@pytest.mark.parametrize("residual,layernorm", [(True, True), (False, False)])
def test_states_match_the_forward_pass(residual, layernorm):
    model, graph, text, categories, states, _, _ = _setup(residual, layernorm)
    final = full_forward(model, text, categories, graph, CPU, max_block_edges=30)
    assert states.num_layers == 3 and states.z[0] is None
    assert torch.allclose(states.h[-1], final, atol=1e-12)


@pytest.mark.parametrize("start", [1, 2, 3])
def test_forward_resumes_from_a_stored_state(start):
    model, graph, _, _, states, _, _ = _setup()
    resumed = full_forward(model, None, None, graph, CPU, max_block_edges=30, start_layer=start, h=states.h[start])
    assert torch.allclose(resumed, states.h[-1], atol=1e-12)


def test_forward_resume_arguments_are_checked():
    model, graph, text, categories, states, _, _ = _setup()
    with pytest.raises(ValueError, match="exactly when"):
        full_forward(model, text, categories, graph, CPU, start_layer=1)
    with pytest.raises(ValueError, match="exactly when"):
        full_forward(model, text, categories, graph, CPU, h=states.h[0])
    with pytest.raises(ValueError, match="start_layer"):
        full_forward(model, None, None, graph, CPU, start_layer=4, h=states.h[0])


@pytest.mark.parametrize("residual,layernorm", [(True, True), (False, False)])
@pytest.mark.parametrize("layer", [1, 2, 3])
def test_replacing_a_layer_with_its_own_values_changes_nothing(residual, layernorm, layer):
    model, graph, _, _, states, _, _ = _setup(residual, layernorm)
    got = embeddings_with(model, graph, states, layer, states.z[layer].clone(), CPU, max_block_edges=30)
    assert torch.allclose(got, states.h[-1], atol=1e-12)


def test_a_replacement_at_an_early_layer_reaches_the_output():
    model, graph, _, _, states, _, _ = _setup()
    z = states.z[1].clone()
    z[:, 0] = 5.0
    got = embeddings_with(model, graph, states, 1, z, CPU, max_block_edges=30)
    # every channel downstream moves, not only channel 0
    assert (got - states.h[-1]).abs()[:, 1:].max() > 1e-6


@pytest.mark.parametrize("residual", [True, False])
def test_a_last_layer_replacement_changes_only_its_channel(residual):
    model, graph, _, _, states, _, _ = _setup(residual=residual, layernorm=residual)
    z = states.z[3].clone()
    z[:, 2] = 0.0
    got = embeddings_with(model, graph, states, 3, z, CPU)
    changed = (got - states.h[-1]).abs().amax(dim=0) > 0
    assert changed.tolist() == [c == 2 for c in range(8)]


def test_embeddings_with_rejects_a_missing_layer():
    model, graph, _, _, states, _, _ = _setup()
    with pytest.raises(ValueError, match="layer"):
        embeddings_with(model, graph, states, 0, states.z[1], CPU)


def test_eval_set_negatives_are_false_and_candidates_are_filtered():
    _, _, _, _, _, eval_set, known = _setup()
    negatives = eval_set.loss_label == 0
    assert negatives.any() and eval_set.loss_label.sum() == 50
    assert not known.contains(eval_set.loss_src[negatives], eval_set.loss_rel[negatives], eval_set.loss_dst[negatives]).any()
    assert (eval_set.candidates[:, 0, 0] == eval_set.rank_dst).all()
    assert (eval_set.candidates[:, 1, 0] == eval_set.rank_src).all()
    assert not eval_set.rival[:, :, 0].any()
    for t in range(len(eval_set.rank_src)):
        for c in np.flatnonzero(eval_set.rival[t, 0]):
            node = eval_set.candidates[t, 0, c]
            assert node != eval_set.rank_dst[t]
            assert not known.contains(eval_set.rank_src[t : t + 1], eval_set.rank_rel[t : t + 1], np.array([node]))[0]


def test_ranks_match_a_direct_count():
    model, _, _, _, states, eval_set, _ = _setup()
    result = evaluate_embeddings(model, states.h[-1], eval_set, batch_triples=7)
    h = states.h[-1]
    for t in range(len(eval_set.rank_src)):
        rel = torch.full((eval_set.num_candidates,), int(eval_set.rank_rel[t]))
        nodes = torch.as_tensor(eval_set.candidates[t, 0])
        scores = model.score(h[int(eval_set.rank_src[t])].expand(len(nodes), -1), h[nodes], rel)
        rival = torch.as_tensor(eval_set.rival[t, 0])
        greater = int(((scores > scores[0]) & rival).sum())
        ties = int(((scores == scores[0]) & rival).sum())
        expected = 1 + greater + np.floor(eval_set.tiebreak[t, 0] * (ties + 1))
        assert result.reciprocal_rank[2 * t] == pytest.approx(1 / expected)


def test_loss_matches_binary_cross_entropy():
    model, _, _, _, states, eval_set, _ = _setup()
    result = evaluate_embeddings(model, states.h[-1], eval_set)
    h = states.h[-1]
    logits = model.score(h[eval_set.loss_src], h[eval_set.loss_dst], torch.as_tensor(eval_set.loss_rel))
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.as_tensor(eval_set.loss_label).double())
    assert result.loss == pytest.approx(float(expected))
    summary = result.summary()
    assert set(summary) >= {"loss", "mrr", "hits_at_1", "hits_at_10", "per_relation_mrr", "per_relation_loss"}
    assert 0 < summary["mrr"] <= 1


def test_evaluation_is_deterministic():
    model, _, _, _, states, eval_set, _ = _setup()
    a = evaluate_embeddings(model, states.h[-1], eval_set)
    b = evaluate_embeddings(model, states.h[-1], eval_set)
    assert compare(a, b) == {"loss_delta": 0.0, "loss_delta_se": 0.0, "mrr_delta": 0.0, "kl": pytest.approx(0.0, abs=1e-12),
                             "kl_se": pytest.approx(0.0, abs=1e-12)}


def test_recovered():
    assert recovered(1.0, 2.0, 1.0) == 1.0
    assert recovered(1.0, 2.0, 2.0) == 0.0
    assert recovered(1.0, 2.0, 1.25) == 0.75
    assert np.isnan(recovered(1.0, 1.0, 1.5))
    # higher-is-better measures read the same way
    assert recovered(0.4, 0.2, 0.3) == pytest.approx(0.5)


def test_fit_mask_is_about_half_and_reproducible():
    mask = fit_mask(10_000, seed=3)
    assert 0.45 < mask.mean() < 0.55 and (mask == fit_mask(10_000, seed=3)).all()


def test_category_groups_follow_distinct_rows():
    groups = category_groups(np.array([[1, 0], [0, 1], [1, 0], [1, 1]], dtype=np.uint8))
    assert groups[0] == groups[2] and len(set(groups.tolist())) == 3


def test_group_means_use_only_fitting_nodes_and_cover_unseen_groups():
    z = torch.tensor([[1.0], [3.0], [100.0], [10.0], [7.0]])
    groups = torch.tensor([0, 0, 0, 1, 2])
    fit = torch.tensor([True, True, False, True, False])
    values = group_mean_values(z, groups, fit)
    # group 0 ignores the held-out 100; group 2 has no fitting node and gets the fitting mean
    assert values[:, 0].tolist() == pytest.approx([2.0, 2.0, 2.0, 10.0, 14.0 / 3])
    assert mean_values(z, fit)[:, 0].tolist() == pytest.approx([14.0 / 3] * 5)


def test_column_quantile_matches_numpy():
    x = torch.randn(101, 3)
    assert torch.allclose(column_quantile(x, 0.5), torch.as_tensor(np.quantile(x.numpy(), 0.5, axis=0)).float())


def test_weak_ablation_keeps_the_strongest_values_on_both_poles():
    z = torch.arange(-50, 51, dtype=torch.float64)[:, None]  # median 0
    out = weak_ablated(z, 0.8)
    kept = out[:, 0] != 0
    # the 80% closest to the median are flattened; the tails survive untouched
    assert kept.sum() == 20 and (out[kept] == z[kept]).all()
    assert z[kept, 0].abs().min() > 39
    with pytest.raises(ValueError):
        weak_ablated(z, 1.0)


def test_unit_sweep_reads_every_mode_against_the_ablation_and_restores_the_unit():
    harness = _harness()
    before = [z.clone() for z in harness.states.z[1:]]
    fit = torch.ones(40, dtype=torch.bool)
    replacements = {
        "mean": {k: mean_values(harness.states.z[k], fit) for k in (1, 2, 3)},
        "self": {k: harness.states.z[k].clone() for k in (1, 2, 3)},
    }
    records = list(unit_sweep(harness, [(1, 0), (3, 5)], replacements))
    assert [(r["layer"], r["channel"]) for r in records] == [(1, 0), (3, 5)]
    for record in records:
        assert record["modes"]["mean"]["recovered"] in (0.0,) or np.isnan(record["modes"]["mean"]["recovered"])
        assert record["modes"]["self"]["loss_delta"] == pytest.approx(0.0, abs=1e-12)
        if record["modes"]["mean"]["loss_delta"] != 0:
            assert record["modes"]["self"]["recovered"] == pytest.approx(1.0)
    for z, original in zip(harness.states.z[1:], before):
        assert torch.equal(z, original)
    with pytest.raises(ValueError, match="mean"):
        list(unit_sweep(harness, [(1, 0)], {"self": replacements["self"]}))


def test_unit_sweep_contrasts_are_paired_kl_differences():
    harness = _harness()
    fit = torch.ones(40, dtype=torch.bool)
    replacements = {
        "mean": {k: mean_values(harness.states.z[k], fit) for k in (1, 2, 3)},
        "self": {k: harness.states.z[k].clone() for k in (1, 2, 3)},
    }
    (record,) = unit_sweep(harness, [(2, 1)], replacements, contrasts=[("mean", "self")])
    assert "contrasts" not in next(iter(unit_sweep(harness, [(2, 1)], replacements)))
    contrast = record["contrasts"]["mean-self"]
    # the unit's own values leave the model unchanged, so the whole of the ablation's KL is saved
    assert contrast["delta"] == pytest.approx(record["modes"]["mean"]["kl"])
    assert contrast["se"] == pytest.approx(record["modes"]["mean"]["kl_se"])
    assert record["modes"]["self"]["kl"] == pytest.approx(0.0, abs=1e-12)


def test_layer_replacements_and_weak_sweep():
    harness = _harness()
    fit = torch.ones(40, dtype=torch.bool)
    out = layer_replacements(harness, 2, {"mean": mean_values(harness.states.z[2], fit), "self": harness.states.z[2].clone()})
    for key in ("recovered", "recovered_mrr", "recovered_kl"):
        assert out["mean"][key] == 0.0 or np.isnan(out["mean"][key])
    assert out["self"]["recovered"] == pytest.approx(1.0) and out["self"]["recovered_kl"] == pytest.approx(1.0)
    rows = weak_sweep(harness, 2, [0.0, 0.5])
    assert [r["fraction"] for r in rows] == [0.0, 0.5] and all("kl" in r for r in rows)


def test_parse_units():
    assert parse_units(["2:5", "1:0"], 3, 8) == [(2, 5), (1, 0)]
    assert parse_units(["3"], 3, 4) == [(3, c) for c in range(4)]
    assert len(parse_units(["all"], 3, 4)) == 12
    with pytest.raises(ValueError, match="No unit"):
        parse_units(["4:0"], 3, 8)


def test_main_writes_every_output_and_resumes(inputs_dir, checkpoint, tmp_path):
    out = tmp_path / "replace"
    args = [
        f"--inputs-dir={inputs_dir}", f"--checkpoint={checkpoint}", f"--output-dir={out}", "--device=cpu",
        "--num-loss-triples=40", "--num-rank-triples=10", "--max-block-edges=50",
    ]
    main(args + ["--units", "3:1", "1:0", "--whole-layers", "--weak-fractions", "0.5", "0.9"])
    reference = json.loads((out / "reference.json").read_text())
    assert reference["epoch"] == 1 and reference["category_groups"] >= 1 and 0 < reference["reference"]["mrr"] <= 1
    layers = json.loads((out / "layers.json").read_text())
    assert set(layers) == {"1", "2", "3"} and set(layers["1"]) == {"mean", "category"}
    weak = json.loads((out / "weak.json").read_text())
    assert [r["fraction"] for r in weak["2"]] == [0.5, 0.9]
    records = [json.loads(line) for line in (out / "units.jsonl").read_text().splitlines()]
    assert [(r["layer"], r["channel"]) for r in records] == [(3, 1), (1, 0)]
    assert set(records[0]["modes"]) == {"mean", "category"}

    main(args + ["--units", "3"])  # 3:1 is already done
    records = [json.loads(line) for line in (out / "units.jsonl").read_text().splitlines()]
    assert sorted((r["layer"], r["channel"]) for r in records) == sorted({(3, c) for c in range(8)} | {(1, 0)})
    assert load_inputs(inputs_dir).num_nodes == 60
