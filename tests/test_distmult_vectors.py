import json

import numpy as np
import pytest
import torch
from scipy import sparse

from cleangat import distmult_vectors as dv
from cleangat import distmult_vectors_run as run
from cleangat.graph_data import KnownTriples, RelationPools, Triples, load_inputs
from cleangat.kge import KGEConfig, train_kge
from cleangat.replace import build_eval_set
from cleangat.rotate import random_rotation
from tests.conftest import write_inputs

NAMES = ["has_participant", "affects:abundance", "affects:transport:increased", "subclass_of"]


@pytest.fixture(scope="module")
def lipid_inputs(tmp_path_factory):
    """The synthetic inputs with the relation names and pathway series the lipid block is defined by."""
    directory = write_inputs(tmp_path_factory.mktemp("dv") / "inputs", num_nodes=260, num_edges=4000)
    lines = (directory / "nodes.tsv").read_text().splitlines()
    for i in range(1, 41):
        lines[i] = f"{i - 1}\tSMPDB:{i}\tPathway\tCardiolipin Biosynthesis CL({i}:0/{i}:1)"
    (directory / "nodes.tsv").write_text("\n".join(lines) + "\n")
    (directory / "edge_types.json").write_text(json.dumps([{"name": n, "count": 0} for n in NAMES]))
    return directory


@pytest.fixture(scope="module")
def checkpoints(lipid_inputs, tmp_path_factory):
    out = []
    for seed in (0, 1):
        folder = tmp_path_factory.mktemp("runs") / f"seed{seed}"
        train_kge(KGEConfig(inputs_dir=lipid_inputs, output_dir=folder, model="distmult", dim=8, epochs=2, batch_size=256, learning_rate=0.05, eval_triples=50, eval_candidates=20, seed=seed, device="cpu"))
        out.append(next(folder.glob("*.pt")))
    return out


@pytest.fixture(scope="module")
def model(lipid_inputs, checkpoints):
    inputs = load_inputs(lipid_inputs)
    pools = RelationPools.from_train(inputs.triples["train"], inputs.num_relations)
    known = KnownTriples.from_triples(list(inputs.triples.values()), inputs.num_nodes, inputs.num_relations)
    return (*dv.normalise(*dv.load_vectors(checkpoints[0])), build_eval_set(inputs.triples["valid"], pools, known, 0, 60, 40, num_candidates=30))


def direct(nodes, weights, eval_set):
    return dv.score_vectors(nodes, weights, eval_set)


def without(nodes, axis):
    return nodes - torch.outer(nodes @ axis, axis)


def test_normalising_moves_scale_and_changes_no_score(checkpoints, model):
    raw = dv.load_vectors(checkpoints[0])
    nodes, weights, eval_set = model
    assert torch.allclose(nodes.square().mean(dim=0), torch.ones(8), atol=1e-5)
    np.testing.assert_allclose(direct(*raw, eval_set).logits, direct(nodes, weights, eval_set).logits, rtol=1e-3, atol=1e-5)
    with pytest.raises(ValueError, match="zero at every node"):
        dv.normalise(torch.zeros(3, 2), torch.ones(1, 2))


def test_only_a_distmult_checkpoint_is_read(tmp_path):
    torch.save({"kind": "kge", "model_config": {"model": "rotate"}}, tmp_path / "x.pt")
    with pytest.raises(ValueError, match="not a DistMult"):
        dv.load_vectors(tmp_path / "x.pt")


def test_untrained_vectors_are_where_training_starts(lipid_inputs, tmp_path):
    train_kge(KGEConfig(inputs_dir=lipid_inputs, output_dir=tmp_path / "r", model="distmult", dim=8, epochs=1, learning_rate=1e-12, eval_triples=20, eval_candidates=10, seed=3, device="cpu"))
    trained = dv.load_vectors(next((tmp_path / "r").glob("*.pt")))
    start = dv.untrained_vectors(260, 4, 8, seed=3)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(trained, start))


@pytest.mark.parametrize("turned", [False, True])
def test_unit_pass_agrees_with_changing_the_vectors(model, turned):
    nodes, weights, eval_set = model
    axes = random_rotation(8, torch.Generator().manual_seed(0), torch.float32) if turned else torch.eye(8)
    passed = dv.unit_pass(nodes, weights, axes, eval_set, keep=(1, 3, 8), orders={"given": torch.arange(8).expand(4, -1)})
    whole = direct(nodes, weights, eval_set)
    assert passed["reciprocal"].mean() == pytest.approx(whole.mrr, abs=1e-6)
    for unit in (0, 5):
        assert passed["removed"][unit] == pytest.approx(direct(without(nodes, axes[unit]), weights, eval_set).mrr, abs=2e-2 if turned else 1e-6)
    assert passed["keep"] == [1, 3, 8]
    for kept in passed["kept"].values():
        assert kept[:, -1].mean() == pytest.approx(whole.mrr, abs=1e-2)  # every unit kept; sums in another order can break a tie
    if not turned:
        only = nodes.clone()
        only[:, 3:] = 0
        assert passed["kept"]["given"][:, 1].mean() == pytest.approx(direct(only, weights, eval_set).mrr, abs=1e-2)


def test_margins_add_up_and_loss_changes_agree_with_removing_the_unit(model):
    nodes, weights, eval_set = model
    axes = random_rotation(8, torch.Generator().manual_seed(1), torch.float32)
    relation, native = dv.margins(nodes, weights, torch.eye(8), eval_set)
    _, other = dv.margins(nodes, weights, axes, eval_set)
    np.testing.assert_allclose(native.sum(axis=1), other.sum(axis=1), rtol=1e-3, atol=1e-4)
    first = eval_set.candidates[0, 0]
    score = (nodes[eval_set.rank_src[0]] * weights[eval_set.rank_rel[0]] * nodes[first]).sum(dim=1).numpy()
    rivals = eval_set.rival[0, 0]
    assert native[0].sum() == pytest.approx(score[0] - score[rivals].mean(), rel=1e-3, abs=1e-4)
    assert (relation[:40] == eval_set.rank_rel).all()
    change = dv.loss_changes(nodes, weights, axes, eval_set)
    expected = direct(without(nodes, axes[2]), weights, eval_set).example_loss - direct(nodes, weights, eval_set).example_loss
    np.testing.assert_allclose(change[2], expected, atol=1e-4)


def test_amounts_can_be_given_as_a_sparse_code(model):
    nodes, weights, eval_set = model
    code = sparse.csr_matrix(nodes.numpy())
    for measure in (lambda **k: dv.margins(nodes, weights, torch.eye(8), eval_set, **k)[1], lambda **k: dv.loss_changes(nodes, weights, torch.eye(8), eval_set, **k)):
        np.testing.assert_allclose(measure(amounts=code), measure(), atol=1e-5)


def test_block_rotation_mixes_only_inside_blocks():
    order = np.array([3, 0, 4, 1, 2])
    turn = dv.block_rotation(5, 2, order, torch.Generator().manual_seed(0))
    assert torch.allclose(turn @ turn.T, torch.eye(5), atol=1e-5)
    allowed = {frozenset(p) for p in ((3, 0), (4, 1))}
    for i, j in np.argwhere(turn.abs().numpy() > 1e-7):
        assert i == j or frozenset((i, j)) in allowed


def test_weights_split_into_signs_and_sizes():
    parts = dv.weight_parts(torch.tensor([[1.0, -3.0], [-2.0, -2.0]]))
    assert parts["signs"].tolist() == [[2, -2], [-2, -2]] and parts["sizes"].tolist() == [[1, 3], [2, 2]]


def test_similar_positions_are_put_together():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((2, 30))
    weights = np.stack([a, b, a + 0.01 * rng.standard_normal(30), b + 0.01 * rng.standard_normal(30)], axis=1)
    order = dv.similar_order(weights).tolist()
    assert {frozenset(order[:2]), frozenset(order[2:])} == {frozenset((0, 2)), frozenset((1, 3))}


def test_concentration_counts_units():
    margin = np.array([[1.0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0], [2, -2, 0, 0]])
    found = dv.concentration(np.array([0, 0, 1, 1]), margin, minimum=2)
    np.testing.assert_allclose(found["per_prediction"], [1, 4, 2])
    np.testing.assert_allclose(found["largest"], [1, 0.25, 0.5])
    assert found["relations"].tolist() == [0, 1]
    np.testing.assert_allclose(found["per_relation"], [(2.5**2) / (1 + 0.75), 2])


def test_relation_order_uses_the_relation_and_falls_back_to_all():
    order = dv.relation_order(np.array([0, 2]), np.array([[1.0, 3, 0], [9, 0, 1]]), 3)
    assert order[0].tolist() == [1, 0, 2] and order[2].tolist() == [0, 2, 1] and order[1].tolist() == [0, 1, 2]


def test_matching_finds_a_permuted_and_flipped_basis():
    rng = np.random.default_rng(0)
    first = rng.standard_normal((500, 6)).astype(np.float32)
    shuffle = rng.permutation(6)
    second = first[:, shuffle] * np.array([1, -1, 1, 1, -1, 2], dtype=np.float32)
    found = dv.matching(first, second)
    np.testing.assert_allclose(found["matched"], 1, atol=1e-4)
    assert (shuffle[found["partner"]] == np.arange(6)).all()
    np.testing.assert_allclose(dv.predicted_by(first, second), 1, atol=1e-4)
    assert dv.predicted_by(first, rng.standard_normal((500, 6)).astype(np.float32)).max() < 0.1
    weights = rng.standard_normal((40, 6))
    np.testing.assert_allclose(dv.profile_agreement(weights, weights[:, shuffle], found["partner"]), 1, atol=1e-6)


def test_sparse_and_dense_correlations_agree():
    rng = np.random.default_rng(0)
    a, b = (np.where(rng.random((300, 5)) < 0.2, rng.random((300, 5)), 0).astype(np.float32) for _ in range(2))
    np.testing.assert_allclose(dv.correlations(sparse.csc_matrix(a), sparse.csc_matrix(b)), dv.correlations(a, b), atol=1e-4)
    a[:, 0] = 0
    assert (dv.correlations(sparse.csc_matrix(a), sparse.csc_matrix(b))[0] == 0).all()
    with pytest.raises(ValueError, match="both sparse"):
        dv.correlations(a, sparse.csc_matrix(b))


def test_triples_are_spread_over_relations():
    triples = Triples(np.arange(12), np.array([0] * 9 + [1] * 2 + [2]), np.arange(12))
    taken = run.spread_over_relations(triples, 3, np.random.default_rng(0))
    assert np.bincount(taken.rel).tolist() == [3, 2, 1] and len(set(taken.src.tolist())) == 6


def test_keeping_few_numbers_per_node():
    x = torch.tensor([[3.0, -4.0, 1.0], [0.5, 0.1, -0.2]])
    assert run.few_positions(x, 1).tolist() == [[0, -4, 0], [0.5, 0, 0]]
    many = torch.randn(50, 4, generator=torch.Generator().manual_seed(0))
    for adaptive in (True, False):
        assert torch.allclose(run.few_directions(many, 4, adaptive), many, atol=1e-4)
    errors = [float((run.few_directions(many, 2, adaptive) - many).square().sum()) for adaptive in (True, False)]
    assert 0 < errors[0] < errors[1]


def test_every_job_runs_end_to_end(lipid_inputs, checkpoints, tmp_path, monkeypatch):
    from cleangat import node_concepts, sae

    monkeypatch.setattr(node_concepts, "MIN_CONCEPT", 5)
    monkeypatch.setattr(run, "MIN_PROFILE_EDGES", 10)
    monkeypatch.setattr(run, "MIN_GROUP_EDGES", 20)
    monkeypatch.setattr(run, "STRONGEST", 20)
    inputs, first = ["--inputs-dir", str(lipid_inputs)], str(checkpoints[0])
    kept = ["--families-dir", str(tmp_path / "families")]
    run.main(["families", *inputs, "--output-dir", str(tmp_path / "families")])
    run.main(["scores", *inputs, "--checkpoint", first, "--rank-triples", "200", "--output", str(tmp_path / "scores.json")])
    scores = json.loads((tmp_path / "scores.json").read_text())
    assert set(scores["bases"]) == {"positions", "random", "principal"} and len(scores["bases"]["random"]) == run.DRAWS
    assert len(scores["bases"]["positions"][0]["removed"]) == 8 and {r["block"] for r in scores["rotations"]} == {2, 4, 8}
    run.main(["agreement", *inputs, *kept, "--checkpoints", *map(str, checkpoints), "--output", str(tmp_path / "agreement.json")])
    assert [(p["first"], p["second"]) for p in json.loads((tmp_path / "agreement.json").read_text())["pairs"]] == [(0, 1), (1, 0)]

    monkeypatch.setattr("cleangat.directions.analyse_layer", lambda values, facts, text, rng: {"shape": list(values.shape)})
    np.save(tmp_path / "gat.npy", np.random.default_rng(0).standard_normal((8, 260)).astype(np.float32))
    for name, source in (("own", ["--checkpoint", first]), ("start", ["--checkpoint", first, "--untrained"]), ("gat", ["--gat", str(tmp_path / "gat.npy")])):
        run.main(["concepts", *inputs, *kept, *source, "--output", str(tmp_path / f"{name}.json")])
    own = json.loads((tmp_path / "own.json").read_text())
    assert set(own["sets"]) == {"units", "random", "shuffled within type", "principal"} and own["layer"]["shape"] == [8, 260]
    assert len(own["sets"]["units"]["all"]["kappa"]) == 8 and set(own["sets"]["units"]["ends"]) == {"1", "-1"}

    for steps in ("30", "0"):
        sae.main(["--checkpoint", first, "--output", str(tmp_path / f"sae{steps}.pt"), "--features", "16", "--k", "3", "--steps", steps, "--batch-size", "64"])
    run.main(["sae", *inputs, *kept, "--sae", str(tmp_path / "sae30.pt"), "--rank-triples", "200", "--output", str(tmp_path / "sae.json")])
    found = json.loads((tmp_path / "sae.json").read_text())
    assert set(found["rebuilds"]) == {"sae", "largest positions", "principal, fixed", "principal, each node's own"} and len(found["active_nodes"]) == 16
    assert all({"mrr", "mrr_off_lipids", "mrr_test"} <= set(row) for row in (found, *found["rebuilds"].values()))
    run.main(["sae-agreement", *inputs, *kept, "--saes", str(tmp_path / "sae30.pt"), str(tmp_path / "sae30.pt"), str(tmp_path / "sae0.pt"), "--output", str(tmp_path / "both.json")])
    same, other = json.loads((tmp_path / "both.json").read_text())["pairs"]
    assert min(same["matched"]) == pytest.approx(1, abs=1e-4) and np.mean(other["matched"]) < 1


def test_a_blind_store_holds_each_kind_and_its_key_stays_outside(checkpoints, lipid_inputs, tmp_path):
    from cleangat import sae
    from cleangat.units import load_key

    first = str(checkpoints[0])
    for steps in ("20", "0"):
        sae.main(["--checkpoint", first, "--output", str(tmp_path / f"s{steps}.pt"), "--features", "12", "--k", "3", "--steps", steps, "--batch-size", "64"])
    argv = ["blind", "--checkpoint", first, "--sae", str(tmp_path / "s20.pt"), "--untrained-sae", str(tmp_path / "s0.pt"), "--work-dir", str(tmp_path / "work"), "--out-dir", str(tmp_path / "blind"),
            "--per-kind", "2", "--min-active", "1", "--batch-size", "4"]
    run.main([*argv, "--key", str(tmp_path / "key.json")])
    key = load_key(tmp_path / "key.json")
    kinds = [(unit.model, unit.kind) for unit in key.values()]
    assert all(kinds.count(kind) == 2 for kind in (("autoencoder", "channel"), ("autoencoder", "random_init"), ("distmult", "channel"), ("distmult", "rotated"))) and len(kinds) == 8
    store = np.load(tmp_path / "blind" / "layer_1.npy")
    position = next(unit for unit in key.values() if (unit.model, unit.kind) == ("distmult", "channel"))
    x = np.load(tmp_path / "work" / "positions" / "layer_1.npy")[position.channel]
    assert np.corrcoef(store[position.index], x)[0, 1] == pytest.approx(1, abs=1e-5)
    run.main(["label-lipids", "--inputs-dir", str(lipid_inputs), "--blind-dir", str(tmp_path / "blind"), "--output", str(tmp_path / "lipids.json")])
    shares = json.loads((tmp_path / "lipids.json").read_text())
    assert set(shares) == {str(i) for i in range(8)} and all(0 <= v <= 1 for v in shares.values())
    more = [str(tmp_path / "more") if a == str(tmp_path / "blind") else a for a in argv]
    run.main([*more, "--key", str(tmp_path / "more.json"), "--exclude-key", str(tmp_path / "key.json")])
    first, second = (json.loads((tmp_path / name).read_text()) for name in ("key.json", "more.json"))
    assert not set(first["features"]["trained"]) & set(second["features"]["trained"]) and not set(first["features"]["untrained"]) & set(second["features"]["untrained"])
    positions = [{u["channel"] for u in k["units"] if (u["model"], u["kind"]) == ("distmult", "channel")} for k in (first, second)]
    assert not positions[0] & positions[1]
    with pytest.raises(SystemExit, match="must not be inside"):
        run.main([*argv, "--key", str(tmp_path / "blind" / "key.json")])


def test_labelled_directions_are_swapped_for_what_their_labels_predict(checkpoints, lipid_inputs, tmp_path):
    from cleangat import sae
    from cleangat.units import load_key

    first = str(checkpoints[0])
    for steps in ("20", "0"):
        sae.main(["--checkpoint", first, "--output", str(tmp_path / f"s{steps}.pt"), "--features", "12", "--k", "3", "--steps", steps, "--batch-size", "64"])
    run.main(["blind", "--checkpoint", first, "--sae", str(tmp_path / "s20.pt"), "--untrained-sae", str(tmp_path / "s0.pt"), "--work-dir", str(tmp_path / "work"), "--out-dir", str(tmp_path / "blind"),
              "--per-kind", "3", "--min-active", "1", "--batch-size", "4", "--key", str(tmp_path / "key.json")])
    labels = tmp_path / "labels" / "batch1"
    labels.mkdir(parents=True)
    argv = ["label-rewrite", "--inputs-dir", str(lipid_inputs), "--checkpoint", first, "--sae", str(tmp_path / "s20.pt"), "--keys", str(tmp_path / "key.json"), "--labels", str(tmp_path / "labels"),
            "--rank-triples", "100", "--output", str(tmp_path / "rewrite.json")]
    with pytest.raises(ValueError, match="0 labels for unit"):
        run.main(argv)
    for unit in load_key(tmp_path / "key.json").values():
        label = {"layer": 1, "channel": unit.index, "positive": {"text": "well connected", "rule": {"log1p": {"degree": {}}}}, "negative": None}
        (labels / f"L1_C{unit.index:03d}.json").write_text(json.dumps(label))
    run.main(argv)
    found = json.loads((tmp_path / "rewrite.json").read_text())
    assert len(found["directions"]) == 3 and found["of"] == 12 and set(found["swapped"]) == {"as rebuilt", "mean", "none", "label", "type", "shuffled", "label, nodes only", "type, nodes only", "shuffled, nodes only"}
    nodes, weights = dv.normalise(*dv.load_vectors(checkpoints[0]))
    x, length = sae.unit_length(nodes)
    rebuilt = sae.encode(sae.load_sae(tmp_path / "s20.pt")[0], x)[1] * length
    held_out = run.eval_sets(load_inputs(lipid_inputs), 100)[0]
    assert found["swapped"]["as rebuilt"]["loss"] == pytest.approx(direct(rebuilt, weights, held_out).loss, rel=1e-3)
    assert found["swapped"]["label"]["loss"] != found["swapped"]["mean"]["loss"]
