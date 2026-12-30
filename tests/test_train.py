import json

import numpy as np
import pytest
import torch

from cleangat import train as train_module
from cleangat.graph_data import KnownTriples, RelationPools, Triples, build_message_graph, load_inputs, pair_keys
from cleangat.model import GATLinkPredictor, ModelConfig
from cleangat.train import (
    TrainConfig,
    check_resumable,
    encode_batch,
    latest_checkpoint,
    main,
    pick_device,
    sample_negatives,
    train,
)


def _config(inputs_dir, output_dir, **overrides):
    base = dict(
        inputs_dir=inputs_dir, output_dir=output_dir, epochs=1, batch_size=64, hidden=8, heads=2, layers=2,
        fanouts=[3, 2], eval_every=0, eval_triples=20, eval_candidates=10, max_block_edges=50, device="cpu",
    )
    return TrainConfig(**(base | overrides))


def test_pick_device_honours_an_explicit_name():
    assert pick_device("cpu") == torch.device("cpu")


def test_pick_device_auto_returns_something_usable():
    assert pick_device("auto").type in {"cpu", "cuda", "mps"}


def test_negatives_corrupt_one_end_and_keep_the_relation():
    positives = Triples(np.array([0, 1]), np.array([0, 0]), np.array([5, 6]))
    pools = RelationPools.from_train(Triples(np.arange(20) % 5, np.zeros(20, dtype=np.int64), np.arange(20) + 30), 1)
    known = KnownTriples.from_triples([positives], num_nodes=100, num_relations=1)
    negatives, unusable = sample_negatives(positives, pools, known, num_negatives=4, rng=np.random.default_rng(0))
    assert len(negatives) == 8 and not unusable.any()
    assert negatives.rel.tolist() == [0] * 8
    for i, (s, d) in enumerate(zip(negatives.src, negatives.dst)):
        original_src, original_dst = positives.src[i // 4], positives.dst[i // 4]
        assert (s == original_src) != (d == original_dst) or (s != original_src and d != original_dst) is False


def test_negatives_avoid_known_true_triples():
    """Every corruption that lands on a real edge is redrawn, so none of the negatives is true."""
    rng = np.random.default_rng(0)
    heads, tails = rng.integers(0, 20, 40), rng.integers(20, 40, 40)  # sparse in a 20x20 space
    train_triples = Triples(heads, np.zeros(40, dtype=np.int64), tails)
    pools = RelationPools.from_train(train_triples, 1)
    known = KnownTriples.from_triples([train_triples], num_nodes=100, num_relations=1)
    positives = train_triples.take(np.arange(10))
    negatives, unusable = sample_negatives(positives, pools, known, num_negatives=4, rng=np.random.default_rng(0))
    assert not unusable.any()
    assert not known.contains(negatives.src, negatives.rel, negatives.dst).any()


def test_negatives_that_stay_true_are_counted_not_hidden():
    """A relation with one subject and one object has no false triple to find; say so, don't hide it."""
    only = Triples(np.array([0]), np.array([0]), np.array([1]))
    pools = RelationPools.from_train(only, 1)
    known = KnownTriples.from_triples([only], num_nodes=2, num_relations=1)
    negatives, unusable = sample_negatives(only, pools, known, num_negatives=2, rng=np.random.default_rng(0))
    assert unusable.all() and len(negatives) == 2


def test_negatives_draw_both_sides():
    positives = Triples(np.zeros(50, dtype=np.int64), np.zeros(50, dtype=np.int64), np.full(50, 99))
    pools = RelationPools.from_train(Triples(np.arange(60), np.zeros(60, dtype=np.int64), np.arange(60) + 100), 1)
    known = KnownTriples.from_triples([positives], num_nodes=200, num_relations=1)
    negatives, _ = sample_negatives(positives, pools, known, num_negatives=4, rng=np.random.default_rng(0))
    assert (negatives.src != 0).any() and (negatives.dst != 99).any()


def test_encode_batch_hides_every_scored_pair(inputs_dir, monkeypatch):
    """Positives and negatives alike lose their edges, so neither presence nor absence leaks the label."""
    inputs = load_inputs(inputs_dir)
    graph = build_message_graph(inputs.triples["train"], inputs.num_nodes, inputs.num_relations)
    model = GATLinkPredictor(_config(inputs_dir, inputs_dir).model_config(inputs.feature_dim, inputs.num_relations, inputs.num_nodes))
    scored = inputs.triples["train"].take(np.arange(16))

    captured = {}
    original = train_module.sample_subgraph

    def spy(graph_arg, seeds, fanouts, rng, exclude_pairs=None):
        captured["subgraph"] = original(graph_arg, seeds, fanouts, rng, exclude_pairs=exclude_pairs)
        return captured["subgraph"]

    monkeypatch.setattr(train_module, "sample_subgraph", spy)
    encode_batch(
        model, torch.from_numpy(inputs.text), torch.from_numpy(inputs.categories), graph, scored,
        [10, 10], np.random.default_rng(0), torch.device("cpu"),
    )
    subgraph = captured["subgraph"]
    real = subgraph.edge_type != graph.self_loop_type
    present = pair_keys(subgraph.nodes[subgraph.src[real]], subgraph.nodes[subgraph.dst[real]], graph.num_nodes)
    assert not np.isin(present, pair_keys(scored.src, scored.dst, graph.num_nodes)).any()


def test_encode_batch_returns_rows_for_each_scored_triple(inputs_dir):
    inputs = load_inputs(inputs_dir)
    graph = build_message_graph(inputs.triples["train"], inputs.num_nodes, inputs.num_relations)
    config = _config(inputs_dir, inputs_dir)
    model = GATLinkPredictor(config.model_config(inputs.feature_dim, inputs.num_relations, inputs.num_nodes))
    scored = inputs.triples["train"].take(np.arange(12))
    h_src, h_dst, rel = encode_batch(
        model, torch.from_numpy(inputs.text), torch.from_numpy(inputs.categories), graph, scored,
        config.fanouts, np.random.default_rng(0), torch.device("cpu"),
    )
    assert h_src.shape == (12, config.hidden) and h_dst.shape == (12, config.hidden)
    assert rel.tolist() == scored.rel.tolist()


def test_train_writes_checkpoints_config_and_metrics(inputs_dir, tmp_path):
    output = tmp_path / "run"
    train(_config(inputs_dir, output, epochs=2, eval_every=1))
    assert sorted(p.name for p in output.glob("*.pt")) == ["checkpoint_epoch_0001.pt", "checkpoint_epoch_0002.pt"]
    assert json.loads((output / "config.json").read_text())["batch_size"] == 64
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [1, 2]
    assert all("mrr" in r["valid"] for r in rows)
    # Corruptions that stay true are dropped from the loss, and the count is reported.
    assert all(r["negatives_dropped_as_true"] >= 0 for r in rows)


def test_training_reduces_the_loss(inputs_dir, tmp_path):
    train(_config(inputs_dir, tmp_path / "run", epochs=6, learning_rate=0.01))
    losses = [json.loads(line)["loss"] for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert losses[-1] < losses[0]


def test_training_resumes_from_the_last_checkpoint(inputs_dir, tmp_path, capsys):
    output = tmp_path / "run"
    train(_config(inputs_dir, output, epochs=2))
    first = torch.load(output / "checkpoint_epoch_0002.pt", map_location="cpu", weights_only=False)
    train(_config(inputs_dir, output, epochs=4))
    assert "Resuming from checkpoint_epoch_0002.pt at epoch 2" in capsys.readouterr().out
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [1, 2, 3, 4]
    resumed = torch.load(output / "checkpoint_epoch_0003.pt", map_location="cpu", weights_only=False)
    assert resumed["epoch"] == 3
    assert not torch.equal(first["model_state"]["input_proj.weight"], resumed["model_state"]["input_proj.weight"])


def test_resuming_with_a_changed_config_is_an_error(inputs_dir, tmp_path):
    output = tmp_path / "run"
    train(_config(inputs_dir, output, epochs=1))
    with pytest.raises(ValueError, match="does not match"):
        train(_config(inputs_dir, output, epochs=2, hidden=16))


def test_resuming_may_change_only_the_run_length_and_device(inputs_dir, tmp_path):
    output = tmp_path / "run"
    train(_config(inputs_dir, output, epochs=1, checkpoint_every=1))
    saved = torch.load(output / "checkpoint_epoch_0001.pt", map_location="cpu", weights_only=False)
    check_resumable(saved, _config(inputs_dir, output, epochs=99, device="cpu", eval_every=3))


def test_latest_checkpoint_picks_the_highest_epoch(tmp_path):
    assert latest_checkpoint(tmp_path) is None
    for epoch in (2, 10, 7):
        (tmp_path / f"checkpoint_epoch_{epoch:04d}.pt").touch()
    assert latest_checkpoint(tmp_path).name == "checkpoint_epoch_0010.pt"


def test_max_batches_per_epoch_shortens_an_epoch(inputs_dir, tmp_path):
    train(_config(inputs_dir, tmp_path / "run", batch_size=8, max_batches_per_epoch=2))
    row = json.loads((tmp_path / "run" / "metrics.jsonl").read_text().splitlines()[0])
    # two batches of 8 positives plus 4 negatives each, less any negative that was really true
    assert row["scored_examples"] == 2 * 8 * 5 - row["negatives_dropped_as_true"]


def test_cli_runs_a_short_job(inputs_dir, tmp_path):
    output = tmp_path / "run"
    main([
        "--inputs-dir", str(inputs_dir), "--output-dir", str(output), "--epochs", "1", "--batch-size", "32",
        "--hidden", "8", "--heads", "2", "--layers", "2", "--fanouts", "3", "2", "--eval-every", "0",
        "--max-block-edges", "50", "--device", "cpu",
    ])
    assert (output / "checkpoint_epoch_0001.pt").exists()


def test_cli_rejects_a_fanout_per_layer_mismatch(inputs_dir, tmp_path):
    with pytest.raises(ValueError, match="one fanout per layer"):
        main([
            "--inputs-dir", str(inputs_dir), "--output-dir", str(tmp_path / "run"),
            "--layers", "3", "--fanouts", "3", "2", "--device", "cpu",
        ])


def test_cli_flags_turn_off_residuals_and_layernorm(inputs_dir, tmp_path):
    output = tmp_path / "run"
    main([
        "--inputs-dir", str(inputs_dir), "--output-dir", str(output), "--epochs", "1", "--batch-size", "32",
        "--hidden", "8", "--heads", "2", "--layers", "2", "--fanouts", "3", "2", "--eval-every", "0",
        "--no-residual", "--no-layernorm", "--max-block-edges", "50", "--device", "cpu",
    ])
    saved = torch.load(output / "checkpoint_epoch_0001.pt", map_location="cpu", weights_only=False)
    assert saved["model_config"]["residual"] is False and saved["model_config"]["layernorm"] is False
    assert not any(key.startswith("norms.") for key in saved["model_state"])


def test_negatives_that_are_really_edges_never_reach_the_loss(inputs_dir, tmp_path, monkeypatch):
    """With every corruption marked true, only the positives are scored."""
    monkeypatch.setattr(
        train_module,
        "sample_negatives",
        lambda positives, pools, known, num_negatives, rng, **_: (
            Triples(
                np.repeat(positives.src, num_negatives),
                np.repeat(positives.rel, num_negatives),
                np.repeat(positives.dst, num_negatives),
            ),
            np.ones(len(positives) * num_negatives, dtype=bool),
        ),
    )
    train(_config(inputs_dir, tmp_path / "run", batch_size=16, max_batches_per_epoch=2))
    row = json.loads((tmp_path / "run" / "metrics.jsonl").read_text().splitlines()[0])
    assert row["scored_examples"] == 32 and row["negatives_dropped_as_true"] == 128


def test_peak_gpu_memory_is_reported_only_on_cuda(inputs_dir, tmp_path):
    """The metric exists to size the batch on the H100; on CPU there is nothing to report."""
    train(_config(inputs_dir, tmp_path / "run", batch_size=16, max_batches_per_epoch=1))
    row = json.loads((tmp_path / "run" / "metrics.jsonl").read_text().splitlines()[0])
    assert ("peak_gpu_gb" in row) == (pick_device("auto").type == "cuda")


def test_validation_logs_a_relation_average_over_supported_relations(inputs_dir, tmp_path, monkeypatch):
    """Too few validation triples here for any relation to count, and the log says so instead of averaging noise."""
    train(_config(inputs_dir, tmp_path / "run", epochs=1, eval_every=1))
    valid = json.loads((tmp_path / "run" / "metrics.jsonl").read_text().splitlines()[0])["valid"]
    assert valid["relation_mean_mrr"] is None and valid["relations_averaged"] == 0
    assert sum(valid["per_relation_triples"].values()) == valid["num_triples"]

    monkeypatch.setattr("cleangat.evaluate.MIN_RELATION_TRIPLES", 1)
    monkeypatch.setattr("cleangat.evaluate.supported_relations", lambda counts, limit: np.flatnonzero(counts > 0))
    train(_config(inputs_dir, tmp_path / "other", epochs=1, eval_every=1))
    valid = json.loads((tmp_path / "other" / "metrics.jsonl").read_text().splitlines()[0])["valid"]
    assert valid["relations_averaged"] > 0 and 0 < valid["relation_mean_mrr"] <= 1


def test_excluded_nodes_are_never_trained_on_messaged_or_validated(inputs_dir, tmp_path, monkeypatch):
    excluded = np.arange(0, 20)
    np.save(tmp_path / "excluded.npy", excluded)
    seen = []
    real = train_module.encode_batch

    def spy(model, text, categories, graph, scored, fanouts, rng, device):
        seen.append((graph, scored))
        return real(model, text, categories, graph, scored, fanouts, rng, device)

    monkeypatch.setattr(train_module, "encode_batch", spy)
    config = _config(inputs_dir, tmp_path / "run", epochs=1, eval_every=1, exclude_nodes=tmp_path / "excluded.npy")
    train(config)
    for graph, scored in seen:
        positives = len(scored) // (1 + config.num_negatives)
        assert not np.isin(scored.src[:positives], excluded).any() and not np.isin(scored.dst[:positives], excluded).any()
        assert not np.isin(graph.src, excluded).any()
        assert (np.diff(graph.indptr)[excluded] == 0).all()
        # negatives are drawn from the remaining training edges, so they avoid the excluded nodes too
        assert not np.isin(scored.src, excluded).any() and not np.isin(scored.dst, excluded).any()
    inputs = load_inputs(inputs_dir)
    valid = inputs.triples["valid"]
    untouched = int((~(np.isin(valid.src, excluded) | np.isin(valid.dst, excluded))).sum())
    row = json.loads((tmp_path / "run" / "metrics.jsonl").read_text().splitlines()[0])
    assert row["valid"]["num_triples"] == min(untouched, config.eval_triples)
    assert json.loads((tmp_path / "run" / "config.json").read_text())["exclude_nodes"] == str(tmp_path / "excluded.npy")


def test_a_run_without_exclusions_records_none_and_resumes_old_checkpoints(inputs_dir, tmp_path):
    config = _config(inputs_dir, tmp_path / "run", epochs=1)
    train(config)
    saved = torch.load(tmp_path / "run" / "checkpoint_epoch_0001.pt", weights_only=False)
    assert saved["train_config"]["exclude_nodes"] is None
    del saved["train_config"]["exclude_nodes"]  # a checkpoint written before the option existed
    train_module.check_resumable(saved, config)


def test_uniform_negatives_come_from_all_nodes_and_the_default_stream_is_unchanged():
    num_nodes, num_relations = 200, 1
    # the relation only ever links nodes 0..9, so its own pool cannot produce a node above 9
    train = Triples(np.arange(5), np.zeros(5, dtype=np.int64), np.arange(5, 10))
    pools = RelationPools.from_train(train, num_relations)
    known = KnownTriples.from_triples([train], num_nodes, num_relations)
    positives = train.take(np.tile(np.arange(5), 40))

    own, _ = sample_negatives(positives, pools, known, num_negatives=4, rng=np.random.default_rng(0))
    assert max(own.src.max(), own.dst.max()) <= 9
    again, _ = sample_negatives(positives, pools, known, num_negatives=4, rng=np.random.default_rng(0), uniform_share=0.0)
    assert np.array_equal(own.src, again.src) and np.array_equal(own.dst, again.dst)

    mixed, unusable = sample_negatives(positives, pools, known, num_negatives=4, rng=np.random.default_rng(0), uniform_share=0.5)
    outside = (mixed.src > 9) | (mixed.dst > 9)
    assert 0.35 < outside.mean() < 0.6  # about half are uniform, and nearly all of those land outside 0..9
    assert not known.contains(mixed.src[~unusable], mixed.rel[~unusable], mixed.dst[~unusable]).any()
    everywhere, _ = sample_negatives(positives, pools, known, num_negatives=4, rng=np.random.default_rng(0), uniform_share=1.0)
    assert ((everywhere.src > 9) | (everywhere.dst > 9)).mean() > 0.9


def test_uniform_negatives_are_a_recorded_setting_that_old_checkpoints_lack(inputs_dir, tmp_path):
    base = dict(inputs_dir=inputs_dir, epochs=1, batch_size=64, hidden=8, heads=2, layers=2, fanouts=[3, 2], eval_every=0, max_block_edges=50, device="cpu")
    train(TrainConfig(output_dir=tmp_path / "run", uniform_negatives=0.5, **base))
    saved = torch.load(tmp_path / "run" / "checkpoint_epoch_0001.pt", weights_only=False)
    assert saved["train_config"]["uniform_negatives"] == 0.5
    with pytest.raises(ValueError, match="uniform_negatives"):
        check_resumable(saved, TrainConfig(output_dir=tmp_path / "run", **base))
    # a checkpoint written before the setting existed was trained without it
    del saved["train_config"]["uniform_negatives"]
    check_resumable(saved, TrainConfig(output_dir=tmp_path / "run", **base))
    with pytest.raises(ValueError, match="uniform_negatives"):
        check_resumable(saved, TrainConfig(output_dir=tmp_path / "run", uniform_negatives=0.5, **base))


def test_the_rgcn_encoder_trains_validates_and_resumes(inputs_dir, tmp_path, capsys):
    """Full-graph validation and the checkpoint both have to carry the encoder, or a resumed or evaluated run is a GAT."""
    from cleangat.evaluate import evaluate_checkpoint
    from cleangat.model import TypedRGCNConv

    output = tmp_path / "run"
    main([
        "--inputs-dir", str(inputs_dir), "--output-dir", str(output), "--encoder", "rgcn", "--num-bases", "2", "--epochs", "1", "--batch-size", "64",
        "--hidden", "8", "--heads", "2", "--layers", "2", "--fanouts", "3", "2", "--eval-triples", "20", "--eval-candidates", "10", "--max-block-edges", "50", "--device", "cpu",
    ])
    saved = torch.load(output / "checkpoint_epoch_0001.pt", weights_only=False)
    assert saved["model_config"]["encoder"] == "rgcn" and saved["model_config"]["num_bases"] == 2
    assert 0 < json.loads((output / "metrics.jsonl").read_text())["valid"]["mrr"] <= 1
    train(_config(inputs_dir, output, encoder="rgcn", num_bases=2, epochs=2))
    assert "Resuming from checkpoint_epoch_0001.pt" in capsys.readouterr().out
    with pytest.raises(ValueError, match="does not match"):
        train(_config(inputs_dir, output, epochs=3))
    result = evaluate_checkpoint(inputs_dir, output / "checkpoint_epoch_0002.pt", "test", torch.device("cpu"), num_candidates=10, seed=0, limit=None)
    assert 0 < result["mrr"] <= 1
    from cleangat.extract import load_model

    assert all(isinstance(conv, TypedRGCNConv) for conv in load_model(output / "checkpoint_epoch_0002.pt", torch.device("cpu"))[0].convs)


def test_rgcn_training_reduces_the_loss(inputs_dir, tmp_path):
    train(_config(inputs_dir, tmp_path / "run", encoder="rgcn", num_bases=2, epochs=8, eval_every=0))
    rows = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["loss"] < rows[0]["loss"]


def test_a_run_with_no_layers_trains_the_scorer_on_each_nodes_own_inputs(inputs_dir, tmp_path):
    """--fanouts with nothing after it: no layers means no neighbours to sample."""
    output = tmp_path / "run"
    main([
        "--inputs-dir", str(inputs_dir), "--output-dir", str(output), "--layers", "0", "--fanouts", "--epochs", "6", "--batch-size", "64",
        "--hidden", "8", "--heads", "2", "--eval-triples", "20", "--eval-candidates", "10", "--device", "cpu",
    ])
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["loss"] < rows[0]["loss"] and 0 < rows[-1]["valid"]["mrr"] <= 1
    saved = torch.load(output / "checkpoint_epoch_0006.pt", weights_only=False)
    assert saved["model_config"]["layers"] == 0 and not any(key.startswith("convs.") for key in saved["model_state"])


def test_a_checkpoint_from_before_the_encoder_option_resumes_as_a_gat_and_not_as_anything_else(inputs_dir, tmp_path):
    config = _config(inputs_dir, tmp_path / "run", epochs=1)
    train(config)
    saved = torch.load(tmp_path / "run" / "checkpoint_epoch_0001.pt", weights_only=False)
    del saved["train_config"]["encoder"], saved["train_config"]["num_bases"]
    train_module.check_resumable(saved, config)
    with pytest.raises(ValueError, match="encoder"):
        train_module.check_resumable(saved, _config(inputs_dir, tmp_path / "run", encoder="rgcn"))


@pytest.mark.parametrize("features", [True, False])
def test_a_learned_vector_per_node_trains_validates_resumes_and_is_evaluated(inputs_dir, tmp_path, capsys, features):
    """The vector has to reach training batches, full-graph validation, the checkpoint and a later evaluation alike."""
    from cleangat.evaluate import evaluate_checkpoint
    from cleangat.extract import load_model

    output = tmp_path / "run"
    config = _config(inputs_dir, output, node_vectors=True, features=features, epochs=8, eval_every=8, eval_triples=20, eval_candidates=10)
    train(config)
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["loss"] < rows[0]["loss"] and 0 < rows[-1]["valid"]["mrr"] <= 1
    saved = torch.load(output / "checkpoint_epoch_0008.pt", weights_only=False)
    inputs = load_inputs(inputs_dir)
    assert saved["model_config"]["node_vectors"] == inputs.num_nodes and saved["model_config"]["features"] is features
    assert ("input_proj.weight" in saved["model_state"]) is features
    model = load_model(output / "checkpoint_epoch_0008.pt", torch.device("cpu"))[0]
    start = GATLinkPredictor(model.config)
    assert not torch.equal(model.node_emb.weight, start.node_emb.weight) and model.node_emb.weight.shape == (inputs.num_nodes, 8)
    result = evaluate_checkpoint(inputs_dir, output / "checkpoint_epoch_0008.pt", "test", torch.device("cpu"), num_candidates=10, seed=0, limit=None)
    assert 0 < result["mrr"] <= 1
    train(_config(inputs_dir, output, node_vectors=True, features=features, epochs=9, eval_every=0))
    assert "Resuming from checkpoint_epoch_0008.pt" in capsys.readouterr().out
    with pytest.raises(ValueError, match="node_vectors"):
        train(_config(inputs_dir, output, epochs=10, features=features) if features else _config(inputs_dir, output, epochs=10, node_vectors=False, features=True))


def test_a_model_needs_some_input_and_a_learned_vector_needs_the_node_ids():
    with pytest.raises(ValueError, match="needs node features"):
        ModelConfig(in_dim=6, num_relations=3, hidden=8, heads=2, features=False)
    model = GATLinkPredictor(ModelConfig(in_dim=6, num_relations=3, hidden=8, heads=2, node_vectors=5))
    x, ids = torch.randn(3, 6), torch.tensor([4, 0, 2])
    with pytest.raises(ValueError, match="pass node_ids"):
        model.initial_state(x)
    assert torch.allclose(model.initial_state(x, ids), model.input_proj(x) + model.node_emb.weight[ids])
    alone = GATLinkPredictor(ModelConfig(in_dim=6, num_relations=3, hidden=8, heads=2, node_vectors=5, features=False))
    assert alone.input_proj is None and torch.equal(alone.initial_state(None, ids), alone.node_emb.weight[ids])
    plain = GATLinkPredictor(ModelConfig(in_dim=6, num_relations=3, hidden=8, heads=2))
    assert plain.node_emb is None and torch.equal(plain.initial_state(x), plain.input_proj(x))


def test_a_checkpoint_from_before_node_vectors_resumes_as_a_model_without_them(inputs_dir, tmp_path):
    config = _config(inputs_dir, tmp_path / "run", epochs=1)
    train(config)
    saved = torch.load(tmp_path / "run" / "checkpoint_epoch_0001.pt", weights_only=False)
    del saved["train_config"]["node_vectors"], saved["train_config"]["features"]
    train_module.check_resumable(saved, config)
    with pytest.raises(ValueError, match="node_vectors"):
        train_module.check_resumable(saved, _config(inputs_dir, tmp_path / "run", node_vectors=True))


def test_nodes_left_out_of_validation_only_are_still_trained_on(inputs_dir, tmp_path, monkeypatch):
    excluded = np.arange(0, 20)
    np.save(tmp_path / "excluded.npy", excluded)
    scored, validated = [], []
    real_encode, real_evaluate = train_module.encode_batch, train_module.evaluate_split

    def spy_encode(model, text, categories, graph, batch, fanouts, rng, device):
        scored.append(batch)
        return real_encode(model, text, categories, graph, batch, fanouts, rng, device)

    def spy_evaluate(model, tensors, graph, triples, pools, known, config, rng, device, limit=None):
        validated.append((graph, triples, pools))
        return real_evaluate(model, tensors, graph, triples, pools, known, config, rng, device, limit=limit)

    monkeypatch.setattr(train_module, "encode_batch", spy_encode)
    monkeypatch.setattr(train_module, "evaluate_split", spy_evaluate)
    config = _config(inputs_dir, tmp_path / "run", epochs=1, eval_every=1, eval_triples=10_000, eval_exclude_nodes=tmp_path / "excluded.npy")
    train(config)
    assert any(np.isin(batch.src, excluded).any() for batch in scored)
    (graph, triples, pools), = validated
    inputs = load_inputs(inputs_dir)
    valid = inputs.triples["valid"]
    untouched = ~(np.isin(valid.src, excluded) | np.isin(valid.dst, excluded))
    assert np.array_equal(triples.src, valid.src[untouched]) and np.array_equal(triples.dst, valid.dst[untouched])
    assert not np.isin(pools.heads, excluded).any() and not np.isin(pools.tails, excluded).any()
    # the model still hears from the nodes validation leaves out
    assert np.isin(graph.src, excluded).any()
    saved = torch.load(tmp_path / "run" / "checkpoint_epoch_0001.pt", weights_only=False)
    assert saved["train_config"]["eval_exclude_nodes"] == str(tmp_path / "excluded.npy")
    del saved["train_config"]["eval_exclude_nodes"]  # a checkpoint written before the option existed
    with pytest.raises(ValueError, match="eval_exclude_nodes"):
        train_module.check_resumable(saved, config)
    train_module.check_resumable(saved, _config(inputs_dir, tmp_path / "run", epochs=1, eval_every=1, eval_triples=10_000))


def test_the_distmult_scorer_trains_validates_resumes_and_is_evaluated(inputs_dir, tmp_path, capsys):
    from cleangat.evaluate import evaluate_checkpoint

    output = tmp_path / "run"
    train(_config(inputs_dir, output, scorer="distmult", epochs=8, eval_every=8, eval_triples=20, eval_candidates=10))
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["loss"] < rows[0]["loss"] and 0 < rows[-1]["valid"]["mrr"] <= 1
    saved = torch.load(output / "checkpoint_epoch_0008.pt", weights_only=False)
    assert saved["model_config"]["scorer"] == "distmult" and not any(name.startswith("scorer") for name in saved["model_state"])
    result = evaluate_checkpoint(inputs_dir, output / "checkpoint_epoch_0008.pt", "test", torch.device("cpu"), num_candidates=10, seed=0, limit=None)
    assert 0 < result["mrr"] <= 1
    train(_config(inputs_dir, output, scorer="distmult", epochs=9, eval_every=0))
    assert "Resuming from checkpoint_epoch_0008.pt" in capsys.readouterr().out
    with pytest.raises(ValueError, match="scorer"):
        train(_config(inputs_dir, output, epochs=10))


def test_a_checkpoint_from_before_the_scorer_option_resumes_with_the_mlp_scorer(inputs_dir, tmp_path):
    config = _config(inputs_dir, tmp_path / "run", epochs=1)
    train(config)
    saved = torch.load(tmp_path / "run" / "checkpoint_epoch_0001.pt", weights_only=False)
    del saved["train_config"]["scorer"]
    train_module.check_resumable(saved, config)
    with pytest.raises(ValueError, match="scorer"):
        train_module.check_resumable(saved, _config(inputs_dir, tmp_path / "run", scorer="distmult"))


def test_free_vectors_with_no_layers_under_the_distmult_scorer_are_distmult(inputs_dir, tmp_path):
    """No features, no layers, DistMult's score: the only weights are a vector per node and one per relation."""
    output = tmp_path / "run"
    train(_config(inputs_dir, output, scorer="distmult", node_vectors=True, features=False, layers=0, fanouts=[], epochs=2, eval_every=2, eval_triples=20, eval_candidates=10))
    saved = torch.load(output / "checkpoint_epoch_0002.pt", weights_only=False)
    assert sorted(saved["model_state"]) == ["node_emb.weight", "rel_emb.weight"]


def test_the_start_of_the_node_vectors_is_a_recorded_setting_that_old_checkpoints_lack(inputs_dir, tmp_path):
    config = _config(inputs_dir, tmp_path / "run", node_vectors=True, node_vector_init="xavier", epochs=1)
    train(config)
    saved = torch.load(tmp_path / "run" / "checkpoint_epoch_0001.pt", weights_only=False)
    assert saved["model_config"]["node_vector_init"] == "xavier"
    with pytest.raises(ValueError, match="node_vector_init"):
        train_module.check_resumable(saved, _config(inputs_dir, tmp_path / "run", node_vectors=True))
    del saved["train_config"]["node_vector_init"]
    train_module.check_resumable(saved, _config(inputs_dir, tmp_path / "run", node_vectors=True))
