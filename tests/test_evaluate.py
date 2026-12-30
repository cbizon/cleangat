import json

import numpy as np
import pytest
import torch

from cleangat.evaluate import RankingMetrics, _ranks_from_scores, embedding_scorer, evaluate_checkpoint, main, ranking_metrics
from cleangat.graph_data import KnownTriples, RelationPools, Triples, build_message_graph, load_inputs
from cleangat.model import GATLinkPredictor, ModelConfig
from cleangat.train import TrainConfig, train


def test_ranks_count_only_better_candidates():
    scores = torch.tensor([[5.0, 1.0, 2.0], [1.0, 7.0, 9.0]])
    assert _ranks_from_scores(scores, np.random.default_rng(0)).tolist() == [1, 3]


def test_ties_are_broken_at_random_not_optimistically():
    """3,968 nodes share a text embedding, so exact ties are real and must not all rank first."""
    scores = torch.tensor([[1.0, 1.0, 1.0]] * 400)
    ranks = _ranks_from_scores(scores, np.random.default_rng(0))
    assert set(ranks.tolist()) == {1, 2, 3}
    assert 1.8 < ranks.mean() < 2.2


def _setup(inputs_dir, hidden=8):
    inputs = load_inputs(inputs_dir)
    graph = build_message_graph(inputs.triples["train"], inputs.num_nodes, inputs.num_relations)
    model = GATLinkPredictor(ModelConfig(in_dim=inputs.feature_dim, num_relations=inputs.num_relations, hidden=hidden, heads=2, layers=2))
    pools = RelationPools.from_train(inputs.triples["train"], inputs.num_relations)
    known = KnownTriples.from_triples(list(inputs.triples.values()), inputs.num_nodes, inputs.num_relations)
    return inputs, graph, model, pools, known


def test_metrics_are_in_range_and_consistent(inputs_dir):
    inputs, _, model, pools, known = _setup(inputs_dir)
    embeddings = torch.randn(inputs.num_nodes, 8)
    metrics = ranking_metrics(embedding_scorer(model, embeddings), inputs.triples["test"], pools, known, np.random.default_rng(0), num_candidates=20)
    assert 0 < metrics.mrr <= 1 and 0 <= metrics.hits_at_1 <= metrics.hits_at_10 <= 1
    assert 0 <= metrics.auroc <= 1
    assert metrics.num_triples == len(inputs.triples["test"]) and metrics.num_candidates == 20
    assert set(metrics.per_relation_mrr) <= set(range(inputs.num_relations))


def test_an_untrained_model_scores_near_chance(inputs_dir):
    inputs, _, model, pools, known = _setup(inputs_dir)
    metrics = ranking_metrics(embedding_scorer(model, torch.randn(inputs.num_nodes, 8)), inputs.triples["test"], pools, known, np.random.default_rng(0), num_candidates=50
    )
    assert 0.3 < metrics.auroc < 0.7


def test_an_oracle_scorer_ranks_the_true_node_first(inputs_dir):
    """Checks the ranking plumbing: a scorer that knows the held-out triples gets MRR 1."""
    inputs, _, model, pools, known = _setup(inputs_dir)
    test = inputs.triples["test"]
    embeddings = torch.arange(inputs.num_nodes, dtype=torch.float32)[:, None].repeat(1, 8)
    answers = set(zip(test.src.tolist(), test.rel.tolist(), test.dst.tolist()))

    class Oracle(GATLinkPredictor):
        def score(self, h_src, h_dst, rel):
            triples = zip(h_src[:, 0].tolist(), rel.tolist(), h_dst[:, 0].tolist())
            return torch.tensor([float((int(s), int(r), int(d)) in answers) for s, r, d in triples])

    metrics = ranking_metrics(embedding_scorer(Oracle(model.config), embeddings), test, pools, known, np.random.default_rng(0), num_candidates=20)
    assert metrics.mrr == 1.0 and metrics.hits_at_1 == 1.0


def test_known_true_candidates_are_filtered_out(inputs_dir):
    """A candidate that is a true edge elsewhere must not push the target down the ranking."""
    inputs, _, model, pools, known = _setup(inputs_dir)
    train = inputs.triples["train"]
    chosen = train.take(np.arange(min(32, len(train))))
    embeddings = torch.zeros(inputs.num_nodes, 8)
    metrics = ranking_metrics(embedding_scorer(model, embeddings), chosen, pools, known, np.random.default_rng(0), num_candidates=30)
    # Every score is identical, so without filtering the expected rank would be mid-pack;
    # filtering removes the training edges that share a subject, lifting MRR above that.
    assert metrics.mrr > 1 / 30


def test_metrics_to_dict_is_json_serializable():
    metrics = RankingMetrics(0.5, 0.4, 0.6, 0.9, 10, 100, 80.0, 3, {0: 0.5}, {0: 80.0})
    restored = json.loads(json.dumps(metrics.to_dict()))
    assert restored["per_relation_mrr"] == {"0": 0.5}
    assert restored["per_relation_effective_candidates"] == {"0": 80.0}


def test_evaluate_checkpoint_and_cli(inputs_dir, tmp_path, capsys):
    output = tmp_path / "run"
    config = TrainConfig(
        inputs_dir=inputs_dir, output_dir=output, epochs=1, batch_size=64, hidden=8, heads=2, layers=2,
        fanouts=[3, 2], eval_every=0, eval_triples=20, eval_candidates=10, max_block_edges=50, device="cpu",
    )
    train(config)
    checkpoint = output / "checkpoint_epoch_0001.pt"
    result = evaluate_checkpoint(inputs_dir, checkpoint, "test", torch.device("cpu"), num_candidates=10, seed=0, limit=None)
    assert result["epoch"] == 1 and result["split"] == "test" and 0 < result["mrr"] <= 1

    report = tmp_path / "test_metrics.json"
    main([
        "--inputs-dir", str(inputs_dir), "--checkpoint", str(checkpoint), "--split", "valid",
        "--num-candidates", "10", "--limit", "5", "--output", str(report), "--device", "cpu",
    ])
    saved = json.loads(report.read_text())
    assert saved["split"] == "valid" and saved["num_triples"] == 5
    assert "mrr" in capsys.readouterr().out


def test_effective_candidates_count_the_rivals_that_survive_the_filter(inputs_dir):
    """A near-complete relation keeps few rivals, so its MRR is not comparable with others'."""
    inputs, _, model, pools, known = _setup(inputs_dir)
    metrics = ranking_metrics(embedding_scorer(model, torch.randn(inputs.num_nodes, 8)), inputs.triples["test"], pools, known,
        np.random.default_rng(0), num_candidates=20,
    )
    assert 0 < metrics.effective_candidates <= 19
    assert set(metrics.per_relation_effective_candidates) == set(metrics.per_relation_mrr)
    assert all(0 <= v <= 19 for v in metrics.per_relation_effective_candidates.values())


def test_a_complete_relation_leaves_no_rivals(inputs_dir):
    """Every candidate is a true edge, so the filter removes all of them."""
    inputs, _, model, pools, known = _setup(inputs_dir)
    train_triples = inputs.triples["train"]
    complete = KnownTriples.from_triples(
        [Triples(np.repeat(np.unique(train_triples.src), 1), np.zeros(len(np.unique(train_triples.src)), dtype=np.int64),
                 np.repeat(np.unique(train_triples.src), 1))], inputs.num_nodes, inputs.num_relations)
    everything = KnownTriples(
        np.unique(np.concatenate([complete.keys, _all_keys(inputs)])), inputs.num_nodes, inputs.num_relations
    )
    metrics = ranking_metrics(embedding_scorer(model, torch.randn(inputs.num_nodes, 8)), train_triples.take(np.arange(16)), pools, everything,
        np.random.default_rng(0), num_candidates=10,
    )
    assert metrics.effective_candidates < 9


def _all_keys(inputs):
    from cleangat.graph_data import triple_keys

    pools_src = np.unique(inputs.triples["train"].src)
    pools_dst = np.unique(inputs.triples["train"].dst)
    src = np.repeat(pools_src, len(pools_dst))
    dst = np.tile(pools_dst, len(pools_src))
    return triple_keys(src, np.zeros(len(src), dtype=np.int64), dst, inputs.num_nodes, inputs.num_relations)


def test_triples_with_no_rivals_are_counted(inputs_dir):
    """Every candidate filtered out means rank 1 by default, so the count has to be visible."""
    inputs, _, model, pools, known = _setup(inputs_dir)
    everything = KnownTriples(
        np.unique(np.concatenate([_all_keys(inputs)])), inputs.num_nodes, inputs.num_relations
    )
    chosen = inputs.triples["train"].take(np.arange(16))
    metrics = ranking_metrics(embedding_scorer(model, torch.randn(inputs.num_nodes, 8)), chosen, pools, everything, np.random.default_rng(0), num_candidates=10
    )
    assert metrics.triples_without_rivals > 0
    assert metrics.triples_without_rivals <= 2 * len(chosen)


def test_relation_mean_mrr_counts_each_relation_once(inputs_dir):
    """The edge average follows the big relations; the relation average must not."""
    inputs, _, model, pools, known = _setup(inputs_dir)
    test = inputs.triples["test"]
    metrics = ranking_metrics(embedding_scorer(model, torch.randn(inputs.num_nodes, 8)), test, pools, known, np.random.default_rng(0), num_candidates=20)
    assert metrics.per_relation_triples == {int(r): int(n) for r, n in zip(*np.unique(test.rel, return_counts=True))}
    assert metrics.relations_averaged == len(metrics.per_relation_mrr)
    assert metrics.relation_mean_mrr == np.mean(list(metrics.per_relation_mrr.values()))
    one = ranking_metrics(embedding_scorer(model, torch.randn(inputs.num_nodes, 8)), test, pools, known, np.random.default_rng(0), num_candidates=20,
                          relations=np.array([int(test.rel[0])]))
    assert one.relations_averaged == 1 and one.relation_mean_mrr == one.per_relation_mrr[int(test.rel[0])]
    assert {"relation_mean_mrr", "relations_averaged", "per_relation_triples"} <= set(one.to_dict())


def test_ranks_come_back_in_triple_order(inputs_dir):
    inputs, _, model, pools, known = _setup(inputs_dir)
    test = inputs.triples["test"]
    metrics = ranking_metrics(embedding_scorer(model, torch.randn(inputs.num_nodes, 8)), test, pools, known, np.random.default_rng(0), num_candidates=20, batch_size=7)
    assert metrics.ranks.shape == (len(test), 2) and metrics.rivals.shape == (len(test), 2)
    assert metrics.mrr == pytest.approx((1 / metrics.ranks).mean())
    for relation, value in metrics.per_relation_mrr.items():
        assert value == pytest.approx((1 / metrics.ranks[test.rel == relation]).mean())
    assert "ranks" not in metrics.to_dict()


def test_a_checkpoint_is_ranked_on_its_own_graph_and_on_shared_candidates(inputs_dir, tmp_path):
    """Two models, one trained without some nodes, have to be rankable on the same edges against the same candidates."""
    excluded = np.arange(0, 15)
    np.save(tmp_path / "excluded.npy", excluded)
    common = dict(inputs_dir=inputs_dir, epochs=1, batch_size=64, hidden=8, heads=2, layers=2, fanouts=[3, 2], eval_every=0,
                  eval_triples=20, eval_candidates=10, max_block_edges=50, device="cpu")
    train(TrainConfig(output_dir=tmp_path / "full", **common))
    train(TrainConfig(output_dir=tmp_path / "thinned", exclude_nodes=tmp_path / "excluded.npy", **common))
    saved = {}
    for run, extra in (("full", ["--candidates-exclude-nodes", str(tmp_path / "excluded.npy")]), ("thinned", [])):
        ranks = tmp_path / f"{run}.npz"
        main(["--inputs-dir", str(inputs_dir), "--checkpoint", str(tmp_path / run / "checkpoint_epoch_0001.pt"), "--split", "valid",
              "--num-candidates", "10", "--device", "cpu", "--ranks-output", str(ranks), *extra])
        saved[run] = np.load(ranks)
    for key in ("src", "rel", "dst"):
        assert (saved["full"][key] == saved["thinned"][key]).all()
    assert not np.isin(saved["full"]["src"], excluded).any() and not np.isin(saved["full"]["dst"], excluded).any()
    assert (saved["full"]["rivals"] == saved["thinned"]["rivals"]).all()  # the same candidates, so the same survive the filter
    assert saved["full"]["ranks"].shape == (len(saved["full"]["src"]), 2)


def test_best_of_ranks_the_epoch_the_validation_log_puts_first(inputs_dir, tmp_path, capsys):
    from cleangat.evaluate import best_checkpoint

    output = tmp_path / "run"
    train(TrainConfig(inputs_dir=inputs_dir, output_dir=output, epochs=3, batch_size=64, hidden=8, heads=2, layers=1, fanouts=[3],
                      eval_triples=20, eval_candidates=10, max_block_edges=50, device="cpu"))
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    for row, mrr in zip(rows, (0.2, 0.9, 0.9)):
        row["valid"]["mrr"] = mrr
    (output / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert best_checkpoint(output).name == "checkpoint_epoch_0002.pt", "the earliest of equal epochs"
    main(["--inputs-dir", str(inputs_dir), "--best-of", str(output), "--num-candidates", "10", "--device", "cpu"])
    assert '"epoch": 2' in capsys.readouterr().out

    (output / "checkpoint_epoch_0002.pt").unlink()
    with pytest.raises(FileNotFoundError, match="no checkpoint"):
        best_checkpoint(output)
    (output / "metrics.jsonl").write_text(json.dumps({"epoch": 1, "loss": 0.5}) + "\n")
    with pytest.raises(ValueError, match="no validation"):
        best_checkpoint(output)


def test_the_cli_wants_a_checkpoint_or_a_run_and_not_both(inputs_dir, tmp_path):
    for arguments in ([], ["--checkpoint", "a.pt", "--best-of", str(tmp_path)]):
        with pytest.raises(SystemExit):
            main(["--inputs-dir", str(inputs_dir), *arguments])


def test_the_cli_ranks_a_sample_of_training_edges(inputs_dir, tmp_path):
    """How well a model ranks the edges it was fitted to, beside how well it ranks held-out ones."""
    output = tmp_path / "run"
    train(TrainConfig(inputs_dir=inputs_dir, output_dir=output, epochs=1, batch_size=64, hidden=8, heads=2, layers=2, fanouts=[3, 2], eval_every=0, device="cpu"))
    report, ranks = tmp_path / "train_metrics.json", tmp_path / "train_ranks.npz"
    main(["--inputs-dir", str(inputs_dir), "--checkpoint", str(output / "checkpoint_epoch_0001.pt"), "--split", "train", "--num-candidates", "10",
          "--limit", "30", "--output", str(report), "--ranks-output", str(ranks), "--device", "cpu"])
    assert json.loads(report.read_text())["split"] == "train"
    saved, train_edges = np.load(ranks), load_inputs(inputs_dir).triples["train"]
    known = KnownTriples.from_triples([train_edges], load_inputs(inputs_dir).num_nodes, load_inputs(inputs_dir).num_relations)
    assert len(saved["src"]) == 30 and known.contains(saved["src"], saved["rel"], saved["dst"]).all()
