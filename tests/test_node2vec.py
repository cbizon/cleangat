import json

import numpy as np
import pytest
import torch

from cleangat.graph_data import Triples, build_message_graph, load_inputs
from cleangat.node2vec import context_windows, main, random_walks, skipgram_loss, train_node2vec


def _two_cliques(size=6):
    """Two complete groups of ``size`` nodes joined by nothing, and one node on its own at the end."""
    pairs = [(a + offset, b + offset) for offset in (0, size) for a in range(size) for b in range(a + 1, size)]
    src, dst = np.array(pairs).T
    return build_message_graph(Triples(src, np.zeros(len(src), dtype=np.int64), dst), num_nodes=2 * size + 1, num_relations=1)


def test_every_step_of_a_walk_follows_an_edge():
    graph = _two_cliques()
    walks = random_walks(graph, np.arange(12), 8, np.random.default_rng(0))
    assert walks.shape == (12, 9) and (walks[:, 0] == np.arange(12)).all()
    assert ((walks < 6) == (walks[:, :1] < 6)).all(), "a walk left its clique"
    assert (walks[:, 1:] != walks[:, :-1]).all(), "a walk stood still though the node has neighbours"


def test_a_walk_goes_both_ways_along_an_edge():
    graph = build_message_graph(Triples(np.array([0]), np.array([0]), np.array([1])), num_nodes=2, num_relations=1)
    assert random_walks(graph, np.array([0, 1]), 3, np.random.default_rng(0)).tolist() == [[0, 1, 0, 1], [1, 0, 1, 0]]


def test_a_node_without_neighbours_stays_where_it_is():
    walks = random_walks(_two_cliques(), np.array([12]), 5, np.random.default_rng(0))
    assert (walks == 12).all()


def test_walks_visit_neighbours_uniformly():
    graph = _two_cliques()
    first_steps = random_walks(graph, np.zeros(5000, dtype=np.int64), 1, np.random.default_rng(0))[:, 1]
    assert set(first_steps.tolist()) == {1, 2, 3, 4, 5}
    assert np.bincount(first_steps)[1:].min() > 900


def test_context_windows_slide_along_each_walk():
    walks = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    assert context_windows(walks, 3).tolist() == [[0, 1, 2], [4, 5, 6], [1, 2, 3], [5, 6, 7]]
    with pytest.raises(ValueError, match="context_size"):
        context_windows(walks, 5)


def test_the_loss_is_low_when_window_nodes_agree_and_random_nodes_do_not():
    embedding = torch.nn.Embedding(1000, 4)
    with torch.no_grad():
        embedding.weight.zero_()
        embedding.weight[:3] = torch.tensor([10.0, 0, 0, 0])
    windows = torch.tensor([[0, 1, 2]] * 8)
    torch.manual_seed(0)
    aligned = skipgram_loss(embedding, windows)  # random nodes are almost all zero vectors: log 2 for them, nothing for the window
    assert aligned.item() == pytest.approx(np.log(2), abs=0.05)
    assert skipgram_loss(embedding, torch.tensor([[0, 5, 6]] * 8)).item() > 2 * np.log(2) - 0.05


def test_training_puts_a_clique_closer_together_than_two_cliques():
    log = []
    vectors = train_node2vec(_two_cliques(), dim=8, walk_length=6, context_size=3, walks_per_node=4, epochs=40, batch_size=4, learning_rate=0.05, log=log)
    assert vectors.shape == (13, 8) and len(log) == 40 and log[-1]["loss"] < log[0]["loss"]
    similarity = vectors[:12] @ vectors[:12].T
    same = np.kron(np.eye(2), np.ones((6, 6))).astype(bool) & ~np.eye(12, dtype=bool)
    assert similarity[same].mean() > similarity[~same & ~np.eye(12, dtype=bool)].mean() + 0.5


def test_the_cli_writes_an_inputs_directory_the_trainer_and_the_evaluation_read(inputs_dir, tmp_path):
    from cleangat.evaluate import evaluate_checkpoint
    from cleangat.train import main as train_main

    output = tmp_path / "node2vec_inputs"
    arguments = ["--inputs-dir", str(inputs_dir), "--output-dir", str(output), "--dim", "6", "--walk-length", "5", "--context-size", "3",
                 "--walks-per-node", "2", "--epochs", "1", "--batch-size", "16"]
    main(arguments)
    original, written = load_inputs(inputs_dir), load_inputs(output)
    assert written.text.shape == (original.num_nodes, 6) and written.feature_dim == 6
    for split in ("train", "valid", "test"):
        assert np.array_equal(written.triples[split].src, original.triples[split].src)
    assert json.loads((output / "node2vec.json").read_text())["walk_length"] == 5
    with pytest.raises(FileExistsError):
        main(arguments)

    # no layers: the scorer over the frozen vectors
    run = tmp_path / "run"
    train_main(["--inputs-dir", str(output), "--output-dir", str(run), "--layers", "0", "--fanouts", "--hidden", "8", "--heads", "2", "--epochs", "1",
                "--batch-size", "64", "--eval-triples", "20", "--eval-candidates", "10", "--device", "cpu"])
    result = evaluate_checkpoint(output, run / "checkpoint_epoch_0001.pt", "test", torch.device("cpu"), num_candidates=10, seed=0, limit=None)
    assert 0 < result["mrr"] <= 1
