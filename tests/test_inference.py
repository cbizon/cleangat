import numpy as np
import pytest
import torch

from cleangat.graph_data import Triples, build_message_graph, load_inputs
from cleangat.inference import destination_blocks, full_forward, project_features
from cleangat.model import GATLinkPredictor, ModelConfig


def _whole_graph_edges(graph):
    """Every message edge plus one self-loop per node, as the encoder wants them."""
    src = np.concatenate([graph.src.astype(np.int64), np.arange(graph.num_nodes)])
    dst = np.concatenate([np.repeat(np.arange(graph.num_nodes), np.diff(graph.indptr)), np.arange(graph.num_nodes)])
    edge_type = np.concatenate([graph.edge_type.astype(np.int64), np.full(graph.num_nodes, graph.self_loop_type)])
    return tuple(torch.as_tensor(a) for a in (src, dst, edge_type))


def test_destination_blocks_cover_every_node_once():
    indptr = np.array([0, 2, 4, 9, 9, 15])
    blocks = list(destination_blocks(indptr, max_block_edges=5))
    assert blocks[0][0] == 0 and blocks[-1][1] == 5
    assert all(a[1] == b[0] for a, b in zip(blocks, blocks[1:]))


def test_a_node_larger_than_the_budget_still_gets_its_own_block():
    blocks = list(destination_blocks(np.array([0, 100, 101]), max_block_edges=10))
    assert blocks == [(0, 1), (1, 2)]


@pytest.mark.parametrize("layernorm,residual", [(True, True), (False, False), (True, False), (False, True)])
def test_blocked_inference_matches_the_whole_graph_encoder(layernorm, residual):
    rng = np.random.default_rng(1)
    num_nodes, num_relations = 25, 2
    src, dst = rng.integers(0, num_nodes, 120), rng.integers(0, num_nodes, 120)
    rel = rng.integers(0, num_relations, 120)
    keep = src != dst
    graph = build_message_graph(Triples(src[keep], rel[keep], dst[keep]), num_nodes, num_relations)
    config = ModelConfig(in_dim=6, num_relations=num_relations, hidden=8, heads=2, layers=3, layernorm=layernorm, residual=residual)
    model = GATLinkPredictor(config).double()
    text = torch.randn(num_nodes, 4).double()
    categories = (torch.rand(num_nodes, 2) > 0.5).double()

    recorded = []
    with torch.no_grad():
        reference = model.encode(torch.cat([text, categories], dim=-1), *_whole_graph_edges(graph), record=recorded)
    blocked = []
    got = full_forward(model, text, categories, graph, torch.device("cpu"), on_layer=lambda i, v: blocked.append(v.clone()), max_block_edges=11)

    assert torch.allclose(reference, got, atol=1e-10)
    assert len(blocked) == config.layers + 1
    for one, other in zip(recorded, blocked):
        assert torch.allclose(one, other, atol=1e-10)


def test_block_size_does_not_change_the_result():
    rng = np.random.default_rng(2)
    src, dst, rel = rng.integers(0, 20, 80), rng.integers(0, 20, 80), rng.integers(0, 2, 80)
    keep = src != dst
    graph = build_message_graph(Triples(src[keep], rel[keep], dst[keep]), 20, 2)
    model = GATLinkPredictor(ModelConfig(in_dim=5, num_relations=2, hidden=4, heads=2, layers=2)).double()
    text, categories = torch.randn(20, 3).double(), torch.ones(20, 2).double()
    one = full_forward(model, text, categories, graph, torch.device("cpu"), max_block_edges=3)
    other = full_forward(model, text, categories, graph, torch.device("cpu"), max_block_edges=10_000)
    assert torch.allclose(one, other, atol=1e-10)


def test_inference_does_not_build_a_gradient():
    graph = build_message_graph(Triples(np.array([0]), np.array([0]), np.array([1])), 3, 1)
    model = GATLinkPredictor(ModelConfig(in_dim=3, num_relations=1, hidden=4, heads=2, layers=1))
    out = full_forward(model, torch.randn(3, 2), torch.ones(3, 1), graph, torch.device("cpu"))
    assert not out.requires_grad


def test_project_features_is_chunk_size_independent(inputs_dir):
    inputs = load_inputs(inputs_dir)
    model = GATLinkPredictor(ModelConfig(in_dim=inputs.feature_dim, num_relations=inputs.num_relations, hidden=8, heads=2, layers=1))
    text, categories = torch.from_numpy(inputs.text), torch.from_numpy(inputs.categories)
    small = project_features(model, text, categories, torch.device("cpu"), block=7)
    whole = project_features(model, text, categories, torch.device("cpu"), block=10_000)
    assert torch.allclose(small, whole, atol=1e-6)


def test_every_node_gets_an_embedding_even_with_no_training_edges(inputs_dir):
    inputs = load_inputs(inputs_dir)
    graph = build_message_graph(inputs.triples["train"], inputs.num_nodes, inputs.num_relations)
    model = GATLinkPredictor(ModelConfig(in_dim=inputs.feature_dim, num_relations=inputs.num_relations, hidden=8, heads=2, layers=2))
    out = full_forward(model, torch.from_numpy(inputs.text), torch.from_numpy(inputs.categories), graph, torch.device("cpu"))
    assert out.shape == (inputs.num_nodes, 8) and torch.isfinite(out).all()
