import numpy as np
import pytest
import torch

from cleangat.graph_data import Triples, build_message_graph
from cleangat.model import GATLinkPredictor, ModelConfig, TypedGATv2Conv, node_features
from cleangat.sampler import sample_subgraph


def _config(**overrides):
    base = dict(in_dim=6, num_relations=3, hidden=8, heads=2, layers=3)
    return ModelConfig(**(base | overrides))


def _subgraph(seed=0, num_nodes=20):
    rng = np.random.default_rng(seed)
    src, dst = rng.integers(0, num_nodes, 120), rng.integers(0, num_nodes, 120)
    rel = rng.integers(0, 3, 120)
    keep = src != dst
    graph = build_message_graph(Triples(src[keep], rel[keep], dst[keep]), num_nodes, 3)
    subgraph = sample_subgraph(graph, np.arange(5), [4, 3, 2], rng)
    return subgraph, tuple(torch.as_tensor(a) for a in (subgraph.src, subgraph.dst, subgraph.edge_type))


def test_hidden_must_divide_by_heads():
    with pytest.raises(ValueError, match="divisible"):
        _config(hidden=10, heads=4)


def test_message_types_cover_both_directions_and_the_self_loop():
    config = _config(num_relations=207)
    assert config.num_message_types == 415 and config.to_dict()["num_relations"] == 207


def test_attention_weights_sum_to_one_per_destination():
    subgraph, (src, dst, edge_type) = _subgraph()
    conv = TypedGATv2Conv(dim=8, heads=2, num_edge_types=7)
    x = torch.randn(len(subgraph.nodes), 8)
    _, alpha = conv(x, x, src, dst, edge_type, return_attention=True)
    total = torch.zeros(len(subgraph.nodes), 2).index_add_(0, dst, alpha)
    assert torch.allclose(total, torch.ones_like(total), atol=1e-5)


def test_precomputed_source_projection_changes_nothing():
    subgraph, (src, dst, edge_type) = _subgraph()
    conv = TypedGATv2Conv(dim=8, heads=2, num_edge_types=7).double()
    x = torch.randn(len(subgraph.nodes), 8).double()
    assert torch.allclose(conv(x, x, src, dst, edge_type), conv(x, x, src, dst, edge_type, src_projected=conv.project_src(x)))


def test_edge_type_changes_the_output():
    """Attention and messages both read the type, so swapping it must matter."""
    conv = TypedGATv2Conv(dim=8, heads=2, num_edge_types=7)
    x = torch.randn(4, 8)
    src, dst = torch.tensor([1, 2]), torch.tensor([0, 0])
    one = conv(x, x, src, dst, torch.tensor([0, 1]))
    other = conv(x, x, src, dst, torch.tensor([3, 4]))
    assert not torch.allclose(one[0], other[0])


def test_type_embeddings_reach_the_gradient():
    subgraph, (src, dst, edge_type) = _subgraph()
    model = GATLinkPredictor(_config())
    x = torch.randn(len(subgraph.nodes), 6)
    h = model.encode(x, src, dst, edge_type)
    model.score(h[:2], h[2:4], torch.tensor([0, 1])).sum().backward()
    for layer, conv in enumerate(model.convs):
        assert conv.type_msg.weight.grad.abs().sum() > 0, f"layer {layer} message types got no gradient"
        assert conv.type_att.weight.grad.abs().sum() > 0, f"layer {layer} attention types got no gradient"


def test_encode_records_input_projection_then_one_value_per_layer():
    subgraph, (src, dst, edge_type) = _subgraph()
    model = GATLinkPredictor(_config(layers=3))
    record = []
    h = model.encode(torch.randn(len(subgraph.nodes), 6), src, dst, edge_type, record=record)
    assert len(record) == 4  # h_0 plus z for each of 3 layers
    assert all(r.shape == h.shape for r in record)


def test_residual_adds_the_activation_and_plain_replaces_it():
    z = torch.tensor([[-1.0, 2.0]])
    h = torch.tensor([[0.5, 0.5]])
    with_residual = GATLinkPredictor(_config(hidden=2, heads=1, residual=True))
    without = GATLinkPredictor(_config(hidden=2, heads=1, residual=False))
    activated = torch.nn.functional.elu(z)
    assert torch.allclose(with_residual.update(h, z), h + activated)
    assert torch.allclose(without.update(h, z), activated)


def test_elu_passes_negative_values_through():
    """The negative pole has to reach the next layer, which ReLU would remove."""
    model = GATLinkPredictor(_config(hidden=2, heads=1, residual=False))
    assert (model.update(torch.zeros(1, 2), torch.tensor([[-2.0, -0.5]])) < 0).all()


def test_layernorm_flag_controls_the_pre_activation():
    z = torch.tensor([[1.0, 3.0, 5.0, 7.0, 1.0, 3.0, 5.0, 7.0]])
    with_norm = GATLinkPredictor(_config(layernorm=True))
    without = GATLinkPredictor(_config(layernorm=False))
    assert torch.allclose(without.pre_activation(0, z), z)
    normed = with_norm.pre_activation(0, z)
    assert abs(float(normed.mean())) < 1e-5 and not torch.allclose(normed, z)


def test_the_two_variants_differ_only_in_the_flags():
    full = GATLinkPredictor(_config(residual=True, layernorm=True))
    plain = GATLinkPredictor(_config(residual=False, layernorm=False))
    assert plain.norms is None and full.norms is not None
    shared = {name for name, _ in plain.named_parameters()}
    assert shared == {name for name, _ in full.named_parameters()} - {n for n, _ in full.norms.named_parameters(prefix="norms")}


def test_scorer_is_asymmetric_and_relation_specific():
    model = GATLinkPredictor(_config())
    a, b = torch.randn(1, 8), torch.randn(1, 8)
    forward = model.score(a, b, torch.tensor([0]))
    assert not torch.allclose(forward, model.score(b, a, torch.tensor([0])))
    assert not torch.allclose(forward, model.score(a, b, torch.tensor([1])))


def test_scorer_takes_only_forward_relations():
    model = GATLinkPredictor(_config(num_relations=3))
    assert model.rel_emb.num_embeddings == 3
    with pytest.raises(IndexError):
        model.score(torch.randn(1, 8), torch.randn(1, 8), torch.tensor([3]))


def test_node_features_concatenate_text_and_categories():
    text = torch.zeros(3, 4, dtype=torch.float16)
    categories = torch.ones(3, 2, dtype=torch.uint8)
    features = node_features(text, categories, index=torch.tensor([0, 2]))
    assert features.shape == (2, 6) and features.dtype == torch.float32
    assert features[:, 4:].sum() == 4


def test_node_features_honour_the_requested_dtype():
    features = node_features(torch.zeros(1, 2, dtype=torch.float16), torch.ones(1, 1, dtype=torch.uint8), dtype=torch.float64)
    assert features.dtype == torch.float64
