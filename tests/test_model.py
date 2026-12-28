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


# --------------------------------------------------------------------------- the relational GCN encoder


def _rgcn(dim=4, types=3, bases=2):
    from cleangat.model import TypedRGCNConv

    torch.manual_seed(0)
    return TypedRGCNConv(dim, types, bases)


def test_rgcn_applies_each_type_its_own_mix_of_the_bases():
    conv = _rgcn()
    x = torch.randn(3, 4)
    # node 0 hears from node 1 by type 0 and from node 2 by type 1
    out = conv(x, x, torch.tensor([1, 2]), torch.tensor([0, 0]), torch.tensor([0, 1]))
    weight = torch.einsum("tb,bij->tij", conv.coefficients, conv.bases)
    assert torch.allclose(out[0], x[1] @ weight[0] + x[2] @ weight[1] + conv.bias, atol=1e-6)
    assert torch.allclose(out[1:], conv.bias.expand(2, 4)), "a node with no incoming edge gets the bias alone"


def test_rgcn_averages_within_a_type_and_sums_across_types():
    conv = _rgcn()
    x = torch.randn(5, 4)
    src, dst, edge_type = torch.tensor([1, 2, 3, 4]), torch.tensor([0, 0, 0, 0]), torch.tensor([0, 0, 0, 2])
    weight = torch.einsum("tb,bij->tij", conv.coefficients, conv.bases)
    expected = x[1:4].mean(0) @ weight[0] + x[4] @ weight[2] + conv.bias
    assert torch.allclose(conv(x, x, src, dst, edge_type)[0], expected, atol=1e-6)


def test_rgcn_gives_a_block_of_destinations_what_the_whole_graph_gives():
    """Full-graph inference hands the layer one block of destinations at a time, with local destination ids."""
    conv = _rgcn()
    x = torch.randn(6, 4)
    src, dst, edge_type = torch.tensor([0, 1, 2, 3, 4, 5, 0]), torch.tensor([2, 2, 3, 3, 3, 4, 5]), torch.tensor([0, 1, 1, 1, 2, 0, 2])
    whole = conv(x, x, src, dst, edge_type)
    in_block = (dst >= 2) & (dst < 4)
    block = conv(x, x[2:4], src[in_block], dst[in_block] - 2, edge_type[in_block], src_projected=conv.project_src(x))
    assert torch.allclose(block, whole[2:4], atol=1e-6)


def test_the_encoder_flag_changes_the_layers_and_nothing_else():
    from cleangat.model import TypedRGCNConv

    gat = GATLinkPredictor(ModelConfig(in_dim=6, num_relations=3, hidden=8, heads=2, layers=2))
    rgcn = GATLinkPredictor(ModelConfig(in_dim=6, num_relations=3, hidden=8, heads=2, layers=2, encoder="rgcn", num_bases=3))
    assert all(isinstance(conv, TypedRGCNConv) for conv in rgcn.convs) and len(rgcn.convs) == 2
    assert rgcn.convs[0].coefficients.shape == (7, 3), "one row per message type: both directions and the self-loop"
    shapes = lambda model: {name: tuple(p.shape) for name, p in model.named_parameters() if not name.startswith("convs.")}
    assert shapes(gat) == shapes(rgcn)
    x = torch.randn(5, 6)
    src, dst, edge_type = torch.tensor([0, 1, 2, 0, 1, 2, 3, 4]), torch.tensor([1, 2, 0, 0, 1, 2, 3, 4]), torch.tensor([0, 4, 2, 6, 6, 6, 6, 6])
    h = rgcn.encode(x, src, dst, edge_type)
    assert h.shape == (5, 8) and torch.isfinite(h).all()
    assert rgcn.score(h[:2], h[2:4], torch.tensor([0, 1])).shape == (2,)


def test_an_unknown_encoder_is_an_error():
    with pytest.raises(ValueError, match="Unknown encoder"):
        ModelConfig(in_dim=6, num_relations=3, encoder="sage")


def test_rgcn_needs_no_heads_to_divide_the_width():
    ModelConfig(in_dim=6, num_relations=3, hidden=10, heads=4, encoder="rgcn")
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(in_dim=6, num_relations=3, hidden=10, heads=4)


def test_a_model_with_no_layers_is_the_scorer_over_projected_inputs():
    model = GATLinkPredictor(ModelConfig(in_dim=6, num_relations=3, hidden=8, heads=2, layers=0))
    x = torch.randn(4, 6)
    loops = torch.arange(4)
    assert torch.equal(model.encode(x, loops, loops, torch.full((4,), 6)), model.input_proj(x))


def test_the_distmult_scorer_is_a_diagonal_bilinear_form_and_so_symmetric():
    model = GATLinkPredictor(_config(scorer="distmult"))
    assert model.scorer is None and model.rel_emb.weight.shape == (3, 8)
    h_s, h_o, rel = torch.randn(5, 8), torch.randn(5, 8), torch.tensor([0, 1, 2, 0, 1])
    expected = (h_s * model.rel_emb.weight[rel] * h_o).sum(-1)
    assert torch.allclose(model.score(h_s, h_o, rel), expected)
    assert torch.allclose(model.score(h_s, h_o, rel), model.score(h_o, h_s, rel))
    assert torch.allclose(model.score_projected(*model.project_for_scoring(h_s, h_o), rel), expected)
    # The MLP scorer tells the two directions apart; that is the difference being tested.
    mlp = GATLinkPredictor(_config())
    assert not torch.allclose(mlp.score(h_s, h_o, rel), mlp.score(h_o, h_s, rel))


def test_the_distmult_scorer_starts_near_zero_and_has_no_other_weights():
    model = GATLinkPredictor(_config(scorer="distmult", hidden=64, heads=4))
    logits = model.score(torch.randn(200, 64), torch.randn(200, 64), torch.zeros(200, dtype=torch.long))
    assert logits.abs().max() < 1
    assert not any(name.startswith("scorer") for name, _ in model.named_parameters())
    assert model.dtype == torch.float32


def test_an_unknown_scorer_is_an_error():
    with pytest.raises(ValueError, match="Unknown scorer"):
        _config(scorer="bilinear")


def test_learned_node_vectors_can_start_small():
    torch.manual_seed(0)
    usual = GATLinkPredictor(_config(node_vectors=2000))
    small = GATLinkPredictor(_config(node_vectors=2000, node_vector_init="xavier"))
    assert usual.node_emb.weight.std() > 0.9 and small.node_emb.weight.std() < 0.05
    with pytest.raises(ValueError, match="Unknown node_vector_init"):
        _config(node_vectors=5, node_vector_init="zeros")
