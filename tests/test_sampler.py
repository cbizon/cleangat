import numpy as np
import pytest

from cleangat.graph_data import Triples, build_message_graph, load_inputs, pair_keys
from cleangat.sampler import sample_offsets, sample_subgraph


@pytest.mark.parametrize("degrees", [[0, 1, 3, 4, 5, 9, 40, 400], [4] * 6, [100]])
def test_sample_offsets_are_distinct_and_in_range(degrees):
    degrees = np.array(degrees)
    fanout = 4
    rows, offsets = sample_offsets(degrees, fanout, np.random.default_rng(0))
    for node, degree in enumerate(degrees):
        picked = offsets[rows == node]
        assert len(picked) == min(degree, fanout)
        assert len(set(picked.tolist())) == len(picked)
        assert ((picked >= 0) & (picked < degree)).all()


def test_sample_offsets_with_no_nodes():
    rows, offsets = sample_offsets(np.zeros(0, dtype=np.int64), 3, np.random.default_rng(0))
    assert len(rows) == 0 and len(offsets) == 0


def test_sample_offsets_cover_every_offset_eventually():
    """Sampling is uniform, so each of a node's edges turns up over many draws."""
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(60):
        _, offsets = sample_offsets(np.array([10]), 3, rng)
        seen.update(offsets.tolist())
    assert seen == set(range(10))


def _graph(num_nodes=40, num_relations=3, num_edges=200, seed=0):
    rng = np.random.default_rng(seed)
    src, dst = rng.integers(0, num_nodes, num_edges), rng.integers(0, num_nodes, num_edges)
    rel = rng.integers(0, num_relations, num_edges)
    keep = src != dst
    train = Triples(src[keep].astype(np.int64), rel[keep].astype(np.int64), dst[keep].astype(np.int64))
    return build_message_graph(train, num_nodes, num_relations), train


def test_subgraph_puts_seeds_first_and_keeps_nodes_unique():
    graph, _ = _graph()
    seeds = np.array([3, 7, 11])
    subgraph = sample_subgraph(graph, seeds, [4, 3], np.random.default_rng(0))
    assert subgraph.nodes[: len(seeds)].tolist() == seeds.tolist()
    assert len(set(subgraph.nodes.tolist())) == len(subgraph.nodes)


def test_subgraph_rejects_repeated_seeds():
    graph, _ = _graph()
    with pytest.raises(ValueError, match="unique"):
        sample_subgraph(graph, np.array([1, 1]), [2], np.random.default_rng(0))


def test_subgraph_adds_exactly_one_self_loop_per_node():
    graph, _ = _graph()
    subgraph = sample_subgraph(graph, np.array([0, 1]), [3, 2], np.random.default_rng(0))
    loops = subgraph.edge_type == graph.self_loop_type
    assert loops.sum() == len(subgraph.nodes)
    assert sorted(subgraph.src[loops].tolist()) == list(range(len(subgraph.nodes)))
    assert (subgraph.src[loops] == subgraph.dst[loops]).all()


def test_subgraph_edges_are_real_edges_of_the_message_graph():
    graph, _ = _graph()
    subgraph = sample_subgraph(graph, np.array([2, 5]), [5, 4], np.random.default_rng(1))
    real = {
        (int(graph.src[i]), v, int(graph.edge_type[i]))
        for v in range(graph.num_nodes)
        for i in range(graph.indptr[v], graph.indptr[v + 1])
    }
    for s, d, t in zip(subgraph.src, subgraph.dst, subgraph.edge_type):
        if t == graph.self_loop_type:
            continue
        assert (int(subgraph.nodes[s]), int(subgraph.nodes[d]), int(t)) in real


def test_subgraph_respects_the_fanout_per_hop():
    graph, _ = _graph(num_edges=2000)
    fanouts = [3, 2]
    subgraph = sample_subgraph(graph, np.array([0, 1, 2]), fanouts, np.random.default_rng(0))
    real = subgraph.edge_type != graph.self_loop_type
    counts = np.bincount(subgraph.dst[real], minlength=len(subgraph.nodes))
    assert counts[:3].max() <= fanouts[0]  # seeds are hop 1 destinations


def test_excluded_pairs_lose_every_edge_in_both_directions():
    graph, train = _graph(num_edges=3000)
    connected = [(int(s), int(d)) for s, d in zip(train.src, train.dst)][:4]
    exclude = np.array(connected).T
    subgraph = sample_subgraph(graph, np.array([0, 1, 2]), [20, 20], np.random.default_rng(0), exclude_pairs=exclude)
    real = subgraph.edge_type != graph.self_loop_type
    got = pair_keys(subgraph.nodes[subgraph.src[real]], subgraph.nodes[subgraph.dst[real]], graph.num_nodes)
    assert not np.isin(got, pair_keys(exclude[0], exclude[1], graph.num_nodes)).any()


def test_excluding_a_pair_removes_its_other_relations_too():
    """Splits are by pair, so hiding one edge must hide every edge between those nodes."""
    train = Triples(np.array([0, 0, 1]), np.array([0, 1, 0]), np.array([1, 1, 2]))
    graph = build_message_graph(train, num_nodes=3, num_relations=2)
    subgraph = sample_subgraph(graph, np.array([0, 1]), [10], np.random.default_rng(0), exclude_pairs=np.array([[0], [1]]))
    real = subgraph.edge_type != graph.self_loop_type
    endpoints = {tuple(sorted((int(subgraph.nodes[s]), int(subgraph.nodes[d])))) for s, d in zip(subgraph.src[real], subgraph.dst[real])}
    assert (0, 1) not in endpoints


def test_subgraph_of_an_isolated_seed_is_just_its_self_loop():
    """76 nodes of the real graph have no training edge; they must still embed."""
    graph = build_message_graph(Triples(np.array([0]), np.array([0]), np.array([1])), num_nodes=3, num_relations=1)
    subgraph = sample_subgraph(graph, np.array([2]), [3, 3], np.random.default_rng(0))
    assert subgraph.nodes.tolist() == [2]
    assert subgraph.edge_type.tolist() == [graph.self_loop_type]


def test_zero_hop_sampling_returns_only_seeds():
    graph, _ = _graph()
    subgraph = sample_subgraph(graph, np.array([1, 2]), [], np.random.default_rng(0))
    assert subgraph.nodes.tolist() == [1, 2]
    assert (subgraph.edge_type == graph.self_loop_type).all()


def test_sampling_reaches_two_hops_on_real_shaped_inputs(inputs_dir):
    inputs = load_inputs(inputs_dir)
    graph = build_message_graph(inputs.triples["train"], inputs.num_nodes, inputs.num_relations)
    subgraph = sample_subgraph(graph, np.array([0, 1, 2]), [5, 5, 5], np.random.default_rng(0))
    assert len(subgraph.nodes) > 3
