import numpy as np
import pytest

from cleangat.graph_data import (
    KnownTriples,
    RelationPools,
    Triples,
    build_message_graph,
    load_inputs,
    pair_keys,
    triple_keys,
)
from tests.conftest import NUM_CATEGORIES, NUM_NODES, NUM_RELATIONS, TEXT_DIM, write_inputs


def test_load_inputs_shapes_and_splits(inputs_dir):
    inputs = load_inputs(inputs_dir)
    assert inputs.num_nodes == NUM_NODES
    assert inputs.feature_dim == TEXT_DIM + NUM_CATEGORIES
    assert inputs.num_relations == NUM_RELATIONS
    assert set(inputs.triples) == {"train", "valid", "test"}
    assert sum(len(t) for t in inputs.triples.values()) > 0


def test_splits_do_not_share_node_pairs(inputs_dir):
    """A pair's edges all land in one split, so a held-out edge has no train edge beside it."""
    inputs = load_inputs(inputs_dir)
    seen = {}
    for name, triples in inputs.triples.items():
        for key in pair_keys(triples.src, triples.dst, inputs.num_nodes):
            assert seen.setdefault(key, name) == name


def test_load_inputs_rejects_row_mismatch(tmp_path):
    directory = write_inputs(tmp_path / "bad")
    np.save(directory / "node_categories.npy", np.zeros((NUM_NODES + 1, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="node_categories"):
        load_inputs(directory)


def test_load_inputs_rejects_wrong_dtypes(tmp_path):
    directory = write_inputs(tmp_path / "bad")
    np.save(directory / "text_embeddings.npy", np.zeros((NUM_NODES, TEXT_DIM), dtype=np.float32))
    with pytest.raises(ValueError, match="float16"):
        load_inputs(directory)


def test_load_inputs_rejects_out_of_range_endpoints(tmp_path):
    directory = write_inputs(tmp_path / "bad")
    with np.load(directory / "edges.npz") as edges:
        arrays = dict(edges)
    arrays["dst"] = arrays["dst"].copy()
    arrays["dst"][0] = NUM_NODES
    np.savez(directory / "edges.npz", **arrays)
    with pytest.raises(ValueError, match="outside"):
        load_inputs(directory)


def test_load_inputs_rejects_unknown_split(tmp_path):
    directory = write_inputs(tmp_path / "bad")
    with np.load(directory / "edges.npz") as edges:
        arrays = dict(edges)
    arrays["split"] = arrays["split"].copy()
    arrays["split"][0] = 7
    np.savez(directory / "edges.npz", **arrays)
    with pytest.raises(ValueError, match="Unknown split"):
        load_inputs(directory)


def test_load_inputs_rejects_non_contiguous_edge_types(tmp_path):
    directory = write_inputs(tmp_path / "bad")
    with np.load(directory / "edges.npz") as edges:
        arrays = dict(edges)
    arrays["edge_type"] = np.where(arrays["edge_type"] == 1, 0, arrays["edge_type"])
    np.savez(directory / "edges.npz", **arrays)
    with pytest.raises(ValueError, match="contiguous"):
        load_inputs(directory)


def test_triples_take_and_len():
    triples = Triples(np.arange(5), np.arange(5) % 2, np.arange(5) + 10)
    picked = triples.take(np.array([0, 3]))
    assert len(triples) == 5 and len(picked) == 2
    assert picked.src.tolist() == [0, 3] and picked.dst.tolist() == [10, 13]


def test_message_graph_has_both_directions_and_no_self_loops():
    train = Triples(np.array([0, 1]), np.array([0, 1]), np.array([1, 2]))
    graph = build_message_graph(train, num_nodes=3, num_relations=2)
    assert graph.num_message_types == 5 and graph.self_loop_type == 4
    incoming = {v: sorted(zip(graph.src[graph.indptr[v] : graph.indptr[v + 1]], graph.edge_type[graph.indptr[v] : graph.indptr[v + 1]])) for v in range(3)}
    assert incoming[0] == [(1, 2)]  # reverse of 0 -0-> 1
    assert incoming[1] == [(0, 0), (2, 3)]
    assert incoming[2] == [(1, 1)]
    assert len(graph.src) == 2 * len(train)


def test_message_graph_matches_brute_force(inputs_dir):
    inputs = load_inputs(inputs_dir)
    train = inputs.triples["train"]
    graph = build_message_graph(train, inputs.num_nodes, inputs.num_relations)
    for node in range(0, inputs.num_nodes, 7):
        got = sorted(zip(graph.src[graph.indptr[node] : graph.indptr[node + 1]].tolist(), graph.edge_type[graph.indptr[node] : graph.indptr[node + 1]].tolist()))
        want = sorted(
            [(int(s), int(r)) for s, r, d in zip(train.src, train.rel, train.dst) if d == node]
            + [(int(d), int(r) + inputs.num_relations) for s, r, d in zip(train.src, train.rel, train.dst) if s == node]
        )
        assert got == want


def test_pair_keys_ignore_direction():
    assert pair_keys(np.array([1]), np.array([5]), 10) == pair_keys(np.array([5]), np.array([1]), 10)
    assert pair_keys(np.array([1]), np.array([5]), 10) != pair_keys(np.array([1]), np.array([6]), 10)


def test_triple_keys_distinguish_relation_and_direction():
    args = dict(num_nodes=10, num_relations=3)
    base = triple_keys(np.array([1]), np.array([2]), np.array([5]), **args)
    assert base != triple_keys(np.array([1]), np.array([0]), np.array([5]), **args)
    assert base != triple_keys(np.array([5]), np.array([2]), np.array([1]), **args)


def test_known_triples_membership():
    known = KnownTriples.from_triples([Triples(np.array([1, 2]), np.array([0, 1]), np.array([3, 4]))], num_nodes=10, num_relations=2)
    got = known.contains(np.array([1, 2, 1, 9]), np.array([0, 1, 1, 0]), np.array([3, 4, 3, 9]))
    assert got.tolist() == [True, True, False, False]


def test_known_triples_handles_query_past_the_end():
    """A query above every stored key must not match the last one."""
    known = KnownTriples.from_triples([Triples(np.array([0]), np.array([0]), np.array([1]))], num_nodes=10, num_relations=2)
    assert known.contains(np.array([9]), np.array([1]), np.array([9])).tolist() == [False]


def test_relation_pools_draw_from_the_right_role():
    train = Triples(np.array([0, 1, 2]), np.array([0, 0, 1]), np.array([10, 11, 12]))
    pools = RelationPools.from_train(train, num_relations=2)
    rng = np.random.default_rng(0)
    heads = pools.draw(np.zeros(50, dtype=np.int64), np.zeros(50, dtype=np.int64), rng)
    tails = pools.draw(np.zeros(50, dtype=np.int64), np.ones(50, dtype=np.int64), rng)
    assert set(heads.tolist()) <= {0, 1} and set(tails.tolist()) <= {10, 11}
    assert set(pools.draw(np.ones(20, dtype=np.int64), np.ones(20, dtype=np.int64), rng).tolist()) == {12}


def test_relation_pools_draw_in_proportion_to_frequency():
    """A node that is the object of a relation twice as often is drawn twice as often."""
    train = Triples(np.zeros(300, dtype=np.int64), np.zeros(300, dtype=np.int64), np.array([10] * 200 + [11] * 100))
    pools = RelationPools.from_train(train, num_relations=1)
    drawn = pools.draw(np.zeros(6000, dtype=np.int64), np.ones(6000, dtype=np.int64), np.random.default_rng(0))
    share = (drawn == 10).mean()
    assert 0.6 < share < 0.74


def test_relation_pools_reject_a_relation_with_no_training_edges():
    pools = RelationPools.from_train(Triples(np.array([0]), np.array([0]), np.array([1])), num_relations=2)
    with pytest.raises(ValueError, match="no training edges"):
        pools.draw(np.array([1]), np.array([0]), np.random.default_rng(0))


def test_without_nodes_drops_their_edges_from_every_split(inputs_dir, tmp_path):
    from cleangat.graph_data import without_nodes

    inputs = load_inputs(inputs_dir)
    assert without_nodes(inputs, None) is inputs
    nodes = np.array([0, 3, 7])
    np.save(tmp_path / "out.npy", nodes)
    kept = without_nodes(inputs, tmp_path / "out.npy")
    assert kept.num_nodes == inputs.num_nodes and kept.text is inputs.text
    for name, triples in inputs.triples.items():
        touched = np.isin(triples.src, nodes) | np.isin(triples.dst, nodes)
        assert touched.any() or name != "train"
        assert len(kept.triples[name]) == int((~touched).sum())
        assert not (np.isin(kept.triples[name].src, nodes) | np.isin(kept.triples[name].dst, nodes)).any()


def test_without_nodes_refuses_indices_outside_the_graph(inputs_dir, tmp_path):
    from cleangat.graph_data import without_nodes

    np.save(tmp_path / "bad.npy", np.array([10_000]))
    with pytest.raises(ValueError, match="node indices"):
        without_nodes(load_inputs(inputs_dir), tmp_path / "bad.npy")


def test_without_nodes_drops_held_out_edges_of_a_relation_with_no_training_edge_left(tmp_path, capsys):
    from cleangat.graph_data import GraphInputs, Triples, without_nodes

    triples = {"train": Triples(np.array([0, 2]), np.array([0, 1]), np.array([1, 3])),
               "valid": Triples(np.array([2, 4]), np.array([0, 1]), np.array([3, 5])),
               "test": Triples(np.array([4]), np.array([0]), np.array([5]))}
    inputs = GraphInputs(text=np.zeros((6, 2), np.float16), categories=np.zeros((6, 1), np.uint8), triples=triples, num_relations=2)
    np.save(tmp_path / "out.npy", np.array([0]))  # takes relation 0's only training edge with it
    kept = without_nodes(inputs, tmp_path / "out.npy")
    assert kept.triples["train"].rel.tolist() == [1] and kept.triples["valid"].rel.tolist() == [1] and len(kept.triples["test"]) == 0
    assert "relations left with no training edge" in capsys.readouterr().out
