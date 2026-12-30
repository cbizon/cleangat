import numpy as np
import pytest

from cleangat.features import build_graph_facts, build_hierarchy, load_node_table
from cleangat.graph_data import Triples, load_inputs
from tests.conftest import RELATION_NAMES, TYPES


def test_node_table_reads_names_types_and_categories(inputs_dir):
    nodes = load_node_table(inputs_dir)
    assert nodes.num_nodes == 60 and nodes.names[3] == "node 3"
    assert nodes.type_names == sorted(TYPES)
    assert nodes.type_names[nodes.primary_type[1]] == TYPES[1]
    assert nodes.category_names[0] == "Cat0" and nodes.categories.shape == (60, 5)
    with pytest.raises(KeyError, match="Unknown primary type"):
        nodes.type_id("Planet")


def test_node_table_rejects_a_bad_header_and_misnumbered_rows(inputs_dir):
    path = inputs_dir / "nodes.tsv"
    text = path.read_text()
    path.write_text(text.replace("primary_type", "kind"))
    with pytest.raises(ValueError, match="header"):
        load_node_table(inputs_dir)
    path.write_text(text.replace("\n5\tN:5", "\n7\tN:5"))
    with pytest.raises(ValueError, match="index"):
        load_node_table(inputs_dir)


def test_neighbour_counts_match_a_direct_count(inputs_dir):
    facts = build_graph_facts(inputs_dir)
    train = load_inputs(inputs_dir).triples["train"]
    types = facts.nodes.primary_type
    for node in range(0, 60, 7):
        for relation in range(4):
            for t in range(len(TYPES)):
                as_object = ((train.dst == node) & (train.rel == relation) & (types[train.src] == t)).sum()
                as_subject = ((train.src == node) & (train.rel == relation) & (types[train.dst] == t)).sum()
                name = RELATION_NAMES[relation]
                assert facts.neighbour_counts[node, facts.column(facts.message_type(name, "in"), t)] == as_object
                assert facts.neighbour_counts[node, facts.column(facts.message_type(name, "out"), t)] == as_subject
    assert (facts.degree == 2 * np.bincount(np.concatenate([train.src, train.dst]), minlength=60) // 2).all()


def test_describe_column_inverts_column(inputs_dir):
    facts = build_graph_facts(inputs_dir)
    column = facts.column(facts.message_type("treats", "out"), facts.nodes.type_id("Disease"))
    assert facts.describe_column(column) == {"dir": "out", "edge": "treats", "neighbour": "Disease"}
    with pytest.raises(ValueError, match="direction"):
        facts.message_type("treats", "sideways")
    with pytest.raises(KeyError, match="Unknown relation"):
        facts.message_type("dances_with", "in")


def test_relation_names_must_match_the_edges(inputs_dir):
    (inputs_dir / "edge_types.json").write_text('[{"name": "only_one"}]')
    with pytest.raises(ValueError, match="relations"):
        build_graph_facts(inputs_dir)


def _hierarchy():
    #   0         5 (outside)
    #  / \
    # 1   2
    # |  /
    # 3 -
    # |
    # 4
    child = np.array([1, 2, 3, 3, 4])
    parent = np.array([0, 0, 1, 2, 3])
    return build_hierarchy(Triples(child, np.zeros(5, dtype=np.int64), parent), 6, subclass_rel=0)


def test_depth_is_the_shortest_distance_below_a_root():
    assert _hierarchy().depth.tolist() == [0, 1, 1, 2, 3, -1]


def test_descendants():
    h = _hierarchy()
    assert np.flatnonzero(h.descendants(np.array([1]))).tolist() == [1, 3, 4]
    assert np.flatnonzero(h.descendants(np.array([0]), include_self=False)).tolist() == [1, 2, 3, 4]
    assert not h.descendants(np.array([5]), include_self=False).any()
