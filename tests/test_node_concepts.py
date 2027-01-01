import numpy as np
import pytest
from scipy import sparse

from cleangat import node_concepts as nc
from cleangat.features import NodeTable
from cleangat.graph_data import Triples
from cleangat.lipids import LipidSets


def table(n=40):
    return NodeTable(ids=np.array([f"X:{i}" for i in range(n)], dtype=object), names=np.array([f"node {i}" for i in range(n)], dtype=object),
                     primary_type=np.repeat([0, 1], [10, n - 10]).astype(np.int16), type_names=["Gene", "Disease"], categories=np.zeros((n, 1), dtype=np.uint8), category_names=["c"],
                     prefixes=np.array(["X"] * n, dtype=object))


@pytest.fixture
def concepts():
    n = 40
    series = np.full(n, -1, dtype=np.int8)
    series[30:36] = 0
    empty = np.zeros(n, dtype=bool)
    chemicals = empty.copy()
    chemicals[36:] = True
    # nodes 10 to 19 all have relation 0 to node 0, twice for node 10 through node 1
    train = Triples(np.r_[np.arange(10, 20), 10], np.zeros(11, dtype=np.int64), np.r_[np.zeros(10, dtype=np.int64), 1])
    families = np.arange(n)
    families[30:36] = 30
    return nc.build_concepts(table(), train, ["treats"], LipidSets(series, empty, empty, chemicals, np.zeros(n, dtype=np.int64)), families, minimum=4)


def test_concepts_are_the_named_node_sets(concepts):
    members = {name: np.flatnonzero(concepts.member[:, i].toarray().ravel()).tolist() for i, name in enumerate(concepts.names)}
    assert members["type Gene"] == list(range(10)) and members["subject of treats"] == list(range(10, 20)) == members["treats to node 0"]
    assert members["pathway series Cardiolipin Biosynthesis CL"] == list(range(30, 36)) == members["near-duplicates of node 30"] and members["lipid chemicals"] == list(range(36, 40))
    assert "object of treats" not in members and "treats to node 1" not in members  # too few nodes
    assert concepts.member.max() == 1 and dict(zip(concepts.names, concepts.lipid_share))["lipid chemicals"] == 1
    assert set(concepts.kind) == set(nc.KINDS)


def test_a_unit_that_is_a_concept_matches_it_at_either_end(concepts):
    rng = np.random.default_rng(0)
    values = rng.normal(0, 0.1, (40, 3))
    values[10:20, 0] += 5
    values[:10, 1] -= 5
    found = nc.best_matches(values, concepts, tops=(5, 10, 20))
    names = [concepts.names[c] for c in found["concept"]]
    assert found["kappa"][:2].tolist() == [1, 1] and names[0] in ("subject of treats", "treats to node 0") and names[1] == "type Gene"
    assert found["end"][:2].tolist() == [1, -1] and found["top"][:2].tolist() == [10, 10] and found["precision"][0] == found["recall"][0] == 1
    assert found["kappa"][2] < 0.8 and found["by_kind"]["type"][1] == 1


def test_sparse_units_match_on_their_active_nodes_only(concepts):
    values = np.zeros((40, 2), dtype=np.float32)
    values[30:36, 0] = np.arange(1, 7)
    found = nc.best_matches(sparse.csc_matrix(values), concepts, tops=(5, 20))
    assert found["kappa"].tolist() == [1, 0] and found["top"][0] == 6 and found["concept"][1] == -1
    assert nc.ranked_active(sparse.csc_matrix(values), 8).tolist() == [[35, 34, 33, 32, 31, 30, -1, -1], [-1] * 8]


def test_restricting_the_rows_shrinks_the_concepts_too(concepts):
    values = np.zeros((40, 1))
    values[30:36, 0] = 1
    rows = np.r_[np.arange(31), np.arange(36, 40)]  # one node of the family left
    found = nc.best_matches(values, concepts, rows, tops=(1, 10))
    assert found["kappa"][0] == 1 and found["top"][0] == 1


def test_a_large_concept_is_no_match_for_an_unrelated_set():
    n = 20_000
    member = sparse.csr_matrix((np.arange(n) % 2 == 0).astype(np.float32)[:, None])
    half = nc.Concepts(member, ["half"], np.array(["type"], dtype=object), np.zeros(1))
    values = np.random.default_rng(0).standard_normal((n, 2))
    assert np.abs(nc.best_matches(values, half, tops=(1000, 10_000))["kappa"]).max() < 0.03


def test_makeup_of_an_end():
    block, families, types = np.arange(10) < 4, np.array([0, 0, 0, 0, 1, 2, 3, 4, 5, 6]), np.zeros(10, dtype=np.int64)
    found = nc.end_makeup(np.array([[0, 1, 2, 5], [5, 6, -1, -1], [-1, -1, -1, -1]]), block, families, types)
    assert found["lipid"].tolist() == [0.75, 0, 0] and found["one_family"].tolist() == [0.75, 0.5, 0] and found["count"].tolist() == [4, 2, 0]
    assert found["families"].tolist() == [1.6, 2, 0]


def test_shuffling_keeps_types():
    types = np.array([0, 1, 0, 1, 1, 0])
    order = nc.shuffled_within(types, np.random.default_rng(0))
    assert sorted(order) == list(range(6)) and (types[order] == types).all()
