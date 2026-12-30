"""What an explanation may talk about: per-node facts computed from the graph.

Explanations are written in terms of these, and only these:
  - a node's **primary type** and its Biolink **category set**;
  - **neighbour counts**: how many training-graph neighbours a node has
    through a given edge type, in a given direction, of a given primary type;
  - **degree** in the message graph;
  - **position in the subclass hierarchy**: depth below a root, and whether
    a node descends from a given term;
  - its **name**, by pattern, and its identifier prefix (source vocabulary).

Neighbour counts can also be restricted to neighbours satisfying any rule
predicate (``rules.evaluate`` uses ``graph`` and ``message_dst`` for that).

All graph facts come from the training edges only, the same graph the model
passes messages over, so an explanation can only refer to what the model
could see. Direction is from the node's point of view: ``out`` means the node
is the subject (``node -treats-> Disease``), ``in`` that it is the object.

The SapBERT text embedding is deliberately absent. Allowing directions in it
would let an "explanation" be a linear probe, and every unit would pass.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from cleangat.graph_data import MessageGraph, Triples

SUBCLASS_OF = "subclass_of"


@dataclass(frozen=True)
class NodeTable:
    ids: np.ndarray  # object (N,)
    names: np.ndarray  # object (N,)
    primary_type: np.ndarray  # int16 (N,) index into type_names
    type_names: list[str]
    categories: np.ndarray  # uint8 (N, C)
    category_names: list[str]
    prefixes: np.ndarray  # object (N,): identifier prefix, the node's source vocabulary (SMPDB, GO, ...)

    @property
    def num_nodes(self) -> int:
        return len(self.ids)

    def type_id(self, name: str) -> int:
        if name not in self.type_names:
            raise KeyError(f"Unknown primary type {name!r}; known: {self.type_names}")
        return self.type_names.index(name)


def load_node_table(inputs_dir: Path) -> NodeTable:
    ids, names, types = [], [], []
    with open(inputs_dir / "nodes.tsv") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        if header != ["index", "id", "primary_type", "name"]:
            raise ValueError(f"Unexpected nodes.tsv header {header}")
        for expected, line in enumerate(handle):
            index, node_id, primary, name = line.rstrip("\n").split("\t", 3)
            if int(index) != expected:
                raise ValueError(f"nodes.tsv row {expected} has index {index}")
            ids.append(node_id)
            names.append(name)
            types.append(primary.removeprefix("biolink:"))
    type_names = sorted(set(types))
    lookup = {t: i for i, t in enumerate(type_names)}
    categories = np.load(inputs_dir / "node_categories.npy")
    if len(categories) != len(ids):
        raise ValueError(f"node_categories has {len(categories)} rows, nodes.tsv {len(ids)}")
    return NodeTable(
        ids=np.array(ids, dtype=object),
        names=np.array(names, dtype=object),
        primary_type=np.array([lookup[t] for t in types], dtype=np.int16),
        type_names=type_names,
        categories=categories,
        category_names=[c.removeprefix("biolink:") for c in json.loads((inputs_dir / "categories.json").read_text())],
        prefixes=np.array([i.split(":", 1)[0] for i in ids], dtype=object),
    )


def load_relation_names(inputs_dir: Path) -> list[str]:
    return [entry["name"] for entry in json.loads((inputs_dir / "edge_types.json").read_text())]


@dataclass(frozen=True)
class Hierarchy:
    """The training graph's subclass_of edges, as parent and child CSRs."""

    parent_ptr: np.ndarray
    parents: np.ndarray
    child_ptr: np.ndarray
    children: np.ndarray
    depth: np.ndarray  # int32 (N,): steps below the nearest root; -1 if not in the hierarchy

    def descendants(self, roots: np.ndarray, include_self: bool = True) -> np.ndarray:
        """Boolean mask of every node below any of ``roots``."""
        mask = np.zeros(len(self.depth), dtype=bool)
        frontier = np.unique(np.asarray(roots, dtype=np.int64))
        if include_self:
            mask[frontier] = True
        while len(frontier):
            starts, stops = self.child_ptr[frontier], self.child_ptr[frontier + 1]
            reached = np.concatenate([self.children[a:b] for a, b in zip(starts, stops)])
            reached = np.unique(reached)
            reached = reached[~mask[reached]]
            mask[reached] = True
            frontier = reached
        return mask


def build_hierarchy(train: Triples, num_nodes: int, subclass_rel: int) -> Hierarchy:
    is_sub = train.rel == subclass_rel
    child, parent = train.src[is_sub].astype(np.int64), train.dst[is_sub].astype(np.int64)

    def csr(keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        order = np.argsort(keys, kind="stable")
        ptr = np.zeros(num_nodes + 1, dtype=np.int64)
        np.cumsum(np.bincount(keys, minlength=num_nodes), out=ptr[1:])
        return ptr, values[order]

    parent_ptr, parents = csr(child, parent)
    child_ptr, children = csr(parent, child)
    in_hierarchy = np.zeros(num_nodes, dtype=bool)
    in_hierarchy[child] = in_hierarchy[parent] = True
    depth = np.full(num_nodes, -1, dtype=np.int32)
    frontier = np.flatnonzero(in_hierarchy & (np.diff(parent_ptr) == 0))  # roots
    level = 0
    while len(frontier):
        depth[frontier] = level
        reached = np.unique(np.concatenate([children[child_ptr[v] : child_ptr[v + 1]] for v in frontier]))
        frontier = reached[depth[reached] == -1]
        level += 1
    return Hierarchy(parent_ptr, parents, child_ptr, children, depth)


@dataclass(frozen=True)
class GraphFacts:
    """Everything rules are evaluated against."""

    nodes: NodeTable
    relation_names: list[str]
    neighbour_counts: sparse.csr_matrix  # (N, 2R * T): column = direction_type * T + neighbour type
    degree: np.ndarray  # int64 (N,)
    hierarchy: Hierarchy
    graph: MessageGraph  # for counting neighbours that satisfy an arbitrary predicate
    message_dst: np.ndarray  # int32 (E,): destination of each message edge, aligned with graph.src

    @property
    def num_relations(self) -> int:
        return len(self.relation_names)

    def message_type(self, relation: str, direction: str) -> int:
        """Message type id for ``relation`` seen from a node in ``direction`` (out: node is the subject)."""
        if relation not in self.relation_names:
            raise KeyError(f"Unknown relation {relation!r}")
        r = self.relation_names.index(relation)
        if direction == "in":
            return r
        if direction == "out":
            return r + self.num_relations
        raise ValueError(f"direction must be 'in' or 'out', got {direction!r}")

    def column(self, message_type: int, neighbour_type: int) -> int:
        return message_type * len(self.nodes.type_names) + neighbour_type

    def describe_column(self, column: int) -> dict:
        """The rule atom a neighbour-count column stands for."""
        num_types = len(self.nodes.type_names)
        message_type, neighbour = divmod(column, num_types)
        direction = "in" if message_type < self.num_relations else "out"
        return {
            "dir": direction,
            "edge": self.relation_names[message_type % self.num_relations],
            "neighbour": self.nodes.type_names[neighbour],
        }


def neighbour_count_matrix(graph: MessageGraph, primary_type: np.ndarray, num_types: int) -> sparse.csr_matrix:
    """(N, (2R) * T) counts of each node's message edges by (message type, source's primary type).

    A message edge ``j -> i`` of type ``t`` in the destination-keyed CSR is,
    from i's side: type t < R means i is the object of relation t (``in``);
    t >= R means i is the subject of relation t - R (``out``).
    """
    destination = np.repeat(np.arange(graph.num_nodes), np.diff(graph.indptr))
    columns = graph.edge_type.astype(np.int64) * num_types + primary_type[graph.src].astype(np.int64)
    shape = (graph.num_nodes, 2 * graph.num_relations * num_types)
    counts = sparse.csr_matrix((np.ones(len(columns), dtype=np.float32), (destination, columns)), shape=shape)
    counts.sum_duplicates()
    return counts


def build_graph_facts(inputs_dir: Path) -> GraphFacts:
    from cleangat.graph_data import build_message_graph, load_inputs

    inputs = load_inputs(inputs_dir)
    nodes = load_node_table(inputs_dir)
    relation_names = load_relation_names(inputs_dir)
    if len(relation_names) != inputs.num_relations:
        raise ValueError(f"edge_types.json names {len(relation_names)} relations, edges use {inputs.num_relations}")
    graph = build_message_graph(inputs.triples["train"], inputs.num_nodes, inputs.num_relations)
    return GraphFacts(
        nodes=nodes,
        relation_names=relation_names,
        neighbour_counts=neighbour_count_matrix(graph, nodes.primary_type, len(nodes.type_names)),
        degree=np.diff(graph.indptr),
        hierarchy=build_hierarchy(inputs.triples["train"], inputs.num_nodes, relation_names.index(SUBCLASS_OF)),
        graph=graph,
        message_dst=np.repeat(np.arange(graph.num_nodes, dtype=np.int32), np.diff(graph.indptr)),
    )
