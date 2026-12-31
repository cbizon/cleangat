"""What sets of nodes does a unit pick out? Any unit, any model, no labels.

A **concept** is a set of nodes that can be named from the graph:
  - every node of one primary type;
  - every node at one end of one relation in training ("subject of treats");
  - every node joined to one particular node by one relation ("expressed_in
    liver"): the finest thing a link predictor could want a unit for;
  - the lipid block's parts (``cleangat.lipids``): each pathway series, and the lipid chemicals;
  - every near-duplicate family (``cleangat.twins``) that is large enough.

A **unit** is a column of numbers over nodes. At each end of it, take its n
strongest nodes for several n, and compare that set with each concept by
Cohen's kappa: how far the two sets agree beyond what two unrelated sets of
their sizes would, 0 at chance and 1 when they are the same set. (Plain F1 will
not do: a concept holding half the nodes overlaps any large set, and untrained
vectors then score 0.24.) The unit's match is the best kappa over ends, n and
concepts. The best of thousands of concepts is above 0 by luck, so a match
means something only beside the same number for controls. The lipid
families are both concepts and nearly a sixth of the nodes, so every match
is also computed over one node per near-duplicate family.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from cleangat.features import NodeTable
from cleangat.graph_data import Triples

TOPS = (50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000)
MIN_CONCEPT = 100
KINDS = ("type", "relation end", "neighbour", "lipid", "family")


@dataclass(frozen=True)
class Concepts:
    member: sparse.csr_matrix  # float32 (nodes, concepts)
    names: list[str]
    kind: np.ndarray  # object (concepts,), one of KINDS
    lipid_share: np.ndarray  # (concepts,): share of the members that are in the lipid block

    @property
    def size(self) -> np.ndarray:
        return np.asarray(self.member.sum(axis=0)).ravel()


def build_concepts(nodes: NodeTable, train: Triples, relation_names: list[str], lipid_sets, families: np.ndarray, minimum: int = MIN_CONCEPT) -> Concepts:
    """Every concept with at least ``minimum`` nodes. ``families`` is a family id per node."""
    from cleangat.lipids import SERIES, neighbourhood_matrix

    n = nodes.num_nodes
    parts, names, kinds = [], [], []

    def add(owner: np.ndarray, column: np.ndarray, labels: list[str], kind: str) -> None:
        matrix = sparse.csr_matrix((np.ones(len(owner), dtype=np.float32), (owner, column)), shape=(n, len(labels)))
        matrix.data[:] = 1.0  # a node on many edges of a relation belongs to its end once
        kept = np.flatnonzero(np.asarray(matrix.sum(axis=0)).ravel() >= minimum)
        parts.append(matrix[:, kept])
        names.extend(labels[k] for k in kept)
        kinds.extend([kind] * len(kept))

    every = np.arange(n)
    add(every, nodes.primary_type.astype(np.int64), [f"type {t}" for t in nodes.type_names], "type")
    add(np.concatenate([train.src, train.dst]), np.concatenate([2 * train.rel, 2 * train.rel + 1]),
        [f"{end} of {r}" for r in relation_names for end in ("subject", "object")], "relation end")
    matrix, codes = neighbourhood_matrix(train, n, len(relation_names))
    kept = np.flatnonzero(np.bincount(matrix.indices, minlength=matrix.shape[1]) >= minimum)
    role, neighbour = np.divmod(codes[kept], n)
    parts.append(matrix[:, kept])
    names.extend(f"{relation_names[r // 2]} {'to' if r % 2 == 0 else 'from'} {nodes.names[v]}" for r, v in zip(role, neighbour))
    kinds.extend(["neighbour"] * len(kept))
    series = np.flatnonzero(lipid_sets.series >= 0)
    chemicals = np.flatnonzero(lipid_sets.chemicals)
    add(np.concatenate([series, chemicals]), np.concatenate([lipid_sets.series[series].astype(np.int64), np.full(len(chemicals), len(SERIES))]),
        [f"pathway series {s}" for s in SERIES] + ["lipid chemicals"], "lipid")
    ids, compact, sizes = np.unique(families, return_inverse=True, return_counts=True)
    large = np.flatnonzero(sizes >= minimum)
    number = np.full(len(ids), -1)
    number[large] = np.arange(len(large))
    inside = np.flatnonzero(number[compact] >= 0)
    if len(large):
        first = [nodes.names[np.flatnonzero(compact == f)[0]] for f in large]
        add(inside, number[compact[inside]], [f"near-duplicates of {name}" for name in first], "family")
    member = sparse.hstack(parts, format="csr", dtype=np.float32)
    block = lipid_sets.block.astype(np.float32)
    return Concepts(member=member, names=names, kind=np.array(kinds, dtype=object), lipid_share=(member.T @ block) / np.asarray(member.sum(axis=0)).ravel())


def strongest(values: np.ndarray, count: int, sign: int) -> np.ndarray:
    """(units, count) node rows of each unit's strongest nodes towards one end, strongest first. ``values`` is (nodes, units)."""
    out = np.empty((values.shape[1], count), dtype=np.int64)
    for unit in range(values.shape[1]):
        column = -sign * values[:, unit]
        top = np.argpartition(column, count - 1)[:count]
        out[unit] = top[np.argsort(column[top], kind="stable")]
    return out


def best_matches(values: np.ndarray | sparse.csc_matrix, concepts: Concepts, rows: np.ndarray | None = None, tops: tuple[int, ...] = TOPS) -> dict:
    """Each unit's best concept. ``values`` is (nodes, units): dense, both ends are tried; sparse (an SAE's activations), only the active nodes.

    ``rows`` restricts nodes and concepts to some nodes, such as one per
    near-duplicate family. Returns per unit the best kappa, precision, recall,
    concept index, n and end, and the best kappa within each kind of concept.
    """
    member = concepts.member if rows is None else concepts.member[rows]
    if rows is not None:
        values = values[rows]
    size = np.asarray(member.sum(axis=0)).ravel()
    usable = size > 0
    n_nodes, units = values.shape
    tops = [n for n in tops if n <= n_nodes]
    ends = {1: ranked_active(values, max(tops))} if sparse.issparse(values) else {sign: strongest(values, max(tops), sign) for sign in (1, -1)}
    best = {name: np.zeros(units) for name in ("kappa", "precision", "recall")} | {name: np.full(units, -1) for name in ("concept", "top", "end")}
    by_kind = {kind: np.zeros(units) for kind in KINDS}
    columns = {kind: np.flatnonzero((concepts.kind == kind) & usable) for kind in KINDS}
    for sign, ranked in ends.items():
        for n in tops:
            taken = ranked[:, :n]
            real = taken >= 0
            count = real.sum(axis=1)
            chosen = sparse.csr_matrix((np.ones(int(real.sum()), dtype=np.float32), taken[real], np.r_[0, np.cumsum(count)]), shape=(units, n_nodes))
            hits = np.asarray((chosen @ member).todense())
            both = 2.0 * count[:, None] * size[None, :]
            kappa = (2.0 * hits * n_nodes - both) / np.maximum(n_nodes * (count[:, None] + size[None, :]) - both, 1)
            kappa[:, ~usable] = 0.0
            for kind, chosen_columns in columns.items():
                if len(chosen_columns):
                    by_kind[kind] = np.maximum(by_kind[kind], kappa[:, chosen_columns].max(axis=1))
            at = kappa.argmax(axis=1)
            value = kappa[np.arange(units), at]
            better = value > best["kappa"]
            best["kappa"][better], best["concept"][better], best["top"][better], best["end"][better] = value[better], at[better], count[better], sign
            hit = hits[np.arange(units), at]
            best["precision"][better] = hit[better] / count[better]
            best["recall"][better] = hit[better] / size[at[better]]
    return best | {"by_kind": by_kind}


def ranked_active(values: sparse.csc_matrix, count: int) -> np.ndarray:
    """(units, count) the nodes on which each sparse unit is active, strongest first, padded with -1."""
    values = values.tocsc()
    out = np.full((values.shape[1], count), -1, dtype=np.int64)
    for unit in range(values.shape[1]):
        start, stop = values.indptr[unit], values.indptr[unit + 1]
        order = np.argsort(-values.data[start:stop], kind="stable")[:count]
        out[unit, :len(order)] = values.indices[start:stop][order]
    return out


def end_makeup(ranked: np.ndarray, block: np.ndarray, families: np.ndarray, types: np.ndarray) -> dict:
    """What each row of nodes (one end of one unit, -1 for padding) is made of.

    ``lipid``: share in the lipid block. ``one_family``: share in the row's
    largest near-duplicate family. ``one_type``: share of its commonest type.
    ``families``: how many equal families the row is worth.
    """
    out = {name: np.zeros(len(ranked)) for name in ("lipid", "one_family", "one_type", "families", "count")}
    for i, row in enumerate(ranked):
        row = row[row >= 0]
        if not len(row):
            continue
        sizes = np.unique(families[row], return_counts=True)[1]
        out["lipid"][i] = block[row].mean()
        out["one_family"][i] = sizes.max() / len(row)
        out["one_type"][i] = np.bincount(types[row]).max() / len(row)
        out["families"][i] = len(row) ** 2 / float((sizes.astype(np.float64) ** 2).sum())
        out["count"][i] = len(row)
    return out


def shuffled_within(types: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A permutation of the nodes that keeps every node's type: row i takes the values of another node of i's type."""
    order = np.arange(len(types))
    for t in np.unique(types):
        members = np.flatnonzero(types == t)
        order[members] = rng.permutation(members)
    return order


def load_concepts(inputs_dir: Path, families: np.ndarray, minimum: int = MIN_CONCEPT) -> tuple[Concepts, NodeTable, np.ndarray]:
    """The concepts of a graph, its node table, and which nodes are in the lipid block."""
    from cleangat.features import load_node_table, load_relation_names
    from cleangat.graph_data import load_inputs
    from cleangat.lipids import all_triples, lipid_sets

    inputs, nodes, relation_names = load_inputs(inputs_dir), load_node_table(inputs_dir), load_relation_names(inputs_dir)
    sets = lipid_sets(nodes, all_triples(inputs.triples), relation_names)
    return build_concepts(nodes, inputs.triples["train"], relation_names, sets, families, minimum), nodes, sets.block
