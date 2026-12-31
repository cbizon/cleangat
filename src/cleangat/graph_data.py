"""Load the GAT inputs and build the structures training and inference share.

Everything here reads ``.npy``/``.npz`` only, so the ASHE job parses no JSON.

Message graph
  - Training edges only (split 0); valid and test edges never carry messages.
  - Each training edge ``s -r-> o`` gives two directed message edges:
    ``s -> o`` with type ``r`` and ``o -> s`` with type ``r + R``, where ``R``
    is the number of forward edge types. So a disease hears from the drugs
    that treat it, and direction is kept.
  - Every node also gets a self-loop of type ``2R``. Self-loops are not stored
    in the CSR; the sampler and full-graph inference add them, so they never
    use up a sampling slot.
  - The CSR is keyed by destination: ``indptr[v]:indptr[v+1]`` are the edges
    whose messages ``v`` aggregates, with their sources in ``src`` and types
    in ``edge_type``.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

TRAIN, VALID, TEST = 0, 1, 2
SPLIT_IDS = {"train": TRAIN, "valid": VALID, "test": TEST}


@dataclass(frozen=True)
class Triples:
    """Directed typed edges as parallel int64 arrays."""

    src: np.ndarray
    rel: np.ndarray
    dst: np.ndarray

    def __len__(self) -> int:
        return len(self.src)

    def take(self, index: np.ndarray) -> "Triples":
        return Triples(self.src[index], self.rel[index], self.dst[index])


@dataclass(frozen=True)
class MessageGraph:
    """Destination-keyed CSR of message edges (no self-loops)."""

    indptr: np.ndarray  # int64, (N + 1,)
    src: np.ndarray  # int32, (E,)
    edge_type: np.ndarray  # int32, (E,)
    num_nodes: int
    num_relations: int  # forward types R; message types are 2R + 1

    @property
    def self_loop_type(self) -> int:
        return 2 * self.num_relations

    @property
    def num_message_types(self) -> int:
        return 2 * self.num_relations + 1


@dataclass(frozen=True)
class GraphInputs:
    text: np.ndarray  # float16, (N, 768)
    categories: np.ndarray  # uint8, (N, C)
    triples: dict[str, Triples]  # by split name
    num_relations: int

    @property
    def num_nodes(self) -> int:
        return self.text.shape[0]

    @property
    def feature_dim(self) -> int:
        return self.text.shape[1] + self.categories.shape[1]


def load_inputs(inputs_dir: Path) -> GraphInputs:
    """Load the arrays written by build-gat-inputs and embed-node-text."""
    text = np.load(inputs_dir / "text_embeddings.npy")
    categories = np.load(inputs_dir / "node_categories.npy")
    if text.shape[0] != categories.shape[0]:
        raise ValueError(f"text_embeddings has {text.shape[0]} rows but node_categories has {categories.shape[0]}")
    if text.dtype != np.float16 or categories.dtype != np.uint8:
        raise ValueError(f"Expected float16 text and uint8 categories, got {text.dtype} and {categories.dtype}")
    with np.load(inputs_dir / "edges.npz") as edges:
        src, dst = edges["src"].astype(np.int64), edges["dst"].astype(np.int64)
        rel, split = edges["edge_type"].astype(np.int64), edges["split"]
    n = text.shape[0]
    if len(src) and (min(src.min(), dst.min()) < 0 or max(src.max(), dst.max()) >= n):
        raise ValueError(f"Edge endpoints fall outside 0..{n - 1}")
    unknown = set(np.unique(split).tolist()) - set(SPLIT_IDS.values())
    if unknown:
        raise ValueError(f"Unknown split ids {sorted(unknown)}")
    num_relations = int(rel.max()) + 1
    if len(np.unique(rel)) != num_relations:
        raise ValueError("Edge type ids are not contiguous from 0")
    triples = {name: Triples(src[split == i], rel[split == i], dst[split == i]) for name, i in SPLIT_IDS.items()}
    return GraphInputs(text=text, categories=categories, triples=triples, num_relations=num_relations)


def load_triple_file(path: Path, num_nodes: int, num_relations: int) -> Triples:
    """Edges saved as parallel ``src``, ``rel`` and ``dst`` arrays (.npz)."""
    with np.load(path) as saved:
        triples = Triples(*(saved[name].astype(np.int64) for name in ("src", "rel", "dst")))
    if len(triples) and (min(triples.src.min(), triples.dst.min(), triples.rel.min()) < 0 or max(triples.src.max(), triples.dst.max()) >= num_nodes
                         or triples.rel.max() >= num_relations):
        raise ValueError(f"{path} holds edges outside {num_nodes} nodes and {num_relations} relations")
    return triples


def load_excluded(excluded: Path, num_nodes: int) -> np.ndarray:
    """The node indices listed in an ``--exclude-nodes`` file."""
    nodes = np.load(excluded)
    if nodes.ndim != 1 or not np.issubdtype(nodes.dtype, np.integer) or (len(nodes) and (nodes.min() < 0 or nodes.max() >= num_nodes)):
        raise ValueError(f"{excluded} must hold a 1-D array of node indices below {num_nodes}")
    return nodes


def triples_without_nodes(triples: dict[str, Triples], nodes: np.ndarray, num_nodes: int, num_relations: int) -> dict[str, Triples]:
    """Every split with the edges that touch one of ``nodes`` left out, in the order they had.

    Held-out edges of a relation that is left with no training edge go too:
    such a relation has nothing to draw negatives or candidates from, so it
    cannot be scored.
    """
    out = np.zeros(num_nodes, dtype=bool)
    out[nodes] = True
    kept = {name: t.take(np.flatnonzero(~(out[t.src] | out[t.dst]))) for name, t in triples.items()}
    trained = np.bincount(kept["train"].rel, minlength=num_relations) > 0
    for name in kept:
        if not trained[kept[name].rel].all():
            print(f"{name}: dropping {int((~trained[kept[name].rel]).sum())} edges of relations left with no training edge", flush=True)
            kept[name] = kept[name].take(np.flatnonzero(trained[kept[name].rel]))
    return kept


def without_nodes(inputs: GraphInputs, excluded: Path | None) -> GraphInputs:
    """``inputs`` with every edge that touches a node listed in the ``excluded`` file left out, in every split.

    The nodes keep their rows, so indices and features are unchanged; they
    are simply connected to nothing and never scored. With no file the inputs
    come back as they are.
    """
    if excluded is None:
        return inputs
    kept = triples_without_nodes(inputs.triples, load_excluded(excluded, inputs.num_nodes), inputs.num_nodes, inputs.num_relations)
    return GraphInputs(text=inputs.text, categories=inputs.categories, triples=kept, num_relations=inputs.num_relations)


def build_message_graph(train: Triples, num_nodes: int, num_relations: int) -> MessageGraph:
    """Both directions of every training edge, sorted by destination."""
    msg_src = np.concatenate([train.src, train.dst])
    msg_dst = np.concatenate([train.dst, train.src])
    msg_type = np.concatenate([train.rel, train.rel + num_relations])
    order = np.argsort(msg_dst, kind="stable")
    indptr = np.zeros(num_nodes + 1, dtype=np.int64)
    np.cumsum(np.bincount(msg_dst, minlength=num_nodes), out=indptr[1:])
    return MessageGraph(
        indptr=indptr,
        src=msg_src[order].astype(np.int32),
        edge_type=msg_type[order].astype(np.int32),
        num_nodes=num_nodes,
        num_relations=num_relations,
    )


def pair_keys(a: np.ndarray, b: np.ndarray, num_nodes: int) -> np.ndarray:
    """One int64 key per unordered node pair."""
    a, b = a.astype(np.int64), b.astype(np.int64)
    return np.minimum(a, b) * num_nodes + np.maximum(a, b)


def triple_keys(src: np.ndarray, rel: np.ndarray, dst: np.ndarray, num_nodes: int, num_relations: int) -> np.ndarray:
    """One int64 key per directed typed edge."""
    return (src.astype(np.int64) * num_relations + rel.astype(np.int64)) * num_nodes + dst.astype(np.int64)


@dataclass(frozen=True)
class KnownTriples:
    """Sorted triple keys, for asking whether a candidate edge is true."""

    keys: np.ndarray
    num_nodes: int
    num_relations: int

    @classmethod
    def from_triples(cls, parts: list[Triples], num_nodes: int, num_relations: int) -> "KnownTriples":
        keys = np.concatenate([triple_keys(t.src, t.rel, t.dst, num_nodes, num_relations) for t in parts])
        return cls(np.unique(keys), num_nodes, num_relations)

    def contains(self, src: np.ndarray, rel: np.ndarray, dst: np.ndarray) -> np.ndarray:
        query = triple_keys(src, rel, dst, self.num_nodes, self.num_relations)
        pos = np.minimum(np.searchsorted(self.keys, query), len(self.keys) - 1)
        return self.keys[pos] == query


@dataclass(frozen=True)
class RelationPools:
    """Training edges grouped by relation, for frequency-weighted corruption.

    Drawing a random training edge of relation ``r`` and taking its object
    picks each object in proportion to how often it is an object of ``r``.
    A hub then appears as a negative about as often as it appears as a
    positive, so popularity alone cannot separate them.
    """

    ptr: np.ndarray  # int64, (R + 1,)
    heads: np.ndarray  # int64, train subjects sorted by relation
    tails: np.ndarray  # int64, train objects sorted by relation

    @classmethod
    def from_train(cls, train: Triples, num_relations: int) -> "RelationPools":
        order = np.argsort(train.rel, kind="stable")
        ptr = np.zeros(num_relations + 1, dtype=np.int64)
        np.cumsum(np.bincount(train.rel, minlength=num_relations), out=ptr[1:])
        return cls(ptr=ptr, heads=train.src[order], tails=train.dst[order])

    def draw(self, rel: np.ndarray, side: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """For each relation, a node drawn from its heads (side 0) or tails (side 1)."""
        start, count = self.ptr[rel], self.ptr[rel + 1] - self.ptr[rel]
        if (count == 0).any():
            missing = np.unique(rel[count == 0])
            raise ValueError(f"Relations with no training edges cannot be corrupted: {missing.tolist()}")
        pick = start + (rng.random(len(rel)) * count).astype(np.int64)
        return np.where(side == 0, self.heads[pick], self.tails[pick])
