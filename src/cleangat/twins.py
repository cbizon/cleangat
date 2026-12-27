"""Twin families: groups of nodes whose training neighbourhoods nearly coincide.

Per-relation MRR follows how many held-out edges have a twin in training
(``relation_scores``): a model can answer for a node by likeness to another
that already has the edge. To train without that, keep one node of each
family and leave the rest out.

Two nodes are twins when the Jaccard overlap of their training
neighbourhoods, as sets of (relation, direction, neighbour), is at least
``threshold``, and each has at least ``min_neighbours`` entries. The floor
matters: thousands of ontology leaves have one parent and nothing else, and
they are identical as neighbourhoods without being redundant in any useful
sense. A family is a connected group of twins.

Comparing all pairs of 316,952 nodes is out of reach, so candidate pairs
come from MinHash: nodes that agree on a band of ``rows`` hashes. Within a
band's bucket each node is paired with the next one and with the bucket's
first, which is enough to connect a bucket of mutual twins without
enumerating its pairs. Every candidate is then checked exactly, so a family
never contains a pair linked on the estimate alone; a true pair can be missed
by every band (about 1.5% of pairs at exactly the threshold with the
defaults), and a family usually still connects through its other pairs.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from cleangat.graph_data import Triples, load_inputs
from cleangat.relation_scores import neighbourhoods

DEFAULT_THRESHOLD = 0.8
DEFAULT_MIN_NEIGHBOURS = 5


def minhash(ptr: np.ndarray, code: np.ndarray, num_hashes: int, rng: np.random.Generator) -> np.ndarray:
    """(num_hashes, N) MinHash signatures of each node's neighbourhood; nodes without one keep the maximum."""
    nodes = np.flatnonzero(np.diff(ptr) > 0)
    signatures = np.full((num_hashes, len(ptr) - 1), np.iinfo(np.uint64).max, dtype=np.uint64)
    values = code.astype(np.uint64)
    for h in range(num_hashes):
        mixed = values * np.uint64(rng.integers(1, 2**63) | 1) + np.uint64(rng.integers(0, 2**63))
        mixed ^= mixed >> np.uint64(29)
        mixed *= np.uint64(0xBF58476D1CE4E5B9)
        mixed ^= mixed >> np.uint64(32)
        signatures[h, nodes] = np.minimum.reduceat(mixed, ptr[nodes])
    return signatures


def candidate_pairs(signatures: np.ndarray, nodes: np.ndarray, rows: int) -> np.ndarray:
    """(2, P) distinct pairs of ``nodes`` that share a band of ``rows`` hashes."""
    pairs = []
    for band in range(signatures.shape[0] // rows):
        key = signatures[band * rows].copy()
        for row in range(band * rows + 1, (band + 1) * rows):
            key = key * np.uint64(0x9E3779B97F4A7C15) + signatures[row]
        order = nodes[np.argsort(key[nodes], kind="stable")]
        same = key[order][1:] == key[order][:-1]
        pairs.append(np.stack([order[:-1][same], order[1:][same]]))
        starts = np.flatnonzero(np.r_[True, ~same])
        head = np.repeat(order[starts], np.diff(np.r_[starts, len(order)]))
        pairs.append(np.stack([head[head != order], order[head != order]]))
    return np.unique(np.sort(np.concatenate(pairs, axis=1), axis=0), axis=1)


def jaccard(ptr: np.ndarray, code: np.ndarray, a: int, b: int) -> float:
    own, theirs = code[ptr[a] : ptr[a + 1]], code[ptr[b] : ptr[b + 1]]
    shared = len(np.intersect1d(own, theirs, assume_unique=True))
    return shared / (len(own) + len(theirs) - shared)


def twin_families(
    train: Triples,
    num_nodes: int,
    threshold: float = DEFAULT_THRESHOLD,
    min_neighbours: int = DEFAULT_MIN_NEIGHBOURS,
    seed: int = 0,
    num_hashes: int = 64,
    rows: int = 4,
) -> np.ndarray:
    """A family id per node; a node with no twin is a family of one."""
    ptr, code = neighbourhoods(train, num_nodes)
    eligible = np.flatnonzero(np.diff(ptr) >= min_neighbours)
    signatures = minhash(ptr, code, num_hashes, np.random.default_rng(seed))
    pairs = candidate_pairs(signatures, eligible, rows)
    # The share of agreeing hashes estimates the overlap to about 0.05; this only saves exact checks on hopeless pairs.
    estimate = (signatures[:, pairs[0]] == signatures[:, pairs[1]]).mean(axis=0)
    pairs = pairs[:, estimate >= threshold - 0.2]
    twins = np.array([jaccard(ptr, code, a, b) >= threshold for a, b in pairs.T], dtype=bool)
    links = sparse.coo_matrix((np.ones(twins.sum()), (pairs[0, twins], pairs[1, twins])), shape=(num_nodes, num_nodes))
    return connected_components(links, directed=False)[1]


def redundant_nodes(families: np.ndarray, degree: np.ndarray) -> np.ndarray:
    """Every node but one per family: the best-connected member stays, the lowest index among equals."""
    order = np.lexsort((np.arange(len(families)), -degree, families))
    first = np.r_[True, families[order][1:] != families[order][:-1]]
    return np.sort(order[~first])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="List the nodes to leave out so that one of each twin family remains")
    parser.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
    parser.add_argument("--output", type=Path, default=Path("data/twins/excluded_nodes.npy"))
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--min-neighbours", type=int, default=DEFAULT_MIN_NEIGHBOURS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-hashes", type=int, default=64)
    parser.add_argument("--rows", type=int, default=4, help="hashes per band; a lower threshold needs fewer, or pairs near it are missed")
    args = parser.parse_args(argv)
    inputs = load_inputs(args.inputs_dir)
    train = inputs.triples["train"]
    families = twin_families(train, inputs.num_nodes, args.threshold, args.min_neighbours, args.seed, args.num_hashes, args.rows)
    degree = np.bincount(np.concatenate([train.src, train.dst]), minlength=inputs.num_nodes)
    excluded = redundant_nodes(families, degree)
    out = np.zeros(inputs.num_nodes, dtype=bool)
    out[excluded] = True
    lost = out[train.src] | out[train.dst]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, excluded)
    sizes = np.bincount(families)
    print(f"{int((sizes > 1).sum()):,} families, the largest of {int(sizes.max()):,}; {len(excluded):,} of {inputs.num_nodes:,} nodes left out ({len(excluded) / inputs.num_nodes:.1%}); "
          f"{int(lost.sum()):,} of {len(train):,} training edges go with them ({lost.mean():.1%}); wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
