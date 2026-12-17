"""Neighbor sampling over the destination-keyed message CSR.

This does what PyG's NeighborSampler does for LinkNeighborLoader, in numpy.
PyG's compiled sampling backends (pyg-lib, torch-sparse) have no wheels that
load on macOS with torch 2.4, and doing it here keeps the sampler identical
locally and on ASHE.

  - Starting from the seed nodes, each hop takes up to ``fanout`` incoming
    message edges per frontier node, uniformly without replacement. Nodes
    reached for the first time form the next frontier, so each node's edges
    are sampled at most once and no edge appears twice.
  - Edges between any excluded node pair are dropped after sampling. Training
    excludes each batch's target pairs, so a positive edge (or any other edge
    between the same two nodes) can't be read off the graph. The dropped edge
    still used its sampling slot.
  - Every node in the subgraph gets a self-loop.
  - Seeds come first in the node list, in the order given.
"""

from dataclasses import dataclass

import numpy as np

from cleangat.graph_data import MessageGraph, pair_keys


@dataclass(frozen=True)
class Subgraph:
    nodes: np.ndarray  # int64 global ids; nodes[:len(seeds)] are the seeds
    src: np.ndarray  # int64 local ids
    dst: np.ndarray  # int64 local ids
    edge_type: np.ndarray  # int64


def sample_offsets(degree: np.ndarray, fanout: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Pick up to ``fanout`` distinct offsets in ``range(degree[i])`` for each i.

    Returns (row, offset) pairs. Rows with degree <= fanout keep every offset.
    Rows with degree up to 2 x fanout sort random keys over all their offsets.
    Larger rows draw with replacement and redraw duplicates; with at most
    ``fanout`` of ``> 2 x fanout`` slots taken, few redraws are needed.
    """
    degree = np.asarray(degree, dtype=np.int64)
    rows_out, offsets_out = [], []

    small = np.flatnonzero(degree <= fanout)
    if len(small):
        rows = np.repeat(small, degree[small])
        rows_out.append(rows)
        offsets_out.append(np.arange(len(rows)) - np.repeat(np.cumsum(degree[small]) - degree[small], degree[small]))

    medium = np.flatnonzero((degree > fanout) & (degree <= 2 * fanout))
    if len(medium):
        rows = np.repeat(medium, degree[medium])
        offsets = np.arange(len(rows)) - np.repeat(np.cumsum(degree[medium]) - degree[medium], degree[medium])
        order = np.lexsort((rng.random(len(rows)), rows))  # rows ascending, random within row
        rank = np.arange(len(rows)) - np.repeat(np.cumsum(degree[medium]) - degree[medium], degree[medium])
        keep = order[rank < fanout]
        rows_out.append(rows[keep])
        offsets_out.append(offsets[keep])

    large = np.flatnonzero(degree > 2 * fanout)
    if len(large):
        draws = (rng.random((len(large), fanout)) * degree[large, None]).astype(np.int64)
        while True:
            draws.sort(axis=1)
            dup = np.zeros_like(draws, dtype=bool)
            dup[:, 1:] = draws[:, 1:] == draws[:, :-1]
            if not dup.any():
                break
            redraw_rows = np.nonzero(dup)[0]
            draws[dup] = (rng.random(len(redraw_rows)) * degree[large[redraw_rows]]).astype(np.int64)
        rows_out.append(np.repeat(large, fanout))
        offsets_out.append(draws.ravel())

    if not rows_out:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(rows_out), np.concatenate(offsets_out)


def sample_subgraph(
    graph: MessageGraph,
    seeds: np.ndarray,
    fanouts: list[int],
    rng: np.random.Generator,
    exclude_pairs: np.ndarray | None = None,
) -> Subgraph:
    """Sample a ``len(fanouts)``-hop subgraph around ``seeds``.

    ``exclude_pairs`` is a (2, P) array of global node pairs; message edges
    between them, in either direction, are dropped.
    """
    seeds = np.asarray(seeds, dtype=np.int64)
    if len(np.unique(seeds)) != len(seeds):
        raise ValueError("Seeds must be unique")
    nodes = [seeds]
    seen = np.zeros(graph.num_nodes, dtype=bool)
    seen[seeds] = True
    frontier = seeds
    srcs, dsts, types = [], [], []
    for fanout in fanouts:
        if len(frontier) == 0:
            break
        start = graph.indptr[frontier]
        rows, offsets = sample_offsets(graph.indptr[frontier + 1] - start, fanout, rng)
        edge_ids = start[rows] + offsets
        src = graph.src[edge_ids].astype(np.int64)
        srcs.append(src)
        dsts.append(frontier[rows])
        types.append(graph.edge_type[edge_ids].astype(np.int64))
        new = np.unique(src[~seen[src]])
        seen[new] = True
        nodes.append(new)
        frontier = new

    nodes_all = np.concatenate(nodes)
    src = np.concatenate(srcs) if srcs else np.zeros(0, dtype=np.int64)
    dst = np.concatenate(dsts) if dsts else np.zeros(0, dtype=np.int64)
    edge_type = np.concatenate(types) if types else np.zeros(0, dtype=np.int64)
    if exclude_pairs is not None and len(src):
        drop = np.isin(pair_keys(src, dst, graph.num_nodes), pair_keys(exclude_pairs[0], exclude_pairs[1], graph.num_nodes))
        src, dst, edge_type = src[~drop], dst[~drop], edge_type[~drop]

    local = np.full(graph.num_nodes, -1, dtype=np.int64)
    local[nodes_all] = np.arange(len(nodes_all))
    loops = np.arange(len(nodes_all), dtype=np.int64)
    return Subgraph(
        nodes=nodes_all,
        src=np.concatenate([local[src], loops]),
        dst=np.concatenate([local[dst], loops]),
        edge_type=np.concatenate([edge_type, np.full(len(loops), graph.self_loop_type, dtype=np.int64)]),
    )
