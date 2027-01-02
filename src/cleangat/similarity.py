"""Link prediction by likeness alone: give a node the edges of the nodes it resembles.

No model and no training. Two nodes are alike to the degree that their
training neighbourhoods overlap: the Jaccard overlap of their sets of
(relation, direction, neighbour), the definition ``relation_scores`` and
``twins`` use. A node's *look-alikes at X* are the other nodes whose overlap
with it is at least ``X``.

To answer ``(h, r, ?)``, a candidate tail ``c`` is *supported* by every
look-alike ``n`` of ``h`` that has the edge ``(n, r, c)`` in training.
``(?, r, t)`` is answered the same way from the look-alikes of ``t``. A
held-out edge is never in a training neighbourhood, so it supports nothing.
Four scores are kept for every threshold ``X`` in ``GRID``:

  - ``any``: 1 if some look-alike at X supports the candidate, else 0. This is
    "assign the node all the edges of its look-alikes" read as a ranking.
  - ``count``: how many look-alikes at X support it.
  - ``sum``: the summed overlap of the look-alikes at X that support it.
  - ``sum_squared``: the same with each overlap squared, so close look-alikes
    count for more.

Ranking is the GAT's (``cleangat.evaluate``), reproduced draw for draw: the
same held-out edges in the same order, the same candidates from the same
random stream, the same filter (a candidate that is a known true edge, or the
true node drawn again, is removed), and ties broken with the same uniform
numbers. Ties matter here far more than for a model, because most candidates
score zero: a tie is broken uniformly at random, so a true node with no
support lands at a random place among the unsupported candidates, below every
supported one. Nothing is ranked optimistically.

The rule taken literally is also counted, over every node and not only over
the sampled candidates: at each X, how many new (node, relation, direction,
neighbour) entries the look-alikes hand out, and how many of those are
held-out edges. An edge is two entries, one from each end.

``GRID`` starts at 0, which stands for any overlap at all: every node that
shares at least one entry is a look-alike. A node with no training edge has
no look-alike at any threshold.

The work is split by node into shards (``run``) that are merged afterwards
(``merge``); a shard needs only ``edges.npz`` and the node count, and imports
nothing heavier than scipy.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse

from cleangat.graph_data import SPLIT_IDS, KnownTriples, RelationPools, Triples, load_excluded, triples_without_nodes

GRID = (0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
VARIANTS = ("any", "count", "sum", "sum_squared")
DEFAULT_NUM_CANDIDATES = 1000  # as cleangat.evaluate
EVALUATE_BATCH = 256  # the batch size of cleangat.evaluate.ranking_metrics; the random stream depends on it
MIN_RELATION_TRIPLES = 20  # as cleangat.evaluate
SCORE_DECIMALS = 9


def load_edges(inputs_dir: Path) -> tuple[dict[str, Triples], int, int]:
    """The triples of each split, the number of nodes and the number of relations; reads no features."""
    num_nodes = np.load(inputs_dir / "node_categories.npy", mmap_mode="r").shape[0]
    with np.load(inputs_dir / "edges.npz") as edges:
        src, dst = edges["src"].astype(np.int64), edges["dst"].astype(np.int64)
        rel, split = edges["edge_type"].astype(np.int64), edges["split"]
    if len(src) and (min(src.min(), dst.min()) < 0 or max(src.max(), dst.max()) >= num_nodes):
        raise ValueError(f"Edge endpoints fall outside 0..{num_nodes - 1}")
    unknown = set(np.unique(split).tolist()) - set(SPLIT_IDS.values())
    if unknown:
        raise ValueError(f"Unknown split ids {sorted(unknown)}")
    triples = {name: Triples(src[split == i], rel[split == i], dst[split == i]) for name, i in SPLIT_IDS.items()}
    return triples, num_nodes, int(rel.max()) + 1


def entry_codes(triples: Triples, num_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Each edge as two neighbourhood entries: the node that owns it and its (relation, direction, neighbour) code."""
    code = np.concatenate([(2 * triples.rel) * num_nodes + triples.dst, (2 * triples.rel + 1) * num_nodes + triples.src])
    return np.concatenate([triples.src, triples.dst]), code


def incidence(train: Triples, num_nodes: int) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Nodes by neighbourhood entries, 1 where the node has the entry, and the sorted codes the columns stand for."""
    owner, code = entry_codes(train, num_nodes)
    codes, column = np.unique(code, return_inverse=True)
    matrix = sparse.csr_matrix((np.ones(len(code), dtype=np.int32), (owner, column)), shape=(num_nodes, len(codes)))
    matrix.data[:] = 1  # a repeated training edge is still one entry
    matrix.sort_indices()
    return matrix, codes


def columns_of(codes: np.ndarray, code: np.ndarray) -> np.ndarray:
    """The column of each code, or -1 for an entry no node has in training."""
    at = np.minimum(np.searchsorted(codes, code), len(codes) - 1)
    return np.where(codes[at] == code, at, -1)


def overlaps(a: sparse.csr_matrix, a_t: sparse.csr_matrix, degree: np.ndarray, nodes: np.ndarray, floor: float):
    """Every other node whose neighbourhood overlaps that of one of ``nodes`` by at least ``floor``.

    Returns parallel arrays: the position in ``nodes``, the look-alike, and
    the Jaccard overlap, in order of position.
    """
    shared = (a[nodes] @ a_t).tocoo()
    overlap = shared.data / (degree[nodes][shared.row] + degree[shared.col] - shared.data)
    keep = (shared.col != nodes[shared.row]) & (overlap >= floor)
    order = np.argsort(shared.row[keep], kind="stable")
    return shared.row[keep][order].astype(np.int64), shared.col[keep][order].astype(np.int64), overlap[keep][order]


def grid_bin(overlap: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """The highest threshold each overlap reaches, as an index into ``grid``."""
    return np.searchsorted(grid, overlap, side="right") - 1


def support(a: sparse.csr_matrix, rows: np.ndarray, lookalike: np.ndarray, overlap: np.ndarray, num_rows: int, grid: np.ndarray):
    """What the look-alikes of each row hold, by the highest threshold each look-alike reaches.

    A sparse (num_rows * len(grid), entries) matrix. Row ``i * len(grid) + k``
    is row ``i``'s look-alikes whose overlap falls in grid bin ``k``. Returns
    the matrix's sorted keys ``row * entries + column`` and, for each, how
    many of those look-alikes hold the entry, their summed overlap and their
    summed squared overlap.
    """
    bins = len(grid)
    place = (rows * bins + grid_bin(overlap, grid), lookalike)
    shape = (num_rows * bins, a.shape[0])
    # one product carries the number (imaginary part) and the summed overlap (real part)
    held = (sparse.csr_matrix((overlap + 1j, place), shape=shape) @ a).tocsr()
    squared = (sparse.csr_matrix((overlap**2, place), shape=shape) @ a).tocsr()
    held.sort_indices()
    squared.sort_indices()
    if not np.array_equal(held.indptr, squared.indptr) or not np.array_equal(held.indices, squared.indices):
        raise ValueError("The two support products disagree on which entries are held")
    row = np.repeat(np.arange(held.shape[0], dtype=np.int64), np.diff(held.indptr))
    return row * a.shape[1] + held.indices, np.rint(held.data.imag).astype(np.int64), held.data.real, squared.data


def look_up(keys: np.ndarray, values: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """``values`` at the ``wanted`` keys, zero where a key is absent; ``keys`` is sorted."""
    if not len(keys):
        return np.zeros(wanted.shape, dtype=values.dtype)
    at = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
    return np.where(keys[at] == wanted, values[at], 0)


def ranks_from_support(count: np.ndarray, total: np.ndarray, squared: np.ndarray, filtered: np.ndarray, tie: np.ndarray) -> np.ndarray:
    """Rank of column 0 under each variant and threshold.

    ``count``, ``total`` and ``squared`` are (Q, C, G): the number, the summed
    overlap and the summed squared overlap of the supporters of each candidate
    at each threshold or above.
    ``filtered`` (Q, C) marks candidates that are out of the ranking. ``tie``
    (Q,) in [0, 1) places the true node among the candidates it ties with.
    Returns (Q, len(VARIANTS), G).
    """
    out = np.zeros((count.shape[0], len(VARIANTS), count.shape[2]), dtype=np.int64)
    # Sums of the same overlaps added in another order differ in the last bits; rounding keeps those ties ties.
    for v, score in enumerate(((count > 0).astype(np.float64), count.astype(np.float64), total.round(SCORE_DECIMALS), squared.round(SCORE_DECIMALS))):
        rivals = np.where(filtered[:, 1:, None], -np.inf, score[:, 1:, :])
        true = score[:, :1, :]
        greater = (rivals > true).sum(axis=1)
        ties = (rivals == true).sum(axis=1)
        out[:, v, :] = 1 + greater + (tie[:, None] * (ties + 1)).astype(np.int64)
    return out


def replay_candidates(triples: Triples, pools: RelationPools, rng: np.random.Generator, num_candidates: int, batch_size: int = EVALUATE_BATCH):
    """The candidates and tie-breaking numbers ``evaluate.ranking_metrics`` draws, in its order.

    Yields ``(start, stop, corrupt_object, candidates, tie)`` for each batch
    of triples and each side: ``candidates`` is (stop - start, num_candidates
    - 1) and ``tie`` is the uniform number each triple's ties are broken with.
    """
    for start in range(0, len(triples), batch_size):
        stop = min(start + batch_size, len(triples))
        rel = np.repeat(triples.rel[start:stop], num_candidates - 1)
        for corrupt_object in (True, False):
            side = np.full(len(rel), 1 if corrupt_object else 0)
            candidates = pools.draw(rel, side, rng).reshape(stop - start, num_candidates - 1)
            yield start, stop, corrupt_object, candidates, rng.random(stop - start)


def shard_queries(triples: Triples, pools: RelationPools, known: KnownTriples, rng: np.random.Generator, num_candidates: int,
                  shard: int, num_shards: int, only: np.ndarray | None = None) -> dict:
    """The queries whose fixed node falls in ``shard``, with the candidates the GAT evaluation ranks for them.

    A query is one side of one held-out triple. ``side`` 0 ranks the object
    (the fixed node is the subject) and 1 ranks the subject. Column 0 of
    ``nodes`` is the true node. ``only`` marks the triples to return; the
    random stream still runs over all of them.
    """
    parts = {key: [] for key in ("edge", "side", "node", "rel", "nodes", "filtered", "tie")}
    for start, stop, corrupt_object, candidates, tie in replay_candidates(triples, pools, rng, num_candidates):
        src, rel, dst = triples.src[start:stop], triples.rel[start:stop], triples.dst[start:stop]
        fixed, true = (src, dst) if corrupt_object else (dst, src)
        mine = np.flatnonzero((fixed % num_shards == shard) & (True if only is None else only[start:stop]))
        if not len(mine):
            continue
        nodes = np.concatenate([true[mine, None], candidates[mine]], axis=1)
        fixed_full = np.repeat(fixed[mine, None], num_candidates, axis=1)
        rel_full = np.repeat(rel[mine, None], num_candidates, axis=1)
        cand_src, cand_dst = (fixed_full, nodes) if corrupt_object else (nodes, fixed_full)
        filtered = known.contains(cand_src.ravel(), rel_full.ravel(), cand_dst.ravel()).reshape(nodes.shape)
        filtered |= nodes == nodes[:, :1]
        filtered[:, 0] = False
        parts["edge"].append(start + mine)
        parts["side"].append(np.full(len(mine), 0 if corrupt_object else 1))
        parts["node"].append(fixed[mine])
        parts["rel"].append(rel[mine])
        parts["nodes"].append(nodes.astype(np.int32))
        parts["filtered"].append(filtered)
        parts["tie"].append(tie[mine])
    if not parts["edge"]:
        return {"edge": np.zeros(0, np.int64), "side": np.zeros(0, np.int64), "node": np.zeros(0, np.int64), "rel": np.zeros(0, np.int64),
                "nodes": np.zeros((0, num_candidates), np.int32), "filtered": np.zeros((0, num_candidates), bool), "tie": np.zeros(0)}
    return {key: np.concatenate(value) for key, value in parts.items()}


def pack(work: np.ndarray, budget: float) -> list[tuple[int, int]]:
    """Consecutive runs ``[start, stop)`` whose ``work`` adds up to at most ``budget``; an item over budget goes alone."""
    runs, start, used = [], 0, 0.0
    for i, w in enumerate(work):
        if i > start and used + w > budget:
            runs.append((start, i))
            start, used = i, 0.0
        used += w
    if len(work) > start:
        runs.append((start, len(work)))
    return runs


def grouped(node: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """An order that sorts ``node``, and where each of the sorted ``nodes`` starts and ends in it."""
    order = np.argsort(node, kind="stable")
    return order, np.searchsorted(node[order], np.append(nodes, nodes[-1] + 1 if len(nodes) else 0))


def run_shard(triples: dict[str, Triples], num_nodes: int, num_relations: int, split: str, shard: int, num_shards: int, seed: int = 0,
              num_candidates: int = DEFAULT_NUM_CANDIDATES, limit: int | None = None, grid: tuple = GRID,
              overlap_budget: float = 3e7, support_budget: float = 3e7, query_batch: int = 500,
              ranked_from: dict[str, Triples] | None = None, filter_reversed: bool = False) -> dict:
    """Rank the shard's queries at every threshold, and count what the literal rule hands the shard's nodes.

    ``seed``, ``num_candidates`` and ``limit`` mean what they mean to
    ``cleangat.evaluate``, and reproduce its edges and candidates. The budgets
    bound memory, not results. ``ranked_from`` is the graph whose held-out
    edges are ranked and whose training edges supply the candidates, when
    that is not the graph the look-alikes are read from: what
    ``cleangat.evaluate --candidates-exclude-nodes`` does for a model.
    ``filter_reversed`` also removes a candidate whose edge the other way
    round is a training edge, as ``cleangat.evaluate --filter-reversed`` does.
    """
    grid = np.asarray(grid, dtype=np.float64)
    bins = len(grid)
    train = triples["train"]
    a, codes = incidence(train, num_nodes)
    a_t = a.T.tocsr()
    entries = a.shape[1]
    degree = np.diff(a.indptr)
    column_degree = np.diff(a_t.indptr)
    true_edges = list(triples.values()) + ([Triples(train.dst, train.rel, train.src)] if filter_reversed else [])
    known = KnownTriples.from_triples(true_edges, num_nodes, num_relations)
    ranked_from = triples if ranked_from is None else ranked_from
    pools = RelationPools.from_train(ranked_from["train"], num_relations)
    rng = np.random.default_rng(seed)
    ranked = ranked_from[split]
    if limit is not None and limit < len(ranked):
        ranked = ranked.take(rng.choice(len(ranked), size=limit, replace=False))
    queries = shard_queries(ranked, pools, known, rng, num_candidates, shard, num_shards)
    num_queries = len(queries["edge"])

    # every node of the shard, connected or not, so that queries and held-out entries group exactly
    nodes = np.flatnonzero(np.arange(num_nodes) % num_shards == shard)
    query_order, query_ptr = grouped(queries["node"], nodes)
    # Held-out entries of the shard's nodes, for the literal rule: every held-out split, each edge from both ends.
    held = {}
    for name, part in triples.items():
        if name == "train":
            continue
        owner, code = entry_codes(part, num_nodes)
        mine = owner % num_shards == shard
        held[name] = {"node": owner[mine], "column": columns_of(codes, code[mine]), "total": int(mine.sum())}

    out = {
        "edge": queries["edge"], "side": queries["side"],
        "rank": np.zeros((num_queries, len(VARIANTS), bins), dtype=np.int32),
        "rivals": (num_candidates - 1 - queries["filtered"][:, 1:].sum(axis=1)).astype(np.int32),
        "true_support": np.zeros((num_queries, bins), dtype=bool),
        "supported_rivals": np.zeros((num_queries, bins), dtype=np.int32),
        "best_overlap": np.zeros(num_queries),
        "predicted": np.zeros(bins, dtype=np.int64),
        **{f"hits_{name}": np.zeros(bins, dtype=np.int64) for name in held},
        **{f"total_{name}": np.int64(h["total"]) for name, h in held.items()},
    }
    held_order = {name: grouped(h["node"], nodes) for name, h in held.items()}

    # the cost of comparing a node with everything that shares an entry with it
    overlap_work = np.asarray(a[nodes] @ column_degree.astype(np.float64)).ravel()
    started = time.time()
    for chunk_start, chunk_stop in pack(overlap_work, overlap_budget):
        chunk = nodes[chunk_start:chunk_stop]
        row, lookalike, overlap = overlaps(a, a_t, degree, chunk, grid[0])
        support_work = np.bincount(row, weights=degree[lookalike].astype(np.float64), minlength=len(chunk))
        row_ptr = np.searchsorted(row, np.arange(len(chunk) + 1))
        for lo, hi in pack(support_work, support_budget):
            block = slice(row_ptr[lo], row_ptr[hi])
            local = row[block] - lo
            keys, number, summed, summed_squares = support(a, local, lookalike[block], overlap[block], hi - lo, grid)
            by_row = sparse.csr_matrix((overlap[block], (local, lookalike[block])), shape=(hi - lo, num_nodes))

            # ---- the literal rule: every entry some look-alike holds, by the highest threshold at which it is handed over
            holder, column = keys // entries // bins, keys % entries
            pair = holder * entries + column
            order = np.argsort(pair, kind="stable")  # keys are sorted by bin within a holder, so the last of a pair is its highest bin
            pair = pair[order]
            last = np.r_[pair[1:] != pair[:-1], True] if len(pair) else np.zeros(0, dtype=bool)
            pair, top = pair[last], ((keys // entries) % bins)[order][last]
            own = a[chunk[lo:hi]]
            own_pair = np.repeat(np.arange(hi - lo, dtype=np.int64), np.diff(own.indptr)) * entries + own.indices
            new = look_up(own_pair, np.ones(len(own_pair), dtype=bool), pair) == 0
            out["predicted"] += np.bincount(top[new], minlength=bins)
            for name, h in held.items():
                h_order, h_ptr = held_order[name]
                rows = h_order[h_ptr[chunk_start + lo] : h_ptr[chunk_start + hi]]
                rows = rows[h["column"][rows] >= 0]
                wanted = (np.searchsorted(chunk[lo:hi], h["node"][rows])) * entries + h["column"][rows]
                reached = look_up(pair, top + 1, wanted)
                out[f"hits_{name}"] += np.bincount(reached[reached > 0] - 1, minlength=bins)

            # ---- the shard's queries on these nodes
            mine = query_order[query_ptr[chunk_start + lo] : query_ptr[chunk_start + hi]]
            for at in range(0, len(mine), query_batch):
                q = mine[at : at + query_batch]
                holder = np.searchsorted(chunk[lo:hi], queries["node"][q])
                code = (2 * queries["rel"][q] + queries["side"][q])[:, None] * num_nodes + queries["nodes"][q]
                column = columns_of(codes, code)
                wanted = (holder[:, None, None] * bins + np.arange(bins)) * entries + column[:, :, None]
                present = column[:, :, None] >= 0
                # supporters at each threshold or above
                count, total, squared = (np.where(present, look_up(keys, values, wanted), 0)[:, :, ::-1].cumsum(axis=2)[:, :, ::-1]
                                         for values in (number, summed, summed_squares))
                filtered = queries["filtered"][q]
                out["rank"][q] = ranks_from_support(count, total, squared, filtered, queries["tie"][q])
                out["true_support"][q] = count[:, 0, :] > 0
                out["supported_rivals"][q] = ((count[:, 1:, :] > 0) & ~filtered[:, 1:, None]).sum(axis=1)
                # the closest look-alike that has the true edge in training
                has_edge = column[:, 0] >= 0
                if has_edge.any():
                    holders = a_t[column[has_edge, 0]].astype(np.float64)
                    out["best_overlap"][q[has_edge]] = by_row[holder[has_edge]].multiply(holders).max(axis=1).toarray().ravel()
        print(f"shard {shard}: nodes {chunk_stop:,} of {len(nodes):,}, {time.time() - started:.0f}s", flush=True)
    return out


def merge(shards: list[dict], num_triples: int) -> dict:
    """Shard results put back in triple order: ranks become (T, 2, variants, thresholds), side 0 ranking the object."""
    edge, side = np.concatenate([s["edge"] for s in shards]), np.concatenate([s["side"] for s in shards])
    place = edge * 2 + side
    if len(place) != 2 * num_triples or len(np.unique(place)) != len(place):
        raise ValueError(f"Shards hold {len(place)} queries, {len(np.unique(place))} distinct; expected {2 * num_triples}")
    order = np.argsort(place)
    out = {}
    for key in ("rank", "rivals", "true_support", "supported_rivals", "best_overlap"):
        value = np.concatenate([s[key] for s in shards])[order]
        out[key] = value.reshape(num_triples, 2, *value.shape[1:])
    for key in shards[0]:
        if key.startswith(("predicted", "hits_", "total_")):
            out[key] = np.sum([s[key] for s in shards], axis=0)
    return out


def averages(ranks: np.ndarray, rel: np.ndarray, exclude: np.ndarray, min_triples: int = MIN_RELATION_TRIPLES) -> dict:
    """MRR and hits at 1 and 10 of (T, 2) ranks under four averages.

    Over edges and over relations (each relation with at least
    ``min_triples`` triples counting once), with and without the ``exclude``
    relations.
    """
    measures = {"mrr": 1.0 / ranks, "hits_at_1": (ranks <= 1).astype(np.float64), "hits_at_10": (ranks <= 10).astype(np.float64)}
    relations, counts = np.unique(rel, return_counts=True)
    supported = relations[counts >= min_triples]
    kept_edges = ~np.isin(rel, exclude)
    kept_relations = ~np.isin(supported, exclude)
    out = {"triples": int(len(rel)), "relations": int(len(supported)), "relations_without_excluded": int(kept_relations.sum())}
    for name, value in measures.items():
        per_triple = value.mean(axis=1)
        sums = np.bincount(rel, weights=per_triple, minlength=int(relations.max()) + 1 if len(relations) else 0)
        per_relation = np.array([sums[r] / n for r, n in zip(relations, counts)])[counts >= min_triples]
        out[name] = {
            "edge": float(per_triple.mean()) if len(rel) else None,
            "edge_without_excluded": float(per_triple[kept_edges].mean()) if kept_edges.any() else None,
            "relation": float(per_relation.mean()) if len(per_relation) else None,
            "relation_without_excluded": float(per_relation[kept_relations].mean()) if kept_relations.any() else None,
        }
        if name == "mrr":
            out["per_relation_mrr"] = {str(int(r)): float(v) for r, v in zip(supported, per_relation)}
    return out


def summarise(merged: dict, rel: np.ndarray, exclude: np.ndarray, split: str, grid: tuple = GRID) -> dict:
    """Every variant at every threshold: the averages, coverage, and the literal rule's precision and recall.

    Precision is the share of the entries handed out that are held-out edges
    of any split; recall is the share of ``split``'s entries handed out.
    Thresholds are cumulative: at X, everything a look-alike at X or above holds.
    """
    predicted = merged["predicted"][::-1].cumsum()[::-1]
    hits = {key[5:]: merged[key][::-1].cumsum()[::-1] for key in merged if key.startswith("hits_")}
    out = []
    for k, threshold in enumerate(grid):
        row = {
            "threshold": float(threshold),
            "true_supported": float(merged["true_support"][:, :, k].mean()),
            "any_supported": float((merged["true_support"][:, :, k] | (merged["supported_rivals"][:, :, k] > 0)).mean()),
            "supported_rivals": float(merged["supported_rivals"][:, :, k].mean()),
            "predicted": int(predicted[k]),
            "precision": float(sum(h[k] for h in hits.values()) / predicted[k]) if predicted[k] else None,
            "recall": float(hits[split][k] / merged[f"total_{split}"]),
        }
        for v, variant in enumerate(VARIANTS):
            row[variant] = averages(merged["rank"][:, :, v, k].astype(np.float64), rel, exclude)
        out.append(row)
    return {"split": split, "triples": int(len(rel)), "rivals": float(merged["rivals"].mean()), "thresholds": out}


def ranked_triples(triples: dict[str, Triples], split: str, seed: int, limit: int | None) -> Triples:
    """The held-out triples a run ranks, in the order it ranks them."""
    ranked = triples[split]
    if limit is not None and limit < len(ranked):
        ranked = ranked.take(np.random.default_rng(seed).choice(len(ranked), size=limit, replace=False))
    return ranked


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Link prediction from neighbourhood overlap alone")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "merge"):
        sub = commands.add_parser(name)
        sub.add_argument("--inputs-dir", type=Path, required=True)
        sub.add_argument("--shards-dir", type=Path, required=True)
        sub.add_argument("--split", default="valid", choices=["valid", "test"])
        sub.add_argument("--num-shards", type=int, required=True)
        sub.add_argument("--num-candidates", type=int, default=DEFAULT_NUM_CANDIDATES)
        sub.add_argument("--limit", type=int, default=None, help="rank a random sample of this many triples, as cleangat.evaluate does")
        sub.add_argument("--seed", type=int, default=0, help="the seed of the evaluation whose candidates are reproduced")
        sub.add_argument("--exclude-nodes", type=Path, default=None, help="a .npy of node indices to leave out of the graph altogether, as cleangat.train does")
        sub.add_argument("--candidates-exclude-nodes", type=Path, default=None,
                         help="a .npy of node indices to leave out of the ranked edges and the candidates only, as cleangat.evaluate does")
    commands.choices["run"].add_argument("--shard", type=int, required=True)
    commands.choices["run"].add_argument("--filter-reversed", action="store_true", help="also remove candidates whose edge the other way round is a training edge")
    commands.choices["merge"].add_argument("--output", type=Path, required=True, help="per-edge ranks (.npz)")
    commands.choices["merge"].add_argument("--summary", type=Path, required=True, help="the sweep (.json)")
    commands.choices["merge"].add_argument("--exclude-relations", nargs="*", default=[], help="relation names the 'without' averages leave out")
    args = parser.parse_args(argv)

    triples, num_nodes, num_relations = load_edges(args.inputs_dir)
    if args.exclude_nodes is not None:
        triples = triples_without_nodes(triples, load_excluded(args.exclude_nodes, num_nodes), num_nodes, num_relations)
    ranked_from = triples
    if args.candidates_exclude_nodes is not None:
        ranked_from = triples_without_nodes(triples, load_excluded(args.candidates_exclude_nodes, num_nodes), num_nodes, num_relations)
    if args.command == "run":
        if not 0 <= args.shard < args.num_shards:
            raise ValueError(f"--shard must be in 0..{args.num_shards - 1}")
        result = run_shard(triples, num_nodes, num_relations, args.split, args.shard, args.num_shards, args.seed, args.num_candidates, args.limit,
                           ranked_from=ranked_from, filter_reversed=args.filter_reversed)
        args.shards_dir.mkdir(parents=True, exist_ok=True)
        np.savez(args.shards_dir / f"shard_{args.shard:04d}_of_{args.num_shards:04d}.npz", **result)
        print(f"shard {args.shard}: {len(result['edge']):,} queries", flush=True)
        return
    shards = []
    for shard in range(args.num_shards):
        with np.load(args.shards_dir / f"shard_{shard:04d}_of_{args.num_shards:04d}.npz") as saved:
            shards.append({key: saved[key] for key in saved.files})
    ranked = ranked_triples(ranked_from, args.split, args.seed, args.limit)
    merged = merge(shards, len(ranked))
    names = [entry["name"] for entry in json.loads((args.inputs_dir / "edge_types.json").read_text())]
    exclude = np.array([names.index(name) for name in args.exclude_relations], dtype=np.int64)
    summary = summarise(merged, ranked.rel, exclude, args.split) | {
        "grid": list(GRID), "variants": list(VARIANTS), "seed": args.seed, "num_candidates": args.num_candidates,
        "excluded_relations": args.exclude_relations, "relation_names": names,
    }
    np.savez_compressed(args.output, src=ranked.src, rel=ranked.rel, dst=ranked.dst, grid=np.array(GRID), **merged)
    args.summary.write_text(json.dumps(summary) + "\n")
    best = max(((row[v]["mrr"]["edge"], v, row["threshold"]) for row in summary["thresholds"] for v in VARIANTS))
    print(f"{len(ranked):,} triples; best edge-averaged MRR {best[0]:.3f} ({best[1]} at {best[2]}); wrote {args.output} and {args.summary}", flush=True)


if __name__ == "__main__":
    main()
