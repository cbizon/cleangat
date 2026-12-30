"""Measurements of what a trained DistMult is doing, for docs/pilot/distmult.md.

Four questions, one subcommand each. All of them read training edges only to
describe a node, and rank or compare on held-out edges.

``vectors``: one vector per node from a checkpoint, as a ``.npy``. For
DistMult, RotatE and the free-vector model it is the learned vector; for a GNN
it is the final-layer vector the scorer reads. ``svd`` writes vectors with no
training at all: the leading singular vectors of the nodes-by-neighbourhood
matrix, scaled by their singular values.

``likeness``: is a model's vector a measure of likeness between nodes?
Pairs of nodes are sampled evenly over tenths of neighbourhood overlap and the
cosine of their vectors is recorded; then, the other way round, the overlap of
each sampled node with its nearest nodes by cosine.

``lookup``: the similarity lookup of ``cleangat.similarity`` with one change:
a node's look-alikes are its ``k`` nearest nodes by cosine of a model's
vectors, each weighted by its cosine to the power ``p``, where the original
uses every node that shares an edge, weighted by squared overlap. To answer
``(s, r, ?)``, a candidate ``c`` scores the summed weight of the look-alikes
``s'`` of ``s`` that have ``(s', r, c)`` in training. Same held-out edges, same
candidates, same filter and the same random tie-breaks as
``cleangat.evaluate``, and the rank files have its layout. If this recovers a
model's MRR, the model is a lookup with a learned notion of likeness.

``relations``: what a symmetric score costs. Per relation: how often its
edges run both ways, how far its subjects and objects are the same nodes, and
how many queries are offered a candidate whose edge the other way round is in
training (a "reverse rival"), with each model's MRR on queries with and
without one.

``direction``: the question a symmetric score cannot answer, which the
ranking never asks. For held-out edges whose two nodes could each sit at
either end of the relation, is ``(s, r, o)`` scored above ``(o, r, s)``?
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from cleangat.evaluate import DEFAULT_NUM_CANDIDATES, Scorer, load_scorer
from cleangat.features import load_relation_names
from cleangat.graph_data import KnownTriples, RelationPools, Triples
from cleangat.no_twins import OVERLAP_BINS, load_ranks
from cleangat.similarity import SCORE_DECIMALS, incidence, load_edges, look_up, overlaps, shard_queries

MIN_RELATION_EDGES = 50
LOOKUP_VARIANTS = tuple((k, p) for k in (10, 50, 200) for p in (1, 2, 8))


def checkpoint_vectors(inputs_dir: Path, checkpoint: Path, device: torch.device) -> np.ndarray:
    """One vector per node: a free-vector model's learned vectors, or a GNN's final-layer vectors."""
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    if saved.get("kind") == "kge":
        state = saved["model_state"]
        # RotatE keeps the real and imaginary halves of a node's vector apart.
        parts = [state[name] for name in ("node_emb.weight", "node_emb_im.weight") if name in state]
        return torch.cat(parts, dim=1).cpu().numpy().astype(np.float32)
    from cleangat.extract import load_model
    from cleangat.graph_data import build_message_graph, load_inputs, without_nodes
    from cleangat.extract import excluded_nodes
    from cleangat.inference import full_forward

    inputs = load_inputs(inputs_dir)
    model, saved = load_model(checkpoint, device)
    seen = without_nodes(inputs, excluded_nodes(saved))
    graph = build_message_graph(seen.triples["train"], inputs.num_nodes, inputs.num_relations)
    with torch.no_grad():
        embeddings = full_forward(model, torch.from_numpy(inputs.text).to(device), torch.from_numpy(inputs.categories).to(device), graph, device)
    return embeddings.float().cpu().numpy()


def svd_vectors(train: Triples, num_nodes: int, dim: int, seed: int = 0) -> np.ndarray:
    """The ``dim`` leading left singular vectors of the nodes-by-neighbourhood matrix, each scaled by its singular value.

    No model and no training: two nodes with the same training edges get the
    same vector, and nodes whose edges go to the same kinds of node get
    similar ones. It is what a factorisation of the neighbourhoods gives
    before any loss, negatives or relation weights are involved.
    """
    from scipy.sparse.linalg import svds

    matrix, _ = incidence(train, num_nodes)
    start = np.random.default_rng(seed).standard_normal(min(matrix.shape))
    u, s, _ = svds(matrix.astype(np.float32), k=dim, v0=start.astype(np.float32))
    order = np.argsort(-s)
    return (u[:, order] * s[order]).astype(np.float32)


def unit_rows(vectors: np.ndarray) -> np.ndarray:
    """Rows scaled to length 1; a row of zeros stays zero, so its cosine with anything is 0."""
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.where(norm > 0, norm, 1.0)).astype(np.float32)


def nearest(vectors: np.ndarray, k: int, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """For every node, its ``k`` nearest other nodes by cosine and their cosines, nearest first."""
    unit = torch.from_numpy(unit_rows(vectors))
    n = len(unit)
    k = min(k, n - 1)
    index, cosine = np.empty((n, k), dtype=np.int32), np.empty((n, k), dtype=np.float32)
    for start in range(0, n, chunk):
        scores = unit[start : start + chunk] @ unit.T
        rows = torch.arange(scores.shape[0])
        scores[rows, start + rows] = -float("inf")  # a node is not its own look-alike
        top = torch.topk(scores, k, dim=1)
        index[start : start + chunk], cosine[start : start + chunk] = top.indices.numpy(), top.values.numpy()
    return index, cosine


def relation_adjacency(train: Triples, num_nodes: int, num_relations: int) -> list[sparse.csr_matrix]:
    """For each relation, subjects by objects: 1 where the training edge exists."""
    order = np.argsort(train.rel, kind="stable")
    ptr = np.concatenate([[0], np.cumsum(np.bincount(train.rel, minlength=num_relations))])
    out = []
    for r in range(num_relations):
        of_r = order[ptr[r] : ptr[r + 1]]
        matrix = sparse.csr_matrix((np.ones(len(of_r), dtype=np.float32), (train.src[of_r], train.dst[of_r])), shape=(num_nodes, num_nodes))
        matrix.data[:] = 1.0  # a repeated training edge is still one edge
        out.append(matrix)
    return out


def ranks_from_scores(scores: np.ndarray, filtered: np.ndarray, tie: np.ndarray) -> np.ndarray:
    """Rank of column 0 among the unfiltered columns, ties broken with ``tie`` as ``evaluate._ranks_from_scores`` breaks them."""
    true = scores[:, :1]
    rivals = ~filtered[:, 1:]
    greater = ((scores[:, 1:] > true) & rivals).sum(axis=1)
    ties = ((scores[:, 1:] == true) & rivals).sum(axis=1)
    return 1 + greater + (tie * (ties + 1)).astype(np.int64)


def vector_lookup(train: Triples, queries: dict, neighbours: np.ndarray, cosine: np.ndarray, num_nodes: int, num_relations: int,
                  variants: tuple[tuple[int, float], ...] = LOOKUP_VARIANTS, chunk: int = 20_000) -> np.ndarray:
    """Rank every query by what its node's nearest nodes hold; returns ranks of shape (queries, variants).

    ``queries`` is ``similarity.shard_queries``' output. A variant is
    ``(k, p)``: the ``k`` nearest nodes, each counting ``max(cosine, 0) ** p``.
    A candidate nobody supports scores 0 and ties with the others like it.
    """
    adjacency = relation_adjacency(train, num_nodes, num_relations)
    ranks = np.zeros((len(queries["edge"]), len(variants)), dtype=np.int64)
    group = queries["rel"] * 2 + queries["side"]
    order = np.argsort(group, kind="stable")
    bounds = np.flatnonzero(np.diff(group[order])) + 1
    for members in np.split(order, bounds):
        r, side = int(queries["rel"][members[0]]), int(queries["side"][members[0]])
        # side 0 ranks objects: a look-alike of the subject votes for its own objects. Side 1 is the same with the edge turned round.
        held = adjacency[r] if side == 0 else adjacency[r].T.tocsr()
        for start in range(0, len(members), chunk):
            rows = members[start : start + chunk]
            node = queries["node"][rows]
            wanted = np.arange(len(rows), dtype=np.int64)[:, None] * num_nodes + queries["nodes"][rows].astype(np.int64)
            for v, (k, power) in enumerate(variants):
                k = min(k, neighbours.shape[1])
                weight = np.maximum(cosine[node, :k], 0.0).astype(np.float64) ** power
                votes = sparse.csr_matrix((weight.ravel(), (np.repeat(np.arange(len(rows)), k), neighbours[node, :k].ravel())), shape=(len(rows), num_nodes))
                support = (votes @ held).tocsr()
                support.sort_indices()
                keys = np.repeat(np.arange(len(rows), dtype=np.int64), np.diff(support.indptr)) * num_nodes + support.indices
                # Rounded, so that two candidates with the same supporters tie exactly whatever order their weights were added in.
                scores = np.round(look_up(keys, support.data, wanted), SCORE_DECIMALS)
                ranks[rows, v] = ranks_from_scores(scores, queries["filtered"][rows], queries["tie"][rows])
    return ranks


def rank_file(triples: Triples, queries: dict, ranks: np.ndarray) -> dict:
    """One variant's ranks in the layout ``evaluate --ranks-output`` writes: (triples, 2), object rank first."""
    out = np.zeros((len(triples), 2), dtype=np.float64)
    rivals = np.zeros((len(triples), 2), dtype=np.float64)
    out[queries["edge"], queries["side"]] = ranks
    rivals[queries["edge"], queries["side"]] = (~queries["filtered"][:, 1:]).sum(axis=1)
    return {"src": triples.src, "rel": triples.rel, "dst": triples.dst, "ranks": out, "rivals": rivals}


def all_queries(triples: dict[str, Triples], split: str, num_nodes: int, num_relations: int, seed: int, num_candidates: int) -> dict:
    """Every query of a split with the candidates, filter and tie-breaks ``cleangat.evaluate`` uses with this seed."""
    known = KnownTriples.from_triples(list(triples.values()), num_nodes, num_relations)
    pools = RelationPools.from_train(triples["train"], num_relations)
    return shard_queries(triples[split], pools, known, np.random.default_rng(seed), num_candidates, shard=0, num_shards=1)


def run_lookup(inputs_dir: Path, vectors: np.ndarray, output_dir: Path, split: str = "valid", seed: int = 0, num_candidates: int = DEFAULT_NUM_CANDIDATES,
               variants: tuple[tuple[int, float], ...] | None = None) -> dict:
    """The vector lookup on every edge of a split; writes a rank file per variant and returns each variant's MRR."""
    variants = LOOKUP_VARIANTS if variants is None else variants
    triples, num_nodes, num_relations = load_edges(inputs_dir)
    queries = all_queries(triples, split, num_nodes, num_relations, seed, num_candidates)
    neighbours, cosine = nearest(vectors, max(k for k, _ in variants))
    ranks = vector_lookup(triples["train"], queries, neighbours, cosine, num_nodes, num_relations, variants)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"split": split, "triples": len(triples[split]), "variants": []}
    for v, (k, power) in enumerate(variants):
        saved = rank_file(triples[split], queries, ranks[:, v])
        name = f"k{k}_p{power:g}"
        np.savez_compressed(output_dir / f"{name}.npz", **saved)
        summary["variants"].append({"name": name, "k": k, "power": power, "mrr": float((1.0 / saved["ranks"]).mean()),
                                    "hits_at_1": float((saved["ranks"] <= 1).mean()), "hits_at_10": float((saved["ranks"] <= 10).mean())})
    summary["best"] = max(summary["variants"], key=lambda row: row["mrr"])["name"]
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def overlap_of(matrix: sparse.csr_matrix, degree: np.ndarray, a: np.ndarray, b: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Jaccard overlap of the neighbourhoods of each pair ``(a[i], b[i])``."""
    out = np.zeros(len(a))
    for start in range(0, len(a), chunk):
        left, right = a[start : start + chunk], b[start : start + chunk]
        shared = np.asarray(matrix[left].multiply(matrix[right]).sum(axis=1)).ravel()
        union = degree[left] + degree[right] - shared
        out[start : start + chunk] = np.where(union > 0, shared / np.maximum(union, 1), 0.0)
    return out


def sample_pairs(matrix: sparse.csr_matrix, nodes: np.ndarray, rng: np.random.Generator, per_bin: int, chunk: int = 64) -> dict[str, np.ndarray]:
    """Pairs of nodes spread evenly over tenths of neighbourhood overlap, each with one of ``nodes`` as its first member.

    Nearly every pair of nodes shares nothing, so a uniform sample would say
    nothing about overlap. Up to ``per_bin`` pairs are kept for each tenth,
    chosen at random among every pair that shares at least one edge; pairs
    that share nothing are a further group, drawn at random.
    """
    degree = np.diff(matrix.indptr).astype(np.float64)
    transposed = matrix.T.tocsr()
    kept = {b: [] for b in range(10)}
    priority = {b: [] for b in range(10)}
    for start in range(0, len(nodes), chunk):
        block = nodes[start : start + chunk]
        position, other, overlap = overlaps(matrix, transposed, degree, block, 0.0)
        which = np.minimum((overlap * 10).astype(int), 9)
        draw = rng.random(len(which))
        for b in range(10):
            of_bin = np.flatnonzero(which == b)
            if not len(of_bin):
                continue
            # Keep the per_bin pairs with the smallest random numbers seen so far: a uniform sample of the bin without holding all of it.
            kept[b].append(np.stack([block[position[of_bin]], other[of_bin], overlap[of_bin]], axis=1))
            priority[b].append(draw[of_bin])
            if sum(len(p) for p in priority[b]) > 4 * per_bin:
                rows, numbers = np.concatenate(kept[b]), np.concatenate(priority[b])
                keep = np.argsort(numbers)[:per_bin]
                kept[b], priority[b] = [rows[keep]], [numbers[keep]]
    parts = []
    for b in range(10):
        if kept[b]:
            rows, numbers = np.concatenate(kept[b]), np.concatenate(priority[b])
            parts.append(rows[np.argsort(numbers)[:per_bin]])
    shared = np.concatenate(parts) if parts else np.zeros((0, 3))
    a = rng.choice(nodes, size=per_bin)
    b = rng.integers(0, matrix.shape[0], size=per_bin)
    nothing = overlap_of(matrix, degree, a, b)
    apart = (nothing == 0) & (a != b)
    return {"a": np.concatenate([shared[:, 0].astype(np.int64), a[apart]]), "b": np.concatenate([shared[:, 1].astype(np.int64), b[apart]]),
            "overlap": np.concatenate([shared[:, 2], np.zeros(int(apart.sum()))])}


def cosine_by_overlap(overlap: np.ndarray, cosine: np.ndarray) -> list[dict]:
    """Quartiles of cosine for the pairs that share nothing, and for each tenth of overlap."""
    rows = []
    which = np.where(overlap == 0, -1, np.minimum((overlap * 10).astype(int), 9))
    for b in range(-1, 10):
        values = cosine[which == b]
        row = {"low": 0.0 if b < 0 else float(OVERLAP_BINS[b]), "high": 0.0 if b < 0 else float(OVERLAP_BINS[b + 1]), "pairs": int(len(values))}
        if len(values):
            q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
            row |= {"median": float(median), "q25": float(q25), "q75": float(q75)}
        rows.append(row)
    return rows


def likeness(train: Triples, num_nodes: int, vectors: dict[str, np.ndarray], seed: int = 0, sample: int = 2000, per_bin: int = 5000, k: int = 10, min_degree: int = 5) -> dict:
    """How each set of vectors follows neighbourhood overlap, both ways round.

    ``by_overlap``: cosine for pairs in each tenth of overlap. ``nearest``:
    for each sampled node, the overlap it has with its ``k`` nearest nodes by
    cosine, and, when it has a twin (a node with overlap of at least 0.5),
    whether its closest node by overlap is among those ``k``. Sampled nodes
    have at least ``min_degree`` training edges, the floor the families of
    look-alikes were given, so that a node with one edge and a thousand exact
    copies does not fill the sample.
    """
    from cleangat.lipids import TWIN_OVERLAP, twins
    from cleangat.relation_scores import rank_correlation

    matrix, _ = incidence(train, num_nodes)
    matrix = matrix.astype(np.float32)
    degree = np.diff(matrix.indptr).astype(np.float64)
    rng = np.random.default_rng(seed)
    eligible = np.flatnonzero(degree >= min_degree)
    nodes = np.sort(rng.choice(eligible, size=min(sample, len(eligible)), replace=False))
    pairs = sample_pairs(matrix, nodes, rng, per_bin)
    best = twins(matrix, nodes)
    out = {"sampled_nodes": int(len(nodes)), "min_degree": min_degree, "pairs": int(len(pairs["a"])), "k": k,
           "nodes_with_twin": float((best["best"] >= TWIN_OVERLAP).mean()), "vectors": {}}
    for name, raw in vectors.items():
        unit = unit_rows(raw)
        cosine = (unit[pairs["a"]] * unit[pairs["b"]]).sum(axis=1)
        near = torch.topk(_without_self(torch.from_numpy(unit[nodes]) @ torch.from_numpy(unit).T, nodes), k, dim=1).indices.numpy()
        near_overlap = overlap_of(matrix, degree, np.repeat(nodes, k), near.ravel()).reshape(len(nodes), k)
        twin = best["best"] >= TWIN_OVERLAP
        found = (near == best["partner"][:, None]).any(axis=1)
        # The partner may be one of several nodes with the same overlap; count any of the k that matches the best overlap.
        as_close = (near_overlap >= best["best"][:, None] - 1e-9).any(axis=1)
        out["vectors"][name] = {
            "dim": int(raw.shape[1]),
            "by_overlap": cosine_by_overlap(pairs["overlap"], cosine),
            "rank_correlation": rank_correlation(pairs["overlap"], cosine),
            "nearest": {
                "mean_overlap": float(near_overlap.mean()),
                "share_twin": float((near_overlap >= TWIN_OVERLAP).mean()),
                "share_nothing_shared": float((near_overlap == 0).mean()),
                "closest_by_overlap_found": float((found | as_close)[twin].mean()) if twin.any() else None,
                "mean_overlap_nodes_with_twin": float(near_overlap[twin].mean()) if twin.any() else None,
                "mean_overlap_nodes_without_twin": float(near_overlap[~twin].mean()) if (~twin).any() else None,
                "share_nothing_shared_without_twin": float((near_overlap[~twin] == 0).mean()) if (~twin).any() else None,
            },
        }
    return out


def _without_self(scores: torch.Tensor, nodes: np.ndarray) -> torch.Tensor:
    scores[torch.arange(len(nodes)), torch.from_numpy(nodes)] = -float("inf")
    return scores


def reverse_rivals(queries: dict, train_known: KnownTriples) -> np.ndarray:
    """For each query, how many of its unfiltered candidates have the edge the other way round in training.

    Ranking the object of ``(s, r, ?)``, that is a candidate ``c`` with
    ``(c, r, s)`` in training; ranking the subject of ``(?, r, o)``, a
    candidate ``c`` with ``(o, r, c)``.
    """
    nodes = queries["nodes"][:, 1:].astype(np.int64)
    fixed = np.repeat(queries["node"][:, None], nodes.shape[1], axis=1)
    rel = np.repeat(queries["rel"][:, None], nodes.shape[1], axis=1)
    out = np.zeros(len(nodes), dtype=np.int64)
    for side in (0, 1):
        of_side = queries["side"] == side
        # side 0: the query is (fixed, r, c), so its reverse is (c, r, fixed). side 1: the query is (c, r, fixed), reverse (fixed, r, c).
        src, dst = (nodes[of_side], fixed[of_side]) if side == 0 else (fixed[of_side], nodes[of_side])
        reverse = train_known.contains(src.ravel(), rel[of_side].ravel(), dst.ravel()).reshape(src.shape)
        out[of_side] = (reverse & ~queries["filtered"][of_side, 1:]).sum(axis=1)
    return out


def relation_structure(triples: dict[str, Triples], num_nodes: int, num_relations: int) -> list[dict]:
    """Per relation: how many of its edges also run the other way, and how far its subjects and objects are the same nodes."""
    everything = Triples(*(np.concatenate([getattr(t, name) for t in triples.values()]) for name in ("src", "rel", "dst")))
    known = KnownTriples.from_triples([everything], num_nodes, num_relations)
    both_ways = known.contains(everything.dst, everything.rel, everything.src)
    train = triples["train"]
    rows = []
    for r in range(num_relations):
        of_r = everything.rel == r
        subjects, objects = np.unique(train.src[train.rel == r]), np.unique(train.dst[train.rel == r])
        shared = len(np.intersect1d(subjects, objects, assume_unique=True))
        rows.append({"id": r, "edges": int(of_r.sum()), "both_ways": float(both_ways[of_r].mean()) if of_r.any() else None,
                     "subjects": int(len(subjects)), "objects": int(len(objects)),
                     "pool_overlap": float(shared / (len(subjects) + len(objects) - shared)) if len(subjects) + len(objects) else None})
    return rows


def relations(inputs_dir: Path, ranks: dict[str, Path], split: str = "valid", seed: int = 0, num_candidates: int = DEFAULT_NUM_CANDIDATES) -> dict:
    """Relation structure beside each model's MRR, and the MRR of queries with and without a reverse rival."""
    triples, num_nodes, num_relations = load_edges(inputs_dir)
    names = load_relation_names(inputs_dir)
    held_out = triples[split]
    queries = all_queries(triples, split, num_nodes, num_relations, seed, num_candidates)
    rivals = reverse_rivals(queries, KnownTriples.from_triples([triples["train"]], num_nodes, num_relations))
    has_rival = np.zeros((len(held_out), 2), dtype=bool)
    has_rival[queries["edge"], queries["side"]] = rivals > 0
    loaded = {}
    for name, path in ranks.items():
        saved = load_ranks(path)
        if not (np.array_equal(saved["src"], held_out.src) and np.array_equal(saved["rel"], held_out.rel) and np.array_equal(saved["dst"], held_out.dst)):
            raise ValueError(f"{path} does not rank every {split} edge in the split's order")
        loaded[name] = 1.0 / saved["ranks"]
    mean = lambda values: float(values.mean()) if values.size else None
    counts = np.bincount(held_out.rel, minlength=num_relations)
    rows = []
    for row in relation_structure(triples, num_nodes, num_relations):
        r = row["id"]
        if counts[r] < MIN_RELATION_EDGES:
            continue
        of_r = held_out.rel == r
        rows.append(row | {"name": names[r], "held_out_edges": int(counts[r]), "queries_with_reverse_rival": float(has_rival[of_r].mean()),
                           "mrr": {name: mean(reciprocal[of_r]) for name, reciprocal in loaded.items()},
                           "mrr_with_reverse_rival": {name: mean(reciprocal[of_r][has_rival[of_r]]) for name, reciprocal in loaded.items()},
                           "mrr_without_reverse_rival": {name: mean(reciprocal[of_r][~has_rival[of_r]]) for name, reciprocal in loaded.items()}})
    return {
        "split": split, "held_out_edges": len(held_out), "queries_with_reverse_rival": float(has_rival.mean()),
        "mrr": {name: mean(reciprocal) for name, reciprocal in loaded.items()},
        "mrr_with_reverse_rival": {name: mean(reciprocal[has_rival]) for name, reciprocal in loaded.items()},
        "mrr_without_reverse_rival": {name: mean(reciprocal[~has_rival]) for name, reciprocal in loaded.items()},
        "relations": rows,
    }


def direction_edges(triples: dict[str, Triples], split: str, num_nodes: int, num_relations: int) -> np.ndarray:
    """Held-out edges that can be asked which way they point: turned round, they are a possible edge and not a known one.

    Possible means the subject is among the relation's training objects and
    the object among its training subjects, which is what this project's
    candidates are drawn from.
    """
    train, held_out = triples["train"], triples[split]
    known = KnownTriples.from_triples(list(triples.values()), num_nodes, num_relations)
    as_subject = np.unique(train.rel * num_nodes + train.src)
    as_object = np.unique(train.rel * num_nodes + train.dst)
    possible = np.isin(held_out.rel * num_nodes + held_out.src, as_object) & np.isin(held_out.rel * num_nodes + held_out.dst, as_subject)
    return np.flatnonzero(possible & ~known.contains(held_out.dst, held_out.rel, held_out.src) & (held_out.src != held_out.dst))


@torch.no_grad()
def direction_scores(score: Scorer, edges: Triples, device: torch.device, batch: int = 65_536) -> tuple[np.ndarray, np.ndarray]:
    """Each edge's score as it is and turned round."""
    forward, backward = [], []
    for start in range(0, len(edges), batch):
        src, rel, dst = (torch.as_tensor(a[start : start + batch], device=device) for a in (edges.src, edges.rel, edges.dst))
        forward.append(score(src, rel, dst).float().cpu().numpy())
        backward.append(score(dst, rel, src).float().cpu().numpy())
    empty = np.zeros(0, dtype=np.float32)
    return (np.concatenate(forward), np.concatenate(backward)) if forward else (empty, empty)


def direction(inputs_dir: Path, checkpoints: dict[str, Path], device: torch.device, split: str = "valid") -> dict:
    """For each model, how often a held-out edge is scored above the same edge turned round; a tie counts half."""
    from cleangat.graph_data import load_inputs

    inputs = load_inputs(inputs_dir)
    names = load_relation_names(inputs_dir)
    eligible = direction_edges(inputs.triples, split, inputs.num_nodes, inputs.num_relations)
    edges = inputs.triples[split].take(eligible)
    counts = np.bincount(edges.rel, minlength=inputs.num_relations)
    out = {"split": split, "held_out_edges": len(inputs.triples[split]), "edges_asked": int(len(eligible)), "models": {},
           "relations": [{"id": int(r), "name": names[r], "edges_asked": int(counts[r])} for r in np.flatnonzero(counts >= MIN_RELATION_EDGES)]}
    for name, path in checkpoints.items():
        forward, backward = direction_scores(load_scorer(inputs, path, device)[0], edges, device)
        # A symmetric score turned round is the same sum added in another order, so it differs in the last digits: call that a tie.
        tie = np.isclose(forward, backward, rtol=1e-4, atol=1e-7)
        right = np.where(tie, 0.5, forward > backward)
        out["models"][name] = {"right_way": float(right.mean()) if len(right) else None, "ties": float(tie.mean()) if len(right) else None,
                               "by_relation": {str(row["id"]): float(right[edges.rel == row["id"]].mean()) for row in out["relations"]}}
    return out


def _named(items: list[str], kind: str) -> dict[str, Path]:
    out = {}
    for item in items:
        name, _, path = item.partition("=")
        if not name or not path:
            raise ValueError(f"--{kind} takes NAME=PATH, got {item!r}")
        out[name] = Path(path)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="What a trained DistMult is doing: its vectors as a likeness measure, as a lookup, and what its symmetry costs")
    commands = parser.add_subparsers(dest="command", required=True)

    one = commands.add_parser("vectors", help="one vector per node from a checkpoint")
    one.add_argument("--inputs-dir", type=Path, required=True)
    one.add_argument("--checkpoint", type=Path, required=True)
    one.add_argument("--output", type=Path, required=True)
    one.add_argument("--device", default="cpu")

    one = commands.add_parser("svd", help="vectors from a factorisation of the training neighbourhoods, with no training")
    one.add_argument("--inputs-dir", type=Path, required=True)
    one.add_argument("--dim", type=int, default=256)
    one.add_argument("--output", type=Path, required=True)
    one.add_argument("--seed", type=int, default=0)

    one = commands.add_parser("likeness", help="cosine of vectors against neighbourhood overlap")
    one.add_argument("--inputs-dir", type=Path, required=True)
    one.add_argument("--vectors", nargs="+", required=True, metavar="NAME=PATH")
    one.add_argument("--output", type=Path, required=True)
    one.add_argument("--sample", type=int, default=2000)
    one.add_argument("--per-bin", type=int, default=5000)
    one.add_argument("--seed", type=int, default=0)

    one = commands.add_parser("lookup", help="the similarity lookup with a model's vectors as the measure of likeness")
    one.add_argument("--inputs-dir", type=Path, required=True)
    one.add_argument("--vectors", type=Path, required=True)
    one.add_argument("--output-dir", type=Path, required=True)
    one.add_argument("--split", default="valid", choices=["valid", "test"])
    one.add_argument("--seed", type=int, default=0)
    one.add_argument("--num-candidates", type=int, default=DEFAULT_NUM_CANDIDATES)

    one = commands.add_parser("relations", help="relation structure, reverse rivals and each model's MRR")
    one.add_argument("--inputs-dir", type=Path, required=True)
    one.add_argument("--ranks", nargs="+", required=True, metavar="NAME=PATH")
    one.add_argument("--output", type=Path, required=True)
    one.add_argument("--split", default="valid", choices=["valid", "test"])
    one.add_argument("--seed", type=int, default=0)
    one.add_argument("--num-candidates", type=int, default=DEFAULT_NUM_CANDIDATES)

    one = commands.add_parser("direction", help="is a held-out edge scored above the same edge turned round")
    one.add_argument("--inputs-dir", type=Path, required=True)
    one.add_argument("--checkpoints", nargs="+", required=True, metavar="NAME=PATH")
    one.add_argument("--output", type=Path, required=True)
    one.add_argument("--split", default="valid", choices=["valid", "test"])
    one.add_argument("--device", default="cpu")
    return parser


def main(argv: list[str] | None = None) -> None:
    from cleangat.train import pick_device

    args = build_parser().parse_args(argv)
    if args.command == "vectors":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, checkpoint_vectors(args.inputs_dir, args.checkpoint, pick_device(args.device)))
        return
    if args.command == "svd":
        triples, num_nodes, _ = load_edges(args.inputs_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, svd_vectors(triples["train"], num_nodes, args.dim, args.seed))
        return
    if args.command == "lookup":
        summary = run_lookup(args.inputs_dir, np.load(args.vectors), args.output_dir, args.split, args.seed, args.num_candidates)
        print(json.dumps(summary, indent=1), flush=True)
        return
    if args.command == "likeness":
        triples, num_nodes, _ = load_edges(args.inputs_dir)
        result = likeness(triples["train"], num_nodes, {name: np.load(path) for name, path in _named(args.vectors, "vectors").items()},
                          args.seed, args.sample, args.per_bin)
    elif args.command == "relations":
        result = relations(args.inputs_dir, _named(args.ranks, "ranks"), args.split, args.seed, args.num_candidates)
    else:
        result = direction(args.inputs_dir, _named(args.checkpoints, "checkpoints"), pick_device(args.device), args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("relations", "vectors")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
