"""Do the disconnected top TracIn edges of a prediction join up through one hidden training edge, or point to look-alikes?

For a predicted edge S -r-> O, TracIn's top training edges touch S or touch O,
and rarely form a path from S to O. The explanation tested here: a RotatE
score depends only on the vectors of S, O and r, so to first order only a
training edge that shares S, O or r can get credit. If the model predicts by
likeness, S gets the edge because some S' with "S' r O" is like S, and S' is
like S because they share neighbours x. The chain S - x - S' - O has a middle
edge x - S' that shares nothing with the prediction, so TracIn cannot see it.
If so, the far ends of the top head-side edges (the x) and of the top
tail-side edges (the S') should be joined by one training edge far more often
than chance.

Terms
  - The *head side* of a prediction is its training edges at S; each has a
    *far node*, the end that is not S. The *tail side* likewise at O.
  - For a set A of far nodes at S and B at O, each pair (a, b) is put in the
    first of these that holds: ``same`` (a = b, a two-step path S - a - O),
    ``linked`` (one training edge joins a and b), ``two_step`` (a and b share a
    neighbour other than S and O), else ``none``. Edges are read without
    relation or direction.
  - The *top k* far nodes are the first k distinct far nodes by the best
    TracIn score of any edge to them.
  - Controls, each drawn ``CONTROL_DRAWS`` times: ``random`` (k distinct far
    nodes uniformly), ``relation`` (for each top far node, a far node reached
    by an edge of the same relation and direction), ``degree`` (for each top
    far node, one of the nearest degree, in bins of log2 of degree). A matched
    draw that has nothing left to match takes the nearest available and is
    counted as a mismatch.
  - A *hub* has ``HUB_DEGREE`` or more distinct neighbours. The hub-free
    version removes hubs from the candidates on both sides.
  - *Likeness* of two nodes is the Jaccard overlap of their neighbour sets,
    without relation or direction (the project's twin definition uses
    relation and direction; this one is used so that the saved results, whose
    predicates do not map onto ours, are read the same way).

The direct likeness test (``likeness_test``)
  If the model copies from look-alikes, a top head-side edge (S, q, Y) should
  have Y like O, ideally a stand-in (S, r, Y) with Y a near-twin of O, and a
  top tail-side edge (S', q, O) should have S' like S. Measured against the
  same controls as the joins.

  For DistMult this holds in vector space by construction: the score of
  (S, q, Y) on (S, r, O) is sigmoid(-f_pred) sigmoid(-f_edge) times
  sum(w_r * w_q * O * Y), plus a relation term when q = r. So the test asks
  whether likeness of vectors is likeness in the graph.

RotatE's and DistMult's TracIn, with one checkpoint
  f(h, r, t) = margin - |h * e^{i theta_r} - t|, and the loss of one triple is
  binary cross-entropy on f as a logit: dL/df = -sigmoid(-f) for a true edge
  and sigmoid(f) for a false one. The TracIn score of a training example on
  the prediction is <grad L_prediction, grad L_example> (the learning rate is
  a constant and is left out). Both gradients live on the rows of the head,
  the tail and the relation of their triples, so a training example scores
  nonzero only when one of its triples shares a row with one of the
  prediction's triples. With true edges alone, that means sharing S, O or r.
  Sampled false edges add triples: a training edge's false edge can land on
  S or O, and the prediction's own false edges reach nodes that are neither.
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from cleangat.graph_data import KnownTriples, RelationPools, Triples
from cleangat.lipids import neighbourhood_matrix

HUB_DEGREE = 1_000
KS = (5, 10, 20, 50)
CONTROL_DRAWS = 10
CATEGORIES = ("same", "linked", "two_step", "none")
CONTROLS = ("random", "relation", "degree")
STAND_IN_OVERLAP = 0.5
TREATS_LIKE = ("treats", "treats_or_applied_or_studied_to_treat", "applied_to_treat", "ameliorates_condition", "preventative_for_condition")


# --------------------------------------------------------------------------- the graph, read without relation or direction


def adjacency(src: np.ndarray, dst: np.ndarray, num_nodes: int) -> sparse.csr_matrix:
    """Symmetric 0/1 matrix of which nodes share an edge; no self-loops, parallel edges counted once."""
    keep = src != dst
    a = np.concatenate([src[keep], dst[keep]]).astype(np.int64)
    b = np.concatenate([dst[keep], src[keep]]).astype(np.int64)
    matrix = sparse.csr_matrix((np.ones(len(a), dtype=np.float32), (a, b)), shape=(num_nodes, num_nodes))
    matrix.data[:] = 1.0  # duplicates were summed
    matrix.sort_indices()
    return matrix


def degrees(adj: sparse.csr_matrix) -> np.ndarray:
    return np.diff(adj.indptr)


def join_categories(adj: sparse.csr_matrix, a: np.ndarray, b: np.ndarray, ends: tuple[int, int]) -> np.ndarray:
    """For every pair (a_i, b_j), the index in ``CATEGORIES`` of how they join, as an (len(a), len(b)) array."""
    out = np.full((len(a), len(b)), CATEGORIES.index("none"), dtype=np.int8)
    if not len(a) or not len(b):
        return out
    rows_a, rows_b = adj[a], adj[b]
    common = (rows_a @ rows_b.T).toarray()
    for end in ends:
        common -= np.outer(rows_a[:, end].toarray().ravel(), rows_b[:, end].toarray().ravel())
    linked = rows_a[:, b].toarray() > 0
    out[common > 0] = CATEGORIES.index("two_step")
    out[linked] = CATEGORIES.index("linked")
    out[a[:, None] == b[None, :]] = CATEGORIES.index("same")
    return out


def category_shares(categories: np.ndarray) -> dict[str, float]:
    counts = np.bincount(categories.ravel(), minlength=len(CATEGORIES))
    return {name: float(counts[i] / max(categories.size, 1)) for i, name in enumerate(CATEGORIES)}


# --------------------------------------------------------------------------- picking far nodes


@dataclass(frozen=True)
class Side:
    """The training edges at one end of a prediction, one row per distinct far node, best TracIn score first."""

    far: np.ndarray  # int64 far node
    score: np.ndarray  # best score of an edge to it
    key: np.ndarray  # int64 relation * 2 + direction of that edge (direction 0 when the prediction's node is the subject)


def side(node: int, src: np.ndarray, rel: np.ndarray, dst: np.ndarray, score: np.ndarray, exclude: set[int]) -> Side:
    """The far nodes at ``node`` among the given edges, each with its best-scoring edge; ``exclude`` far nodes are dropped."""
    as_subject, as_object = src == node, dst == node
    far = np.concatenate([dst[as_subject], src[as_object]]).astype(np.int64)
    key = np.concatenate([2 * rel[as_subject], 2 * rel[as_object] + 1]).astype(np.int64)
    best = np.concatenate([score[as_subject], score[as_object]])
    keep = ~np.isin(far, list(exclude | {node}))
    far, key, best = far[keep], key[keep], best[keep]
    order = np.lexsort((far, -best))  # best first, ties by node id so the result is deterministic
    far, key, best = far[order], key[order], best[order]
    _, first = np.unique(far, return_index=True)
    first = np.sort(first)
    return Side(far[first], best[first], key[first])


def without_hubs(s: Side, degree: np.ndarray, hub_degree: int = HUB_DEGREE) -> Side:
    keep = degree[s.far] < hub_degree
    return Side(s.far[keep], s.score[keep], s.key[keep])


def degree_bin(degree: np.ndarray) -> np.ndarray:
    return np.floor(np.log2(np.maximum(degree, 1))).astype(np.int64)


def matched_draw(targets: np.ndarray, candidates: np.ndarray, exact: bool, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """For each target key, the index of a distinct candidate with the same key, or the nearest one; returns the indices and the mismatches.

    ``exact`` keys (relations) only match when equal and are otherwise all equally far; others (degree bins) are numbers.
    """
    free = np.ones(len(candidates), dtype=bool)
    chosen, mismatches = [], 0
    for target in targets:
        distance = (candidates != target).astype(np.int64) if exact else np.abs(candidates - target)
        distance = np.where(free, distance, np.iinfo(np.int64).max)
        best = distance.min()
        pick = rng.choice(np.flatnonzero(distance == best))
        mismatches += int(best > 0)
        free[pick] = False
        chosen.append(pick)
    return np.array(chosen, dtype=np.int64), mismatches


def control_index(kind: str, s: Side, k: int, degree: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Positions in the side of k far nodes of a control kind, drawn from the whole side, and the mismatches of a matched draw."""
    if kind == "random":
        return rng.choice(len(s.far), size=k, replace=False), 0
    if kind == "relation":
        return matched_draw(s.key[:k], s.key, exact=True, rng=rng)
    if kind == "degree":
        bins = degree_bin(degree[s.far])
        return matched_draw(bins[:k], bins, exact=False, rng=rng)
    raise ValueError(f"Unknown control {kind!r}")


def control_far(kind: str, s: Side, k: int, degree: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """k far nodes of a control kind, drawn from the whole side; returns them and the mismatches of a matched draw."""
    picks, bad = control_index(kind, s, k, degree, rng)
    return s.far[picks], bad


def compare_joins(adj: sparse.csr_matrix, head: Side, tail: Side, ends: tuple[int, int], degree: np.ndarray, rng: np.random.Generator,
                  ks: tuple[int, ...] = KS, draws: int = CONTROL_DRAWS, pair_rel: "PairRelations | None" = None) -> dict:
    """For each k with at least 2k far nodes on both sides: category shares of the top k pairs and of each control, averaged over draws.

    With ``pair_rel``, also how many joined pairs have an edge of each relation between them (``relations``), for the top and,
    averaged over draws, for each control.
    """
    out = {}
    for k in ks:
        if len(head.far) < 2 * k or len(tail.far) < 2 * k or not (np.isfinite(head.score[:k]).all() and np.isfinite(tail.score[:k]).all()):
            continue  # too few candidates for a control to differ from the top, or too few scored far nodes to make a top k
        top = join_categories(adj, head.far[:k], tail.far[:k], ends)
        entry = {"top": category_shares(top), "top_pairs": top_pairs(top, head.far[:k], tail.far[:k])}
        if pair_rel is not None:
            entry["relations"] = {"top": joining_relations(pair_rel, top, head.far[:k], tail.far[:k])}
        for kind in CONTROLS:
            shares, mismatches, relations = [], 0, {}
            for _ in range(draws):
                a, bad_a = control_far(kind, head, k, degree, rng)
                b, bad_b = control_far(kind, tail, k, degree, rng)
                cats = join_categories(adj, a, b, ends)
                shares.append(category_shares(cats))
                mismatches += bad_a + bad_b
                if pair_rel is not None:
                    for r, c in joining_relations(pair_rel, cats, a, b).items():
                        relations[r] = relations.get(r, 0.0) + c / draws
            entry[kind] = {name: float(np.mean([s[name] for s in shares])) for name in CATEGORIES}
            entry[kind]["mismatch_share"] = mismatches / (draws * 2 * k)
            if pair_rel is not None:
                entry["relations"][kind] = relations
        out[str(k)] = entry
    return out


@dataclass(frozen=True)
class PairRelations:
    """The relations of the training edges between each unordered node pair: ``keys`` sorted, ``rels`` alongside."""

    keys: np.ndarray
    rels: np.ndarray
    num_nodes: int


def pair_relations(train: Triples, num_nodes: int) -> PairRelations:
    lo, hi = np.minimum(train.src, train.dst).astype(np.int64), np.maximum(train.src, train.dst).astype(np.int64)
    both = np.unique(np.stack([lo * num_nodes + hi, train.rel.astype(np.int64)], axis=1), axis=0)
    return PairRelations(both[:, 0], both[:, 1], num_nodes)


def joining_relations(index: PairRelations, categories: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict[int, int]:
    """For the pairs joined by one edge: how many have an edge of each relation between them (a pair joined by two relations counts for both)."""
    i, j = np.nonzero(categories == CATEGORIES.index("linked"))
    out: dict[int, int] = {}
    if not len(i):
        return out
    x, y = a[i].astype(np.int64), b[j].astype(np.int64)
    keys = np.minimum(x, y) * index.num_nodes + np.maximum(x, y)
    start, stop = np.searchsorted(index.keys, keys, "left"), np.searchsorted(index.keys, keys, "right")
    for lo, hi in zip(start, stop):
        for r in index.rels[lo:hi].tolist():
            out[r] = out.get(r, 0) + 1
    return out


def top_pairs(categories: np.ndarray, a: np.ndarray, b: np.ndarray) -> list[list[int]]:
    """The joined pairs among the top far nodes: [a, b, rank of a, rank of b, category] with ranks from 0."""
    i, j = np.nonzero(categories <= CATEGORIES.index("linked"))
    return [[int(a[x]), int(b[y]), int(x), int(y), int(categories[x, y])] for x, y in zip(i, j)]


# --------------------------------------------------------------------------- likeness


def jaccard(adj: sparse.csr_matrix, node: int, others: np.ndarray) -> np.ndarray:
    """Neighbour-set overlap of ``node`` with each of ``others``."""
    common = (adj[others] @ adj[node].T).toarray().ravel()
    degree = degrees(adj).astype(np.float64)
    union = degree[others] + degree[node] - common
    return np.where(union > 0, common / np.maximum(union, 1), 0.0)


def likeness_percentile(adj: sparse.csr_matrix, reference: int, s: Side, k: int) -> float | None:
    """Mean percentile (0 to 1, ties at the middle) of the top k far nodes' likeness to ``reference`` among all far nodes of the side; 0.5 is chance."""
    if len(s.far) < 2 * k or not np.isfinite(s.score[:k]).all():
        return None
    overlap = jaccard(adj, reference, s.far)
    below = (overlap[:k, None] > overlap[None, :]).sum(axis=1)
    ties = (overlap[:k, None] == overlap[None, :]).sum(axis=1) - 1
    return float(np.mean((below + 0.5 * ties) / (len(overlap) - 1)))


def likeness_means(adj: sparse.csr_matrix, reference: int, s: Side, k: int) -> dict | None:
    if len(s.far) < 2 * k or not np.isfinite(s.score[:k]).all():
        return None
    overlap = jaccard(adj, reference, s.far)
    return {"top": float(overlap[:k].mean()), "all": float(overlap.mean())}


def likeness_test(adj: sparse.csr_matrix, typed: sparse.csr_matrix, reference: int, s: Side, k: int, stand_in_key: int, degree: np.ndarray,
                  rng: np.random.Generator, draws: int = CONTROL_DRAWS) -> dict | None:
    """Is each top far node like the node at the other end, the one it could stand in for? The top k against each control.

    For a set of far nodes: their mean neighbour-set overlap with ``reference`` (``neighbours``); their mean overlap of (relation,
    direction, neighbour) sets, the project's look-alike measure (``typed``); the share reached by the prediction's own relation in
    the prediction's direction, ``stand_in_key`` (``same_relation``); and the share that are stand-ins, meaning that and a typed
    overlap of at least ``STAND_IN_OVERLAP`` (``stand_in``). The relation-matched control matches ``same_relation`` by construction.
    """
    if len(s.far) < 2 * k or not np.isfinite(s.score[:k]).all():
        return None
    plain, kinds = jaccard(adj, reference, s.far), jaccard(typed, reference, s.far)
    same = s.key == stand_in_key
    stand = same & (kinds >= STAND_IN_OVERLAP)

    def measures(index: np.ndarray) -> dict[str, float]:
        return {"neighbours": float(plain[index].mean()), "typed": float(kinds[index].mean()), "same_relation": float(same[index].mean()),
                "stand_in": float(stand[index].mean())}

    out = {"top": measures(np.arange(k))}
    for kind in CONTROLS:
        drawn = [measures(control_index(kind, s, k, degree, rng)[0]) for _ in range(draws)]
        out[kind] = {name: float(np.mean([d[name] for d in drawn])) for name in drawn[0]}
    return out


# --------------------------------------------------------------------------- RotatE's and DistMult's TracIn


@dataclass(frozen=True)
class KGE:
    """The vectors of a RotatE or DistMult checkpoint, as float64."""

    kind: str  # "rotate" or "distmult"
    re: np.ndarray  # (N, d) node vectors; RotatE's real parts
    im: np.ndarray | None  # (N, d) RotatE's imaginary parts; None for DistMult
    theta: np.ndarray  # (R, d) relation vectors; RotatE's angles
    margin: float  # RotatE only


def load_kge_vectors(checkpoint: Path) -> KGE:
    import torch

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    kind = saved["model_config"]["model"]
    state = saved["model_state"]
    if kind == "rotate":
        return KGE(kind, state["node_emb.weight"].double().numpy(), state["node_emb_im.weight"].double().numpy(), state["rel_emb.weight"].double().numpy(),
                   float(saved["model_config"]["margin"]))
    if kind == "distmult":
        return KGE(kind, state["node_emb.weight"].double().numpy(), None, state["rel_emb.weight"].double().numpy(), 0.0)
    raise ValueError(f"{checkpoint} is a {kind} checkpoint; only RotatE and DistMult are handled")


def score_grads(model: KGE, h: np.ndarray, r: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The score f of each triple and its gradient with respect to the head's, the tail's and the relation's rows.

    DistMult: f = sum(h * w_r * t). RotatE: f = margin - |h * e^{i theta_r} - t|.
    """
    if model.kind == "distmult":
        hv, w, tv = model.re[h], model.theta[r], model.re[t]
        return (hv * w * tv).sum(axis=1), {"h_re": w * tv, "t_re": hv * w, "theta": hv * tv}
    cos, sin = np.cos(model.theta[r]), np.sin(model.theta[r])
    hr, hi, tr, ti = model.re[h], model.im[h], model.re[t], model.im[t]
    d_re = hr * cos - hi * sin - tr
    d_im = hr * sin + hi * cos - ti
    norm = np.sqrt((d_re**2 + d_im**2).sum(axis=1, keepdims=True))
    norm = np.maximum(norm, 1e-12)
    u_re, u_im = d_re / norm, d_im / norm
    grads = {  # of f = margin - |d|, so minus the gradient of |d|
        "h_re": -(u_re * cos + u_im * sin),
        "h_im": -(-u_re * sin + u_im * cos),
        "t_re": u_re,
        "t_im": u_im,
        "theta": -(u_re * (-hr * sin - hi * cos) + u_im * (hr * cos - hi * sin)),
    }
    return model.margin - norm.ravel(), grads


def loss_slope(f: np.ndarray, true: np.ndarray) -> np.ndarray:
    """dL/df of binary cross-entropy with f as the logit: -sigmoid(-f) for a true edge, sigmoid(f) for a false one."""
    return np.where(true, -1.0 / (1.0 + np.exp(f)), 1.0 / (1.0 + np.exp(-f)))


@dataclass(frozen=True)
class SparseGrad:
    """A loss gradient over the model's rows: the nodes it touches (with RotatE's imaginary parts, else None), the relations it touches."""

    nodes: np.ndarray
    re: np.ndarray
    im: np.ndarray | None
    rels: np.ndarray
    theta: np.ndarray


def loss_gradient(model: KGE, h: np.ndarray, r: np.ndarray, t: np.ndarray, true: np.ndarray) -> SparseGrad:
    """The gradient of the summed loss of the given triples."""
    f, g = score_grads(model, h, r, t)
    slope = loss_slope(f, true)[:, None]
    nodes, inverse = np.unique(np.concatenate([h, t]), return_inverse=True)
    d = model.re.shape[1]
    re = np.zeros((len(nodes), d))
    np.add.at(re, inverse, np.concatenate([slope * g["h_re"], slope * g["t_re"]]))
    im = None
    if model.im is not None:
        im = np.zeros((len(nodes), d))
        np.add.at(im, inverse, np.concatenate([slope * g["h_im"], slope * g["t_im"]]))
    rels, rinv = np.unique(r, return_inverse=True)
    theta = np.zeros((len(rels), d))
    np.add.at(theta, rinv, slope * g["theta"])
    return SparseGrad(nodes, re, im, rels, theta)


def tracin_scores(model: KGE, prediction: SparseGrad, h: np.ndarray, r: np.ndarray, t: np.ndarray, true: np.ndarray, owner: np.ndarray,
                  num_examples: int, chunk: int = 200_000) -> np.ndarray:
    """<grad L_prediction, grad L_example> for each training example, whose triples are (h, r, t, true) and belong to ``owner``.

    Only triples that share a row with the prediction's gradient are scored; the rest contribute exactly zero.
    """
    num_nodes, num_relations = model.re.shape[0], model.theta.shape[0]
    node_at = np.full(num_nodes, -1, dtype=np.int64)
    node_at[prediction.nodes] = np.arange(len(prediction.nodes))
    rel_at = np.full(num_relations, -1, dtype=np.int64)
    rel_at[prediction.rels] = np.arange(len(prediction.rels))
    scores = np.zeros(num_examples)
    for start in range(0, len(h), chunk):
        sl = slice(start, start + chunk)
        hh, rr, tt, tr, ow = h[sl], r[sl], t[sl], true[sl], owner[sl]
        hit = np.flatnonzero((node_at[hh] >= 0) | (node_at[tt] >= 0) | (rel_at[rr] >= 0))
        if not len(hit):
            continue
        hh, rr, tt, tr, ow = hh[hit], rr[hit], tt[hit], tr[hit], ow[hit]
        f, g = score_grads(model, hh, rr, tt)
        total = np.zeros(len(hit))
        for node, part in ((hh, "h"), (tt, "t")):
            at = node_at[node]
            m = at >= 0
            total[m] += (g[f"{part}_re"][m] * prediction.re[at[m]]).sum(axis=1)
            if prediction.im is not None:
                total[m] += (g[f"{part}_im"][m] * prediction.im[at[m]]).sum(axis=1)
        at = rel_at[rr]
        m = at >= 0
        total[m] += (g["theta"][m] * prediction.theta[at[m]]).sum(axis=1)
        np.add.at(scores, ow, loss_slope(f, tr) * total)
    return scores


def examples_with_negatives(train: Triples, negatives: Triples, usable: np.ndarray, num_negatives: int) -> tuple[np.ndarray, ...]:
    """Each training edge and its sampled false edges as one example: (h, r, t, true, owner). A false edge that is really true is left out, as in training."""
    n = len(train)
    owner_neg = np.repeat(np.arange(n), num_negatives)[usable]
    h = np.concatenate([train.src, negatives.src[usable]])
    r = np.concatenate([train.rel, negatives.rel[usable]])
    t = np.concatenate([train.dst, negatives.dst[usable]])
    true = np.concatenate([np.ones(n, dtype=bool), np.zeros(int(usable.sum()), dtype=bool)])
    return h, r, t, true, np.concatenate([np.arange(n), owner_neg])


# --------------------------------------------------------------------------- unrelated edges


def edge_kinds(src: np.ndarray, rel: np.ndarray, dst: np.ndarray, s: int, o: int, r: int) -> np.ndarray:
    """Per edge: 0 touches S, 1 touches O (and not S), 2 shares only the relation, 3 shares nothing."""
    at_s = (src == s) | (dst == s)
    at_o = (src == o) | (dst == o)
    return np.select([at_s, at_o, rel == r], [0, 1, 2], default=3)


def middle_edges(src: np.ndarray, dst: np.ndarray, adj: sparse.csr_matrix, s: int, o: int) -> np.ndarray:
    """Edges with one end a neighbour of S and the other a neighbour of O (neither end S or O): the possible hidden middles of S - x - y - O."""
    near_s = np.zeros(adj.shape[0], dtype=bool)
    near_s[adj[s].indices] = True
    near_o = np.zeros(adj.shape[0], dtype=bool)
    near_o[adj[o].indices] = True
    ends = np.isin(src, [s, o]) | np.isin(dst, [s, o])
    return ~ends & ((near_s[src] & near_o[dst]) | (near_o[src] & near_s[dst]))


def auc(positive: np.ndarray, negative: np.ndarray) -> float | None:
    """Chance that a random positive outscores a random negative, ties counted half."""
    if not len(positive) or not len(negative):
        return None
    values = np.concatenate([positive, negative])
    order = values.argsort(kind="mergesort")
    ranks = np.empty(len(values))
    sorted_values = values[order]
    _, first, counts = np.unique(sorted_values, return_index=True, return_counts=True)
    mid = first + (counts - 1) / 2.0
    ranks[order] = np.repeat(mid, counts)
    return float((ranks[: len(positive)].sum() - len(positive) * (len(positive) - 1) / 2) / (len(positive) * len(negative)))


# --------------------------------------------------------------------------- one prediction, read with any edge scores


def read_prediction(adj: sparse.csr_matrix, typed: sparse.csr_matrix, degree: np.ndarray, s: int, r: int, o: int, src: np.ndarray, rel: np.ndarray,
                    dst: np.ndarray, score: np.ndarray, rng: np.random.Generator, ks: tuple[int, ...] = KS, draws: int = CONTROL_DRAWS,
                    pair_rel: PairRelations | None = None) -> dict:
    """Joins and likeness for one prediction whose scored edges at S and O are given; with and without hubs.

    ``typed`` is the (relation, direction, neighbour) matrix of ``lipids.neighbourhood_matrix`` over the same graph.
    """
    head, tail = side(s, src, rel, dst, score, {o}), side(o, src, rel, dst, score, {s})
    out = {"s": int(s), "o": int(o), "head_far": len(head.far), "tail_far": len(tail.far)}
    for name, (h, t) in {"all": (head, tail), "no_hubs": (without_hubs(head, degree), without_hubs(tail, degree))}.items():
        out[name] = {
            "joins": compare_joins(adj, h, t, (s, o), degree, rng, ks, draws, pair_rel),
            "likeness": {str(k): {"tail_to_s": likeness_percentile(adj, s, t, k), "head_to_o": likeness_percentile(adj, o, h, k),
                                  "tail_to_s_means": likeness_means(adj, s, t, k), "head_to_o_means": likeness_means(adj, o, h, k)} for k in ks},
            # a stand-in for O is reached from S by (S, r, O'): key 2r; one for S reaches O by (S', r, O): key 2r + 1
            "likeness_test": {str(k): {"head_to_o": likeness_test(adj, typed, o, h, k, 2 * r, degree, rng, draws),
                                       "tail_to_s": likeness_test(adj, typed, s, t, k, 2 * r + 1, degree, rng, draws)} for k in ks},
            "head_far": len(h.far), "tail_far": len(t.far),
        }
    return out


# --------------------------------------------------------------------------- held-out edges, on our RotatE


def choose_predictions(ranks_file: Path, relation_names: list[str], degree: np.ndarray, count_treats: int, count_other: int, rng: np.random.Generator,
                       max_rank: int = 10, min_degree: int = 20, count_any: int = 0) -> Triples:
    """Held-out edges the model ranks in the top ``max_rank`` from both ends, whose nodes have ``min_degree`` neighbours.

    Treats-like ones, then others, then ``count_any`` drawn from all that qualify whatever their relation (they may repeat an edge drawn before).
    """
    with np.load(ranks_file) as z:
        src, rel, dst, ranks = z["src"], z["rel"], z["dst"], z["ranks"]
    good = (ranks.max(axis=1) <= max_rank) & (degree[src] >= min_degree) & (degree[dst] >= min_degree)
    treats = np.isin(rel, [relation_names.index(n) for n in TREATS_LIKE if n in relation_names])
    picks = []
    for pool, count in ((np.flatnonzero(good & treats), count_treats), (np.flatnonzero(good & ~treats), count_other), (np.flatnonzero(good), count_any)):
        if len(pool) < count:
            raise ValueError(f"Only {len(pool)} held-out edges qualify where {count} were asked for")
        picks.append(rng.choice(pool, size=count, replace=False))
    chosen = np.concatenate(picks)
    return Triples(src[chosen].astype(np.int64), rel[chosen].astype(np.int64), dst[chosen].astype(np.int64))


def full_tracin(model: KGE, prediction: tuple[int, int, int], train: Triples, examples: tuple[np.ndarray, ...], test_negatives: Triples,
                adj: sparse.csr_matrix) -> dict:
    """TracIn over every training edge in three versions, and how the edges sharing nothing with the prediction score in each."""
    s, r, o = prediction
    one = np.array([s]), np.array([r]), np.array([o])
    plain = loss_gradient(model, *one, np.array([True]))
    with_false = loss_gradient(model, np.concatenate([one[0], test_negatives.src]), np.concatenate([one[1], test_negatives.rel]),
                               np.concatenate([one[2], test_negatives.dst]), np.r_[True, np.zeros(len(test_negatives), dtype=bool)])
    n = len(train)
    alone = (train.src, train.rel, train.dst, np.ones(n, dtype=bool), np.arange(n))
    versions = {
        "true_edges_only": tracin_scores(model, plain, *alone, n),
        "false_edges_in_training_loss": tracin_scores(model, plain, *examples, n),
        "false_edges_in_both_losses": tracin_scores(model, with_false, *examples, n),
    }
    kinds = edge_kinds(train.src, train.rel, train.dst, s, o, r)
    middle = middle_edges(train.src, train.dst, adj, s, o)
    out = {"negative_nodes": sorted({int(x) for x in np.concatenate([test_negatives.src, test_negatives.dst])} - {s, o})}
    for name, scores in versions.items():
        entry = {}
        for k, label in enumerate(("head", "tail", "relation_only", "unrelated")):
            values = scores[kinds == k]
            entry[label] = {"edges": int(len(values)), "nonzero": int((values != 0).sum()), "max": float(values.max()) if len(values) else None,
                            "max_abs": float(np.abs(values).max()) if len(values) else None}
        unrelated = kinds == 3
        entry["middle"] = {"edges": int((middle & unrelated).sum()), "nonzero": int((scores[middle & unrelated] != 0).sum()),
                           "auc_vs_other_unrelated": auc(scores[middle & unrelated], scores[~middle & unrelated])}
        order = np.argsort(-scores)[:1000]
        entry["top1000_kinds"] = np.bincount(kinds[order], minlength=4).tolist()
        entry["top1000_middle"] = int(middle[order].sum())
        out[name] = entry
    return out


def heldout(inputs_dir: Path, checkpoint: Path, ranks_file: Path, output: Path, count_treats: int, count_other: int, full_count: int, seed: int,
            num_negatives: int = 4, min_degree: int = 20, max_rank: int = 10, count_any: int = 0) -> dict:
    from cleangat.features import load_relation_names
    from cleangat.graph_data import load_inputs
    from cleangat.train import sample_negatives

    started = time.time()
    rng = np.random.default_rng(seed)
    inputs = load_inputs(inputs_dir)
    train, n = inputs.triples["train"], inputs.num_nodes
    relation_names = load_relation_names(inputs_dir)
    adj = adjacency(train.src, train.dst, n)
    typed = neighbourhood_matrix(train, n, inputs.num_relations)[0]
    degree = degrees(adj)
    predictions = choose_predictions(ranks_file, relation_names, degree, count_treats, count_other, rng, max_rank, min_degree, count_any)
    pair_rel = pair_relations(train, n)
    model = load_kge_vectors(checkpoint)
    print(f"loaded ({time.time() - started:.0f}s)", flush=True)

    known = KnownTriples.from_triples(list(inputs.triples.values()), n, inputs.num_relations)
    pools = RelationPools.from_train(train, inputs.num_relations)
    examples = None
    if full_count:
        negatives, unusable = sample_negatives(train, pools, known, num_negatives, rng)
        examples = examples_with_negatives(train, negatives, ~unusable, num_negatives)
        print(f"negatives sampled ({time.time() - started:.0f}s)", flush=True)

    result = {"checkpoint": str(checkpoint), "model": model.kind, "seed": seed, "max_rank": max_rank, "min_degree": min_degree, "hub_degree": HUB_DEGREE, "hubs": int((degree >= HUB_DEGREE).sum()), "ks": list(KS),
              "control_draws": CONTROL_DRAWS, "relation_names": relation_names, "predictions": [], "full": []}
    for i in range(len(predictions)):
        s, r, o = int(predictions.src[i]), int(predictions.rel[i]), int(predictions.dst[i])
        at = np.flatnonzero((train.src == s) | (train.dst == s) | (train.src == o) | (train.dst == o))
        grad = loss_gradient(model, np.array([s]), np.array([r]), np.array([o]), np.array([True]))
        scores = tracin_scores(model, grad, train.src[at], train.rel[at], train.dst[at], np.ones(len(at), dtype=bool), np.arange(len(at)), len(at))
        entry = read_prediction(adj, typed, degree, s, r, o, train.src[at], train.rel[at], train.dst[at], scores, rng, pair_rel=pair_rel)
        entry["rel"] = r
        entry["treats_like"] = relation_names[r] in TREATS_LIKE
        result["predictions"].append(entry)
        if i < full_count:
            test_neg, _ = sample_negatives(Triples(np.array([s]), np.array([r]), np.array([o])), pools, known, num_negatives, rng)
            full = full_tracin(model, (s, r, o), train, examples, test_neg, adj)
            full["prediction"] = [s, r, o]
            result["full"].append(full)
        print(f"{i + 1}/{len(predictions)} {relation_names[r]} ({time.time() - started:.0f}s)", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result) + "\n")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Do the top TracIn edges at the two ends of a prediction join through one hidden edge? (our RotatE)")
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ranks", type=Path, required=True, help="the checkpoint's test ranks (.npz from cleangat.evaluate --ranks-output)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--treats", type=int, default=60, help="held-out treats-like edges")
    parser.add_argument("--other", type=int, default=60, help="held-out edges of other relations")
    parser.add_argument("--any", type=int, default=0, help="held-out edges of any relation, drawn without regard to relation")
    parser.add_argument("--full", type=int, default=10, help="how many of them get TracIn over every training edge, with and without false edges")
    parser.add_argument("--min-degree", type=int, default=20, help="neighbours each end of a chosen edge must have in training")
    parser.add_argument("--max-rank", type=int, default=10, help="a chosen edge is ranked this high or better from both ends")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    heldout(args.inputs_dir, args.checkpoint, args.ranks, args.output, args.treats, args.other, args.full, args.seed,
            min_degree=args.min_degree, max_rank=args.max_rank, count_any=args.any)


if __name__ == "__main__":
    main()
