"""Rules read from DistMult's relation weights, rules found by counting, and both as link predictors.

A two-step rule is ``x -a- z -b- y  implies  x -r-> y``: ``a`` and ``b`` are
relations each walked forwards or backwards, ``r`` is always forwards (the
other way round is the same rule read from ``y``). A one-step rule is
``x -a- y implies x -r-> y``. This is not ``cleangat.rules``, which is the
language labellers wrote explanations of units in.

Signed relations are numbered as in ``similarity.entry_codes``: ``2 * r`` is
``r`` walked from subject to object and ``2 * r + 1`` from object to subject,
so ``sid ^ 1`` turns a step round.

Counting (``count``, ``merge``) is exact, not sampled, and reads training
edges only for the paths. For every (a, b, r):

  - ``body``: node pairs (x, y), x != y, joined by at least one a-b path, where
    x is a subject of ``r`` somewhere in training and y an object. Those are
    the pairs the ranking protocol could ask about.
  - ``train``: how many of them have the edge ``r`` in training. ``train /
    body`` is the rule's confidence, and is all that choosing rules reads.
  - ``reach``, ``valid``, ``test``: for judging a rule on held-out edges, the
    same body and hits when x and y need only be a subject and an object of
    ``r`` in some split. A node whose one ``r`` edge is held out is no subject
    of ``r`` in training, so ``body`` leaves out the very pair to be predicted.
  - ``expected``: how many would have ``r`` in training if only popularity
    mattered: the sum over the pairs of (r-edges at x) * (r-edges at y) /
    (r-edges). A path often ends at a hub, and hubs have every relation; a rule
    is informative when its confidence is above ``expected / body``.

DistMult's proposal is ``closeness``: how near the product of two relations'
weights is to a third's. DistMult is symmetric, so a proposal carries no
directions and every way of walking the two steps shares its closeness.

``predict`` ranks every held-out edge by the rules that reach each candidate,
alone and added to DistMult's score, against the candidates and ties of
``cleangat.evaluate``.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse

from cleangat.graph_data import KnownTriples, RelationPools, Triples, load_excluded, triples_without_nodes
from cleangat.similarity import DEFAULT_NUM_CANDIDATES, incidence, load_edges, pack, shard_queries

COUNTS = ("body", "expected", "reach", "train", "valid", "test")
MIN_RELATION_EDGES = 100  # a relation with fewer training edges is in no rule: its weights and its counts are both noise
MIN_SUPPORT = 20  # training edges a rule must explain
UNSEEN = 5  # added to the body when a rule's confidence is used as a weight, so a rule seen a few times does not outrank one seen often
SAME_FACT = 0.5  # two relations joined by a one-step rule at least this confident record much the same fact
SET_SIZES = (5, 20, 100)  # rules kept per head relation
AGGREGATIONS = ("max", "noisy_or", "paths", "fitted")
MIXES = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)  # weight of the rules' score when added to DistMult's; at the top, DistMult only breaks ties
FIT_EDGES = 2000  # training edges per relation that the "fitted" weights are learned from
FIT_NEGATIVES = 5  # false edges per side for each of them
FIT_PENALTY = 1.0
SCORE_DECIMALS = 6


# ---------------------------------------------------------------- counting


def without_loops(triples: Triples) -> Triples:
    return triples.take(np.flatnonzero(triples.src != triples.dst))


def relation_degrees(train: Triples, num_nodes: int, num_relations: int) -> tuple[np.ndarray, np.ndarray]:
    """(N, R) counts of each node's training edges as subject and as object of each relation."""
    count = lambda node: np.bincount(node * num_relations + train.rel, minlength=num_nodes * num_relations).reshape(num_nodes, num_relations).astype(np.int32)
    return count(train.src), count(train.dst)


def two_step(steps: sparse.csr_matrix, sid: np.ndarray, neighbour: np.ndarray, nodes: np.ndarray, num_signed: int):
    """All two-step walks from each of ``nodes``.

    ``steps`` is ``similarity.incidence`` of the training edges. Returns a
    matrix of path counts with one row per (position in ``nodes``, first step)
    that exists and one column per (second step, end node), and the position
    and first step of each row, sorted.
    """
    first = steps[nodes].tocoo()
    row_code, row = np.unique(first.row.astype(np.int64) * num_signed + sid[first.col], return_inverse=True)
    walks = sparse.csr_matrix((np.ones(len(row), dtype=np.int32), (row, neighbour[first.col])), shape=(len(row_code), steps.shape[0])) @ steps
    return walks, row_code // num_signed, row_code % num_signed


def walk_work(steps: sparse.csr_matrix, neighbour: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """How many two-step walks start at each of ``nodes``."""
    return np.asarray(steps[nodes] @ np.diff(steps.indptr)[neighbour].astype(np.float64)).ravel()


def count_shard(triples: dict[str, Triples], num_nodes: int, num_relations: int, shard: int = 0, num_shards: int = 1, budget: float = 3e7) -> dict[str, np.ndarray]:
    """The ``COUNTS`` of every (a, b, r) over the pairs whose x falls in the shard; ``budget`` bounds memory, not results."""
    signed, size = 2 * num_relations, 4 * num_relations**3
    parts = {name: without_loops(t) for name, t in triples.items()}
    steps, codes = incidence(parts["train"], num_nodes)
    sid, neighbour = codes // num_nodes, codes % num_nodes
    as_subject, as_object = relation_degrees(parts["train"], num_nodes, num_relations)
    subject_ever, object_ever = (sum(d) > 0 for d in zip(*(relation_degrees(t, num_nodes, num_relations) for t in parts.values())))
    edges = np.maximum(np.bincount(parts["train"].rel, minlength=num_relations), 1)
    out = {name: np.zeros(size) for name in COUNTS}

    # every edge of every split, by ordered pair, to ask which relations a walked pair has
    mine = {name: t.take(np.flatnonzero(t.src % num_shards == shard)) for name, t in parts.items()}
    pair = np.concatenate([t.src * num_nodes + t.dst for t in mine.values()])
    order = np.argsort(pair, kind="stable")
    pair = pair[order]
    head = np.concatenate([t.rel for t in mine.values()])[order]
    split = np.repeat(np.arange(len(mine)), [len(t) for t in mine.values()])[order]
    split_names = list(mine)

    nodes = np.flatnonzero((np.arange(num_nodes) % num_shards == shard) & subject_ever.any(axis=1))
    for lo, hi in pack(walk_work(steps, neighbour, nodes), budget):
        chunk = nodes[lo:hi]
        walks, position, first = two_step(steps, sid, neighbour, chunk, signed)
        x = chunk[position]
        entry_row = np.repeat(np.arange(walks.shape[0]), np.diff(walks.indptr))
        end = neighbour[walks.indices]
        reached = end != x[entry_row]
        walks.data = reached.astype(np.float64)

        # body and expected: sum the walked pairs over x for each (first step, head), then over y for each second step
        row, r = np.nonzero(subject_ever[x])
        by_head = lambda weight: (sparse.csr_matrix((weight.astype(np.float64), (first[row] * num_relations + r, row)), shape=(signed * num_relations, len(x))) @ walks).tocoo()
        for name, summed, weigh in (("body", by_head(as_subject[x[row], r] > 0), lambda y, r: as_object[y, r] > 0),
                                    ("expected", by_head(as_subject[x[row], r]), lambda y, r: as_object[y, r] / edges[r]),
                                    ("reach", by_head(np.ones(len(row))), lambda y, r: object_ever[y, r])):
            a, r_of = np.divmod(summed.row.astype(np.int64), num_relations)
            y, b = neighbour[summed.col], sid[summed.col]
            out[name] += np.bincount((a * signed + b) * num_relations + r_of, weights=summed.data * weigh(y, r_of), minlength=size)

        # the edges the walked pairs have
        walked = x[entry_row] * num_nodes + end
        start = np.searchsorted(pair, walked[reached], side="left")
        number = np.searchsorted(pair, walked[reached], side="right") - start
        found = np.flatnonzero(number)
        at = np.repeat(start[found] - np.r_[0, np.cumsum(number[found])[:-1]], number[found]) + np.arange(number[found].sum())
        entry = np.repeat(np.flatnonzero(reached)[found], number[found])
        r_of, which = head[at], split[at]
        key = (first[entry_row[entry]] * signed + sid[walks.indices[entry]]) * num_relations + r_of
        for i, name in enumerate(split_names):
            out[name] += np.bincount(key[which == i], minlength=size)
    return out


def sparse_counts(counts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Only the (a, b, r) with a body, as ``key`` and one array per count."""
    key = np.flatnonzero(counts["body"])
    return {"key": key} | {name: counts[name][key] for name in COUNTS}


def merge_counts(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    key, at = np.unique(np.concatenate([p["key"] for p in parts]), return_inverse=True)
    return {"key": key} | {name: np.bincount(at, weights=np.concatenate([p[name] for p in parts]), minlength=len(key)) for name in COUNTS}


def one_step_counts(triples: dict[str, Triples], num_nodes: int, num_relations: int, chunk: int = 200_000) -> dict[str, np.ndarray]:
    """``COUNTS`` for rules x -a- y implies x -r-> y, with ``key = a * R + r``.

    A held-out pair can only be read against edges of its own split: ROBOKOP
    holds out node pairs whole, so a held-out pair has no training edge. So
    ``body`` and ``train`` are over training pairs, and ``body_valid`` and
    ``body_test`` are the pairs that have ``a`` in that split.
    """
    parts = {name: without_loops(t) for name, t in triples.items()}
    as_subject, as_object = relation_degrees(parts["train"], num_nodes, num_relations)
    edges = np.maximum(np.bincount(parts["train"].rel, minlength=num_relations), 1)
    out = {}
    for name, t in parts.items():
        ends = np.concatenate([t.src * num_nodes + t.dst, t.dst * num_nodes + t.src])
        pairs, row = np.unique(ends, return_inverse=True)
        held = sparse.csr_matrix((np.ones(len(ends)), (row, np.concatenate([2 * t.rel, 2 * t.rel + 1]))), shape=(len(pairs), 2 * num_relations))
        held.data[:] = 1
        out[name] = np.asarray((held.T @ held).todense())[:, ::2].ravel()
        body, expected = np.zeros((2, 2 * num_relations, num_relations))
        for start in range(0, len(pairs), chunk):  # a row of relations per pair is too much memory for every pair at once
            x, y = np.divmod(pairs[start : start + chunk], num_nodes)
            relations = held[start : start + chunk].T
            body += relations @ ((as_subject[x] > 0) & (as_object[y] > 0)).astype(np.float64)
            expected += relations @ (as_subject[x].astype(np.float64) * as_object[y] / edges)
        out["body" if name == "train" else f"body_{name}"] = body.ravel()
        if name == "train":
            out["expected"] = expected.ravel()
    return {"key": np.arange(2 * num_relations**2)} | out


# ---------------------------------------------------------------- proposals


def closeness(weights: np.ndarray, measure: str = "cosine", node_square: np.ndarray | None = None) -> np.ndarray:
    """(R, R, R): how near ``w_a * w_b`` is to ``w_r``, higher is nearer.

    ``cosine`` ignores length, which our training leaves free: node vectors
    are not normalised, so the length of a composition means nothing.
    ``euclidean`` is Yang et al.'s distance, negated. ``node_square`` weights
    each position by the mean square of the node vectors there, which is what
    the middle node contributes on average.
    """
    composed = weights[:, None, :] * weights[None, :, :]
    if node_square is not None:
        composed = composed * node_square
    if measure == "cosine":
        unit = lambda w: w / np.linalg.norm(w, axis=-1, keepdims=True)
        return unit(composed) @ unit(weights).T
    if measure == "euclidean":
        squared = (composed**2).sum(-1)[..., None] - 2 * composed @ weights.T + (weights**2).sum(-1)
        return -np.sqrt(np.maximum(squared, 0))
    raise ValueError(f"Unknown measure {measure!r}")


def one_step_closeness(weights: np.ndarray) -> np.ndarray:
    """(R, R) cosine between relations' weights."""
    unit = weights / np.linalg.norm(weights, axis=-1, keepdims=True)
    return unit @ unit.T


def type_possible(train: Triples, node_type: np.ndarray, num_relations: int) -> np.ndarray:
    """(2R, 2R, R): whether node types allow x -a- z -b- y together with x -r-> y, by the type pairs each relation joins in training."""
    num_types = int(node_type.max()) + 1
    joins = np.zeros((2 * num_relations, num_types, num_types), dtype=bool)
    joins[2 * train.rel, node_type[train.src], node_type[train.dst]] = True
    joins[1::2] = joins[::2].transpose(0, 2, 1)
    out = np.zeros((2 * num_relations, 2 * num_relations, num_relations), dtype=bool)
    heads = joins[::2].reshape(num_relations, -1).astype(np.float32)
    for a in range(2 * num_relations):
        ends = (joins[a].astype(np.float32)[None] @ joins.astype(np.float32)) > 0
        out[a] = (ends.reshape(2 * num_relations, -1).astype(np.float32) @ heads.T) > 0
    return out


def pack_key(a: np.ndarray, b: np.ndarray, r: np.ndarray, num_relations: int) -> np.ndarray:
    return (a * 2 * num_relations + b) * num_relations + r


def unpack(key: np.ndarray, num_relations: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The first step, second step and head of each rule key."""
    body, r = np.divmod(key, num_relations)
    return *np.divmod(body, 2 * num_relations), r


def rule_table(counts: dict[str, np.ndarray], num_relations: int, relation_edges: np.ndarray, min_support: int = MIN_SUPPORT) -> dict[str, np.ndarray]:
    """The two-step rules worth ranking, as parallel arrays with their confidence and lift over popularity."""
    a, b, r = unpack(counts["key"], num_relations)
    big = relation_edges >= MIN_RELATION_EDGES
    keep = (counts["train"] >= min_support) & big[r] & big[a // 2] & big[b // 2]
    table = {"a": a, "b": b, "r": r} | {name: counts[name] for name in COUNTS}
    table = {name: value[keep] for name, value in table.items()}
    return table | rates(table, relation_edges)


def rates(table: dict[str, np.ndarray], relation_edges: np.ndarray, held_out_edges: np.ndarray | None = None, askable: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Confidence and lift over popularity on training edges, and what the rule predicts beyond them.

    ``held_out_edges`` are valid plus test edges per relation and ``askable``
    the pairs of one of its subjects with one of its objects, over all splits.
    ``held_out_precision`` is the share of the rule's new pairs that are
    held-out edges, and ``held_out_lift`` divides it by the same share for a
    random askable pair that is not a training edge.
    """
    out = {"confidence": table["train"] / table["body"], "lift": table["train"] / np.maximum(table["expected"], 1e-12)}
    if held_out_edges is not None:
        r = table["r"]
        new = table["reach"] - table["train"]
        precision = (table["valid"] + table["test"]) / np.maximum(new, 1)
        out |= {"new_pairs": new, "held_out_precision": precision, "held_out_lift": precision / (held_out_edges[r] / (askable[r] - relation_edges[r]))}
    return out


def top_rules(table: dict[str, np.ndarray], score: np.ndarray, per_head: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The ``per_head`` best rules of every head relation by ``score``, ties in random order, and their place (0 is best)."""
    order = np.lexsort((rng.random(len(score)), -score, table["r"]))
    r = table["r"][order]
    place = np.arange(len(r)) - np.searchsorted(r, r)
    return order[place < per_head], place[place < per_head]


def same_fact(counts: dict[str, np.ndarray], num_relations: int) -> np.ndarray:
    """(R, R) whether two relations record much the same fact: one implies the other, in some direction, on at least ``SAME_FACT`` of its pairs."""
    confidence = np.where(counts["one_train"] >= MIN_SUPPORT, counts["one_train"] / np.maximum(counts["one_body"], 1), 0)
    implies = confidence.reshape(num_relations, 2, num_relations).max(axis=1) >= SAME_FACT
    return implies | implies.T | np.eye(num_relations, dtype=bool)


# The sets ranked together in one run. "main" compares the methods; "controls" asks whether one shuffle was unlucky, and
# whether what rules add is still copying: "new" has only rules whose body does not hold the head's own fact, "repeats" only those that do.
SET_NAMES = {"main": ("counting", "counting_lift", "distmult", "shuffled"), "controls": ("shuffled_1", "shuffled_2", "shuffled_3", "shuffled_4", "new", "repeats")}


def rule_sets(table: dict[str, np.ndarray], weights: np.ndarray, kind: str = "main", same: np.ndarray | None = None, seed: int = 0,
              per_head: int = max(SET_SIZES)) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The rules each method puts first for every head relation.

    Every method chooses from the same table and its rules are weighted alike,
    by counted confidence, so the sets differ only in which rules are chosen.
    ``shuffled`` gives each relation another relation's trained weights.
    ``new`` and ``repeats`` are chosen by lift, and need ``same_fact``.
    """
    rng = np.random.default_rng([seed, 1] if kind == "controls" else seed)
    big = np.unique(np.concatenate([table["a"] // 2, table["b"] // 2, table["r"]]))
    near = lambda w: closeness(w)[table["a"] // 2, table["b"] // 2, table["r"]]

    def shuffled():
        out = weights.copy()
        out[big] = weights[rng.permutation(big)]
        return near(out)

    if kind == "main":
        by_shuffle = shuffled()
        chosen_by = {"counting": table["train"] / (table["body"] + UNSEEN), "counting_lift": table["lift"], "distmult": near(weights), "shuffled": by_shuffle}
        return {name: top_rules(table, score, per_head, rng) for name, score in chosen_by.items()}
    out = {name: top_rules(table, shuffled(), per_head, rng) for name in SET_NAMES["controls"][:4]}
    repeats = same[table["a"] // 2, table["r"]] | same[table["b"] // 2, table["r"]]
    for name, wanted in (("new", ~repeats), ("repeats", repeats)):
        rows, place = top_rules(table, np.where(wanted, table["lift"], -1.0), per_head, rng)
        out[name] = rows[wanted[rows]], place[wanted[rows]]
    return out


# ---------------------------------------------------------------- rules as a predictor


def configurations(set_names: list[str]) -> list[tuple[str, int, str]]:
    return [(name, size, how) for name in set_names for size in SET_SIZES for how in AGGREGATIONS]


def head_rules(table: dict[str, np.ndarray], sets: dict[str, tuple[np.ndarray, np.ndarray]], num_relations: int) -> dict[int, dict]:
    """For every head relation: the rules any set holds, where each is found from either end, and each set's weights at each size."""
    out = {}
    confidence = table["train"] / (table["body"] + UNSEEN)
    for r in np.unique(table["r"]):
        members = {name: (rows[table["r"][rows] == r], place[table["r"][rows] == r]) for name, (rows, place) in sets.items()}
        union = np.unique(np.concatenate([rows for rows, _ in members.values()]))
        a, b = table["a"][union], table["b"][union]
        lookup = np.full((2, 2 * num_relations, 2 * num_relations), -1, dtype=np.int32)
        lookup[0, a, b] = np.arange(len(union))  # from the subject: a then b
        lookup[1, b ^ 1, a ^ 1] = np.arange(len(union))  # from the object: the same path walked back
        weight = np.zeros((len(sets) * len(SET_SIZES), len(union)))
        for i, (rows, place) in enumerate(members.values()):
            for j, size in enumerate(SET_SIZES):
                kept = rows[place < size]
                weight[i * len(SET_SIZES) + j, np.searchsorted(union, kept)] = confidence[kept]
        out[int(r)] = {"a": a, "b": b, "lookup": lookup, "weight": weight}
    return out


def pair_paths(steps_by_sid: dict[int, sparse.csr_matrix], a: np.ndarray, b: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(pairs, rules) number of a-b paths from each x to its y, for rules ``a``, ``b``."""
    out = np.zeros((len(x), len(a)), dtype=np.float32)
    first = {s: steps_by_sid[s][x] for s in np.unique(a)}
    last = {s: steps_by_sid[s ^ 1][y] for s in np.unique(b)}  # the middle nodes from which step b ends at y
    for k in range(len(a)):
        out[:, k] = np.asarray(first[a[k]].multiply(last[b[k]]).sum(axis=1)).ravel()
    return out


def fit_logistic(features: np.ndarray, label: np.ndarray, penalty: float = FIT_PENALTY) -> np.ndarray:
    """Weights of a logistic regression with an unpenalised intercept, which is dropped: only the order of candidates matters."""
    from scipy.optimize import minimize

    features = np.column_stack([features, np.ones(len(features))]).astype(np.float64)

    def loss(w):
        logit = features @ w
        error = 1 / (1 + np.exp(-logit)) - label
        return np.logaddexp(0, logit).sum() - logit @ label + penalty / 2 * (w[:-1] ** 2).sum(), features.T @ error + penalty * np.r_[w[:-1], 0]

    found = minimize(loss, np.zeros(features.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 1000})
    if not found.success:
        raise RuntimeError(f"The logistic fit did not converge: {found.message}")
    return found.x[:-1]


def fit_rules(triples: dict[str, Triples], num_nodes: int, num_relations: int, rules: dict[int, dict], relations: list[int], seed: int = 0,
              edges: int = FIT_EDGES, negatives: int = FIT_NEGATIVES) -> dict[int, np.ndarray]:
    """For each relation, weights shaped like ``rules[r]["weight"]`` learned from training edges against false ones.

    The false edges are drawn as the ranking draws its candidates, so what is
    learned is what tells a true edge from an equally popular false one. A
    draw that is a training edge is left out; held-out edges are not looked
    at. No path uses the edge itself, since the middle node is a third node.
    """
    train = without_loops(triples["train"])
    pools = RelationPools.from_train(triples["train"], num_relations)
    known = KnownTriples.from_triples([triples["train"]], num_nodes, num_relations)
    order = np.argsort(train.rel, kind="stable")
    ptr = np.searchsorted(train.rel[order], np.arange(num_relations + 1))
    one = lambda row, col: sparse.csr_matrix((np.ones(len(row), dtype=np.float32), (row, col)), shape=(num_nodes, num_nodes))
    out = {}
    for r in relations:
        rng = np.random.default_rng([seed, r])
        rows = order[ptr[r] : ptr[r + 1]]
        true = train.take(rng.choice(rows, size=min(edges, len(rows)), replace=False))
        x, y, rel = (np.tile(v, negatives) for v in (true.src, true.dst, true.rel))
        false_x = np.concatenate([x, pools.draw(rel, np.zeros(len(rel), dtype=int), rng)])
        false_y = np.concatenate([pools.draw(rel, np.ones(len(rel), dtype=int), rng), y])
        keep = ~known.contains(false_x, np.full(len(false_x), r), false_y) & (false_x != false_y)
        x, y = np.r_[true.src, false_x[keep]], np.r_[true.dst, false_y[keep]]
        a, b = rules[r]["a"], rules[r]["b"]
        steps = {}
        for relation in np.unique(np.r_[a, b] // 2):
            of = order[ptr[relation] : ptr[relation + 1]]
            steps[2 * relation], steps[2 * relation + 1] = one(train.src[of], train.dst[of]), one(train.dst[of], train.src[of])
        features = np.log1p(pair_paths(steps, a, b, x, y))
        label = np.r_[np.ones(len(true)), np.zeros(int(keep.sum()))]
        weight = np.zeros_like(rules[r]["weight"])
        for i, member in enumerate(rules[r]["weight"] > 0):
            weight[i, member] = fit_logistic(features[:, member], label)
        out[r] = weight
    return out


def aggregate(paths: np.ndarray, weight: np.ndarray, fitted: np.ndarray) -> np.ndarray:
    """(sets, len(AGGREGATIONS), candidates) scores from path counts (candidates, rules) and rule weights (sets, rules).

    ``max`` is the best rule's confidence, ties going to ``noisy_or``, which
    treats rules as independent chances. ``paths`` sums confidence times
    log(1 + number of paths), so many middle nodes count for more than one.
    ``fitted`` is the same sum with the weights of ``fit_rules``.
    """
    fires = paths > 0
    noisy = -np.log1p(-weight) @ fires.T.astype(np.float64)
    best = np.stack([(fires * w).max(axis=1) for w in weight])
    many = np.log1p(paths).T
    return np.stack([best + 1e-4 * noisy / (1 + noisy), noisy, weight @ many, fitted @ many], axis=1).round(SCORE_DECIMALS)


def ranks(scores: np.ndarray, filtered: np.ndarray, tie: float) -> np.ndarray:
    """Rank of candidate 0 under each row of ``scores``, with ``evaluate``'s filter and tie-breaking."""
    rivals = scores[:, 1:][:, ~filtered[1:]]
    # evaluate counts a filtered candidate as minus infinity, so it neither beats nor ties
    greater, ties = (rivals > scores[:, :1]).sum(axis=1), (rivals == scores[:, :1]).sum(axis=1)
    return 1 + greater + (tie * (ties + 1)).astype(np.int64)


def predict_shard(triples: dict[str, Triples], num_nodes: int, num_relations: int, split: str, rules: dict[int, dict], num_sets: int, vectors: np.ndarray, weights: np.ndarray,
                  shard: int = 0, num_shards: int = 1, num_candidates: int = DEFAULT_NUM_CANDIDATES, seed: int = 0, budget: float = 3e7) -> dict[str, np.ndarray]:
    """Ranks of the shard's held-out edges by DistMult, by each configuration of rules, and by DistMult plus each at every weight in ``MIXES``.

    ``rules`` is ``head_rules`` with each relation's ``fitted`` weights added. ``rank`` is (queries, 1 + configurations * (1
    + len(MIXES))): DistMult, then the rules alone, then each mix in turn.
    ``reached`` says whether any rule of any set reaches the true node.
    """
    known = KnownTriples.from_triples(list(triples.values()), num_nodes, num_relations)
    pools = RelationPools.from_train(triples["train"], num_relations)
    queries = shard_queries(triples[split], pools, known, np.random.default_rng(seed), num_candidates, shard, num_shards)
    steps, codes = incidence(without_loops(triples["train"]), num_nodes)
    sid, neighbour = codes // num_nodes, codes % num_nodes
    num_configurations = num_sets * len(SET_SIZES) * len(AGGREGATIONS)
    rank = np.zeros((len(queries["edge"]), 1 + num_configurations * (1 + len(MIXES))), dtype=np.int16)
    reached = np.zeros(len(rank), dtype=bool)

    order = np.lexsort((queries["side"], queries["rel"], queries["node"]))
    nodes = np.unique(queries["node"])
    first_query = np.searchsorted(queries["node"][order], np.append(nodes, num_nodes))
    for lo, hi in pack(walk_work(steps, neighbour, nodes), budget):
        walks, position, first = two_step(steps, sid, neighbour, nodes[lo:hi], 2 * num_relations)
        entry_first = np.repeat(first, np.diff(walks.indptr))
        row_ptr = walks.indptr[np.searchsorted(position, np.arange(hi - lo + 1))]
        for i in range(hi - lo):
            entries = slice(row_ptr[i], row_ptr[i + 1])
            of_node = order[first_query[lo + i] : first_query[lo + i + 1]]
            kinds = queries["rel"][of_node] * 2 + queries["side"][of_node]
            for kind in np.unique(kinds):
                r, side = divmod(int(kind), 2)
                if r in rules:
                    rule = rules[r]["lookup"][side][entry_first[entries], sid[walks.indices[entries]]]
                    use = np.flatnonzero(rule >= 0)
                    ends = neighbour[walks.indices[entries][use]]
                    by_end = sparse.csr_matrix((walks.data[entries][use].astype(np.float64), (ends, rule[use])), shape=(num_nodes, rules[r]["weight"].shape[1]))
                for q in of_node[kinds == kind]:
                    candidates = queries["nodes"][q]
                    model = ((vectors[queries["node"][q]] * weights[r]) * vectors[candidates]).sum(axis=1).astype(np.float64)
                    if r in rules:
                        paths = by_end[candidates].toarray()
                        reached[q] = paths[0].any()
                        by_rules = aggregate(paths, rules[r]["weight"], rules[r]["fitted"]).reshape(num_configurations, -1)
                    else:  # a relation too small to have rules: every candidate ties
                        by_rules = np.zeros((num_configurations, len(candidates)))
                    scores = np.concatenate([model[None], by_rules] + [model + mix * by_rules for mix in MIXES])
                    rank[q] = ranks(scores, queries["filtered"][q], queries["tie"][q])
    return {"edge": queries["edge"], "side": queries["side"], "rank": rank, "reached": reached}


def merge_ranks(parts: list[dict[str, np.ndarray]], num_edges: int) -> dict[str, np.ndarray]:
    """Shards put back in edge order: ``rank`` is (edges, 2 sides, scores); every edge must be there from both sides."""
    out = {"rank": np.zeros((num_edges, 2, parts[0]["rank"].shape[1]), dtype=np.int16), "reached": np.zeros((num_edges, 2), dtype=bool)}
    for part in parts:
        for name in out:
            out[name][part["edge"], part["side"]] = part[name]
    if (out["rank"] == 0).any():
        raise ValueError(f"{int((out['rank'][:, :, 0] == 0).sum())} queries were not ranked")
    return out


def load_relation_weights(checkpoint: Path) -> tuple[np.ndarray, np.ndarray]:
    """A DistMult checkpoint's node vectors and relation weights."""
    import torch

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved.get("kind") != "kge" or saved["model_config"]["model"] != "distmult":
        raise ValueError(f"{checkpoint} is not a DistMult checkpoint")
    return saved["model_state"]["node_emb.weight"].numpy(), saved["model_state"]["rel_emb.weight"].numpy()


# ---------------------------------------------------------------- commands


def shard_paths(folder: Path, num_shards: int) -> list[Path]:
    paths = [folder / f"shard_{i:03d}.npz" for i in range(num_shards)]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{folder} lacks {missing}")
    return paths


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as saved:
        return {name: saved[name] for name in saved.files}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Mine two-step rules by counting and from DistMult's relation weights, and rank held-out edges with them")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("count", "merge", "fit", "predict", "merge-ranks"):
        sub = commands.add_parser(name)
        sub.add_argument("--inputs-dir", type=Path, required=True)
        sub.add_argument("--shards-dir", type=Path, required=True)
        sub.add_argument("--num-shards", type=int, default=1)
        if name in ("count", "fit", "predict"):
            sub.add_argument("--shard", type=int, default=0)
        if name in ("count", "merge"):
            sub.add_argument("--exclude-nodes", type=Path, default=None, help="a .npy of node indices to leave out with their edges, e.g. all but one of each near-duplicate family")
        if name in ("predict", "merge-ranks"):
            sub.add_argument("--split", required=True, choices=["valid", "test"])
        if name == "predict":
            sub.add_argument("--fitted-dir", type=Path, required=True, help="the shards fit wrote")
            sub.add_argument("--fitted-shards", type=int, default=1)
        if name in ("fit", "predict"):
            sub.add_argument("--sets", default="main", choices=sorted(SET_NAMES))
            sub.add_argument("--counts", type=Path, required=True)
            sub.add_argument("--checkpoint-of", type=Path, required=True, help="a DistMult run directory")
        if name in ("merge", "merge-ranks"):
            sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    started = time.time()
    triples, num_nodes, num_relations = load_edges(args.inputs_dir)
    if getattr(args, "exclude_nodes", None) is not None:
        triples = triples_without_nodes(triples, load_excluded(args.exclude_nodes, num_nodes), num_nodes, num_relations)
    if args.command == "count":
        args.shards_dir.mkdir(parents=True, exist_ok=True)
        np.savez(args.shards_dir / f"shard_{args.shard:03d}.npz", **sparse_counts(count_shard(triples, num_nodes, num_relations, args.shard, args.num_shards)))
    elif args.command == "merge":
        merged = merge_counts([load_arrays(p) for p in shard_paths(args.shards_dir, args.num_shards)])
        one = {f"one_{name}": value for name, value in one_step_counts(triples, num_nodes, num_relations).items()}
        edges = {f"edges_{name}": np.bincount(t.rel, minlength=num_relations) for name, t in triples.items()}
        rel = np.concatenate([t.rel for t in triples.values()])
        ends = {"subjects": np.concatenate([t.src for t in triples.values()]), "objects": np.concatenate([t.dst for t in triples.values()])}
        distinct = {name: np.bincount(np.unique(node * num_relations + rel) % num_relations, minlength=num_relations) for name, node in ends.items()}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, **merged, **one, **edges, **distinct)
        print(json.dumps({"rules_with_a_body": len(merged["key"]), "with_support": int((merged["train"] >= MIN_SUPPORT).sum())}))
    elif args.command in ("fit", "predict"):
        from cleangat.evaluate import best_checkpoint

        counts = load_arrays(args.counts)
        vectors, weights = load_relation_weights(best_checkpoint(args.checkpoint_of))
        table = rule_table(counts, num_relations, counts["edges_train"], MIN_SUPPORT)
        sets = rule_sets(table, weights, args.sets, same_fact(counts, num_relations))
        rules = head_rules(table, sets, num_relations)
        if args.command == "fit":
            fitted = fit_rules(triples, num_nodes, num_relations, rules, sorted(rules)[args.shard :: args.num_shards])
            out = {str(r): weight for r, weight in fitted.items()}
        else:
            for path in shard_paths(args.fitted_dir, args.fitted_shards):
                for r, weight in load_arrays(path).items():
                    rules[int(r)]["fitted"] = weight
            out = predict_shard(triples, num_nodes, num_relations, args.split, rules, len(sets), vectors, weights, args.shard, args.num_shards)
        args.shards_dir.mkdir(parents=True, exist_ok=True)
        np.savez(args.shards_dir / f"shard_{args.shard:03d}.npz", **out)
    else:
        split = triples[args.split]
        merged = merge_ranks([load_arrays(p) for p in shard_paths(args.shards_dir, args.num_shards)], len(split))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, src=split.src, rel=split.rel, dst=split.dst, **merged)
    print(f"{args.command}: {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
