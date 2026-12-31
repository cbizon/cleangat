"""The numbers and figures of docs/pilot/distmult-rules.md, from what ``cleangat.path_rules`` wrote.

``overlap`` and ``scores`` run where the rank files are (Hatteras). ``overlap``
finds the best stand-in overlap of a uniform sample of a split's edges, the
sample ``graph_lookalikes`` draws, in shards because it is a Python loop.
``scores`` reads every configuration's ranks against it and writes a small
JSON. ``quality`` compares the methods' choices of rules and ``figures`` draws.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat import path_rules
from cleangat.features import NodeTable, load_node_table, load_relation_names
from cleangat.graph_data import KnownTriples, Triples
from cleangat.graph_lookalikes import load_triples, similarity_ranks
from cleangat.lipids import TWIN_OVERLAP, edge_twins, neighbourhood_matrix
from cleangat.no_twins import by_overlap
from cleangat.synthesis import BLUE, GREY, GRID, INK, MUTED, ORANGE, PURPLE, _save, _style, _title, midpoints

SAMPLE = 30_000
SHUFFLES = 20
GOOD_CONFIDENCE = 0.1  # "good" for a proposal made without looking at the graph
PER_HEAD = (1, 2, 3, 5, 10, 20, 50)
PROPOSED = (10, 30, 100, 300, 1000, 3000)
# What a rule must pass to be listed: more often right than popularity and random pairs explain, and not a family of near-duplicates
PAPER_KEPT = 3900 / 60020  # Yang et al. keep this share of possible two-step rules by closeness, then rank them by counted confidence
PREDICTIONS = (1_000, 3_000, 10_000, 30_000, 100_000)
LISTED = {"train": 100, "lift": 5.0, "held_out_lift": 5.0, "kept_when_collapsed": 0.5}


def sampled_edges(num_edges: int, sample: int = SAMPLE, seed: int = 0) -> np.ndarray:
    """The uniform sample ``graph_lookalikes.held_out_sample`` draws first, sorted."""
    return np.sort(np.random.default_rng(seed).choice(num_edges, size=min(sample, num_edges), replace=False))


def overlap_shard(inputs_dir: Path, split: str, shard: int, num_shards: int, sample: int = SAMPLE) -> dict[str, np.ndarray]:
    triples = load_triples(inputs_dir)
    train = triples["train"]
    num_nodes = np.load(inputs_dir / "node_categories.npy", mmap_mode="r").shape[0]
    num_relations = int(max(t.rel.max() for t in triples.values())) + 1
    edge = sampled_edges(len(triples[split]), sample)[shard::num_shards]
    matrix, _ = neighbourhood_matrix(train, num_nodes, num_relations)
    found = edge_twins(matrix, KnownTriples.from_triples([train], num_nodes, num_relations), triples[split].take(edge))
    return {"edge": edge, "overlap": found["best"]}


def summarise(reciprocal: np.ndarray, overlap: np.ndarray, sample: np.ndarray, base: np.ndarray) -> dict:
    """One predictor: MRR over every edge, and on the sample by best stand-in overlap. ``reciprocal`` is per edge, the mean of its two sides.

    ``gain`` is the mean difference from ``base`` (DistMult) on the same edges
    with its standard error over edges.
    """
    gain = lambda change: [float(change.mean()), float(change.std() / np.sqrt(len(change)))] if len(change) else None
    of_sample = reciprocal[sample]
    twin, nothing = overlap >= TWIN_OVERLAP, overlap == 0
    mean = lambda values: float(values.mean()) if len(values) else None
    return {"mrr": float(reciprocal.mean()), "sample_mrr": mean(of_sample), "with_twin": mean(of_sample[twin]), "no_twin": mean(of_sample[~twin]),
            "no_stand_in": mean(of_sample[nothing]), "by_overlap": by_overlap(overlap, of_sample),
            "gain": gain(reciprocal - base), "gain_no_twin": gain((reciprocal - base)[sample][~twin]), "gain_no_stand_in": gain((reciprocal - base)[sample][nothing])}


def score_table(ranked: dict[str, np.ndarray], sample: np.ndarray, overlap: np.ndarray, others: dict[str, np.ndarray], sets: str = "main") -> dict:
    """Every column of a ``path_rules`` rank file, and ``others`` (ranks (edges, 2) by name), summarised.

    Keys are ``distmult``, ``<set>/<size>/<aggregation>`` for rules alone and
    ``<set>/<size>/<aggregation>+<mix>`` for rules added to DistMult.
    """
    names = ["/".join(map(str, c)) for c in path_rules.configurations(list(path_rules.SET_NAMES[sets]))]
    columns = ["distmult"] + names + [f"{name}+{mix}" for mix in path_rules.MIXES for name in names]
    if ranked["rank"].shape[2] != len(columns):
        raise ValueError(f"The rank file has {ranked['rank'].shape[2]} scores, expected {len(columns)}")
    base = (1.0 / ranked["rank"][:, :, 0]).mean(axis=1)
    out = {name: summarise((1.0 / ranked["rank"][:, :, i]).mean(axis=1), overlap, sample, base) for i, name in enumerate(columns)}
    for name in names:  # which relations the gain on edges with no twin comes from, for the mix that is best there
        best = max((f"{name}+{mix}" for mix in path_rules.MIXES), key=lambda mixed: out[mixed]["no_twin"])
        change = ((1.0 / ranked["rank"][:, :, columns.index(best)]).mean(axis=1) - base)[sample]
        without = overlap < TWIN_OVERLAP
        out[best]["no_twin_by_relation"] = {str(r): [int((without & (ranked["rel"][sample] == r)).sum()), float(change[without & (ranked["rel"][sample] == r)].mean())]
                                            for r in np.unique(ranked["rel"][sample][without])}
    out |= {name: summarise((1.0 / rank).mean(axis=1), overlap, sample, base) for name, rank in others.items()}
    reached = ranked["reached"]
    twin = overlap >= TWIN_OVERLAP
    return {"scores": out, "edges": len(reached), "sample": len(sample), "no_twin_edges": int((~twin).sum()), "no_stand_in_edges": int((overlap == 0).sum()),
            "reached": {"all": float(reached.mean()), "no_twin": float(reached[sample][~twin].mean()), "no_stand_in": float(reached[sample][overlap == 0].mean()) if (overlap == 0).any() else None}}


# ---------------------------------------------------------------- how good the chosen rules are


def auc(score: np.ndarray, good: np.ndarray) -> float:
    """Chance that a random good item scores above a random other one; ties count half."""
    from scipy.stats import rankdata

    number = int(good.sum())
    if number in (0, len(good)):
        raise ValueError("AUC needs both good and other items")
    return float((rankdata(score)[good].sum() - number * (number + 1) / 2) / (number * (len(good) - number)))


def head_auc(table: dict[str, np.ndarray], score: np.ndarray, quality: np.ndarray, min_rules: int = 30) -> float:
    """Mean over head relations of the AUC of ``score`` for the relation's best tenth of rules by ``quality``."""
    out = []
    for r in np.unique(table["r"]):
        of_head = table["r"] == r
        good = quality[of_head] >= np.quantile(quality[of_head], 0.9)
        if of_head.sum() >= min_rules and not good.all():
            out.append(auc(score[of_head], good))
    return float(np.mean(out))


def explained(table: dict[str, np.ndarray]) -> np.ndarray:
    """How much of a relation a rule accounts for: training edges it reaches times the log of its lift over popularity."""
    return table["train"] * np.log(np.maximum(table["lift"], 1))


def beyond_confidence(table: dict[str, np.ndarray], score: np.ndarray, confidence: np.ndarray, min_rules: int = 50) -> dict:
    """Partial rank correlation of ``score`` with held-out precision given counted confidence, averaged over heads: what a score knows that counting does not."""
    from scipy.stats import rankdata

    values = []
    for r in np.unique(table["r"]):
        rows = np.flatnonzero(table["r"] == r)
        columns = [v[rows] for v in (score, table["held_out_precision"], confidence)]
        if len(rows) >= min_rules and all(len(np.unique(c)) > 1 for c in columns):
            c = np.corrcoef([rankdata(v) for v in columns])
            values.append((c[0, 1] - c[0, 2] * c[1, 2]) / np.sqrt((1 - c[0, 2] ** 2) * (1 - c[1, 2] ** 2)))
    return {"heads": len(values), "mean": float(np.mean(values)), "error": float(np.std(values) / np.sqrt(len(values)))} if values else {"heads": 0}


def shuffles(weights: np.ndarray, big: np.ndarray, number: int = SHUFFLES, seed: int = 0):
    """``weights`` with the rows of ``big`` permuted among themselves, ``number`` times."""
    rng = np.random.default_rng(seed)
    for _ in range(number):
        out = weights.copy()
        out[big] = weights[rng.permutation(big)]
        yield out


def full_table(counts: dict[str, np.ndarray], num_relations: int) -> dict[str, np.ndarray]:
    """Every supported rule with its rates, and the held-out share of a random askable pair as ``random_precision``."""
    held_out = counts["edges_valid"] + counts["edges_test"]
    askable = counts["subjects"].astype(np.float64) * counts["objects"]
    table = path_rules.rule_table(counts, num_relations, counts["edges_train"])
    table |= path_rules.rates(table, counts["edges_train"], held_out, askable)
    return table | {"random_precision": (held_out / np.maximum(askable - counts["edges_train"], 1))[table["r"]]}


def spread(values: list[float]) -> dict:
    return {"mean": float(np.mean(values)), "low": float(np.min(values)), "high": float(np.max(values))}


def prune_then_count(table: dict[str, np.ndarray], score: np.ndarray, kept: float = PAPER_KEPT) -> list[float]:
    """Yang et al.'s recipe: keep the closest rules, rank them by confidence, and give the held-out precision of the first ``PREDICTIONS`` new pairs.

    A rule whose body is the head relation is left out, as in the paper. A
    pair two rules predict is counted twice. The last rule needed to reach a
    number of predictions counts in proportion.
    """
    usable = np.flatnonzero((table["a"] // 2 != table["r"]) & (table["b"] // 2 != table["r"]))
    pool = usable[np.argsort(-score[usable], kind="stable")[: max(1, round(kept * len(usable)))]]
    pool = pool[np.argsort(-table["confidence"][pool], kind="stable")]
    new, hits = (np.r_[0, np.cumsum(v[pool])] for v in (table["new_pairs"], table["valid"] + table["test"]))
    return [float(np.interp(n, new, hits) / min(n, new[-1])) for n in PREDICTIONS]


def quality(counts: dict[str, np.ndarray], weights: np.ndarray, node_square: np.ndarray) -> dict:
    """How far DistMult's closeness, shuffled closeness and counting find the good rules of one graph."""
    num_relations = len(weights)
    edges = counts["edges_train"]
    big = np.flatnonzero(edges >= path_rules.MIN_RELATION_EDGES)
    table = full_table(counts, num_relations)
    of_rule = lambda near: near[table["a"] // 2, table["b"] // 2, table["r"]]
    weighted = table["train"] / (table["body"] + path_rules.UNSEEN)
    measures = {"confidence": weighted, "lift": table["lift"], "held_out_precision": table["held_out_precision"], "explained": explained(table)}
    shuffled = list(shuffles(weights, big))
    out = {"rules": len(weighted), "heads": len(np.unique(table["r"])), "relations_used": len(big)}

    # one step: every ordered pair of different relations, either way round
    a, r = np.divmod(np.arange(2 * num_relations**2), num_relations)
    pairs = np.isin(a // 2, big) & np.isin(r, big) & (a // 2 != r)
    confidence = counts["one_train"] / np.maximum(counts["one_body"], 1)
    good = (confidence >= path_rules.SAME_FACT) & (counts["one_train"] >= path_rules.MIN_SUPPORT)
    one = lambda w: auc(path_rules.one_step_closeness(w)[a[pairs] // 2, r[pairs]], good[pairs])
    out["one_step"] = {"pairs": int(pairs.sum()), "good": int((good & pairs).sum()), "distmult": one(weights), "shuffled": spread([one(w) for w in shuffled])}

    # two steps: within each head relation, among the rules counting supports
    near = lambda w, **how: of_rule(path_rules.closeness(w, **how))
    readings = {"distmult": near(weights), "euclidean": near(weights, measure="euclidean"), "node_weighted": near(weights, node_square=node_square),
                "rescaled": near(weights * node_square)}
    controls = [near(w) for w in shuffled]
    out["two_step"] = {name: {"distmult": {reading: head_auc(table, score, by) for reading, score in readings.items()}, "shuffled": spread([head_auc(table, c, by) for c in controls])}
                       for name, by in measures.items()}

    out["beyond_confidence"] = beyond_confidence(table, readings["distmult"], weighted)

    # the best rules each method puts first for every head relation
    rng = np.random.default_rng(0)
    def first(score):
        rows, place = path_rules.top_rules(table, score, max(PER_HEAD), rng)
        return [{name: float(np.mean([table[name][rows[(place < k) & (table["r"][rows] == r)]].mean() for r in np.unique(table["r"])])) for name in ("confidence", "held_out_precision")} for k in PER_HEAD]
    out["first_rules"] = {"per_head": PER_HEAD, "counting": first(weighted), "counting_lift": first(table["lift"]), "distmult": first(readings["distmult"]),
                          "shuffled": [{name: spread([run[i][name] for run in runs]) for name in ("confidence", "held_out_precision")} for runs in [[first(c) for c in controls]] for i in range(len(PER_HEAD))],
                          "random_pairs": float(np.mean([table["random_precision"][table["r"] == r][0] for r in np.unique(table["r"])]))}

    # the paper's own use: closeness prunes, counting ranks
    pruned = [prune_then_count(table, near(w, measure="euclidean")) for w in shuffled]
    out["prune_then_count"] = {"predictions": PREDICTIONS, "euclidean": prune_then_count(table, readings["euclidean"]), "cosine": prune_then_count(table, readings["distmult"]),
                               "no_pruning": prune_then_count(table, weighted, 1.0), "shuffled": [spread([run[i] for run in pruned]) for i in range(len(PREDICTIONS))],
                               "shuffled_cosine": [spread([run[i] for run in [prune_then_count(table, c) for c in controls]]) for i in range(len(PREDICTIONS))]}

    # proposals with no counts at all: unordered {r1, r2} and r, over every composition some path realises, judged by the best way of walking it
    a, b, r = path_rules.unpack(counts["key"], num_relations)
    kept = np.isin(a // 2, big) & np.isin(b // 2, big) & np.isin(r, big)
    a, b, r = a[kept] // 2, b[kept] // 2, r[kept]
    supported = np.where(counts["train"] >= path_rules.MIN_SUPPORT, counts["train"] / (counts["body"] + path_rules.UNSEEN), 0)[kept]
    key, at = np.unique((np.minimum(a, b) * num_relations + np.maximum(a, b)) * num_relations + r, return_inverse=True)
    best = np.zeros(len(key))
    np.maximum.at(best, at, supported)
    lo, hi, r = key // num_relations**2, key // num_relations % num_relations, key % num_relations
    has_head = (lo == r) | (hi == r)
    good_number, share_with_head = int((best >= GOOD_CONFIDENCE).sum()), float(has_head.mean())
    def proposed(w):
        order = np.argsort(-path_rules.closeness(w)[lo, hi, r], kind="stable")
        return [float((best[order[:n]] >= GOOD_CONFIDENCE).mean()) for n in PROPOSED], [float(has_head[order[:n]].mean()) for n in PROPOSED]
    precision, repeats = proposed(weights)
    control = [proposed(w)[0] for w in shuffled]
    # the same without compositions that hold the head itself or a relation recording its fact
    same = path_rules.same_fact(counts, num_relations)
    new = ~(same[lo, r] | same[hi, r])
    lo, hi, r, best, has_head = lo[new], hi[new], r[new], best[new], has_head[new]
    without, control_without = proposed(weights)[0], [proposed(w)[0] for w in shuffled]
    out["proposals"] = {"number": PROPOSED, "compositions": len(key), "good": good_number, "without_head": {"compositions": len(r), "good": int((best >= GOOD_CONFIDENCE).sum()), "distmult": without,
                        "shuffled": [spread([run[i] for run in control_without]) for i in range(len(PROPOSED))]}, "distmult": precision, "distmult_repeats_head": repeats,
                        "repeats_head": share_with_head, "shuffled": [spread([run[i] for run in control]) for i in range(len(PROPOSED))]}
    return out


def collapse(table: dict[str, np.ndarray], collapsed: dict[str, np.ndarray], num_relations: int) -> np.ndarray:
    """Each rule's confidence with one node kept per near-duplicate family, 0 where the rule is gone."""
    key = path_rules.pack_key(table["a"], table["b"], table["r"], num_relations)
    at = np.minimum(np.searchsorted(collapsed["key"], key), len(collapsed["key"]) - 1)
    return np.where(collapsed["key"][at] == key, collapsed["train"][at] / np.maximum(collapsed["body"][at], 1), 0)


def filters(table: dict[str, np.ndarray], collapsed_confidence: np.ndarray, same: np.ndarray) -> dict[str, np.ndarray]:
    """The tests a listed rule must pass, each as a mask over the table."""
    return {"support": table["train"] >= LISTED["train"], "beats_popularity": table["lift"] >= LISTED["lift"], "beats_random_held_out": table["held_out_lift"] >= LISTED["held_out_lift"],
            "survives_collapse": collapsed_confidence >= LISTED["kept_when_collapsed"] * table["confidence"],
            "body_is_not_the_head": ~(same[table["a"] // 2, table["r"]] | same[table["b"] // 2, table["r"]])}


def example_edge(triples: dict[str, Triples], a: int, b: int, r: int, num_nodes: int, rng: np.random.Generator) -> tuple[int, int, int] | None:
    """A random held-out edge of ``r`` the rule reaches, with its least connected middle node: (x, z, y)."""
    train = path_rules.without_loops(triples["train"])
    held = [np.concatenate([getattr(triples[s], f)[triples[s].rel == r] for s in ("valid", "test")]) for f in ("src", "dst")]
    ends = lambda sid: (train.src, train.dst)[:: -1 if sid % 2 else 1]
    of = {sid: train.rel == sid // 2 for sid in (a, b)}
    degree = np.bincount(np.r_[train.src, train.dst], minlength=num_nodes)
    for i in rng.permutation(len(held[0])):
        x, y = int(held[0][i]), int(held[1][i])
        middle = np.intersect1d(ends(a)[1][of[a] & (ends(a)[0] == x)], ends(b)[0][of[b] & (ends(b)[1] == y)])
        middle = middle[(middle != x) & (middle != y)]
        if len(middle):
            return x, int(middle[np.argmin(degree[middle])]), y
    return None


def derived(triples: dict[str, Triples], subjects: np.ndarray, a: int, b: int, r: int) -> dict:
    """Whether ``r`` from ``subjects`` (a mask over nodes) is just step ``a`` then step ``b``, both forwards.

    ``edges_reached`` is the share of all its edges, in every split, joined by
    such a path in the whole graph; ``pairs_that_are_edges`` is the converse.
    ``train_edges_reached`` uses training paths only, as the rules do.
    """
    from scipy import sparse

    whole = Triples(*(np.concatenate([getattr(t, f) for t in triples.values()]) for f in ("src", "rel", "dst")))
    n = len(subjects)

    def table(edges, relation):
        of = edges.rel == relation
        return sparse.csr_matrix((np.ones(int(of.sum())), (edges.src[of], edges.dst[of])), shape=(n, n))

    def reached(edges):
        paths = (table(edges, a) @ table(edges, b)).tocsr()
        of = (edges.rel == r) & subjects[edges.src]
        return paths, float((np.asarray(paths[edges.src[of], edges.dst[of]]).ravel() > 0).mean()), int(of.sum())

    paths, share, number = reached(whole)
    pairs = paths.tocoo()
    asked = subjects[pairs.row] & (pairs.row != pairs.col)
    return {"edges": number, "edges_reached": share, "train_edges_reached": reached(triples["train"])[1], "pairs": int(asked.sum()),
            "pairs_that_are_edges": float((np.asarray(table(whole, r)[pairs.row[asked], pairs.col[asked]]).ravel() > 0).mean())}


def convincing(counts: dict[str, np.ndarray], collapsed: dict[str, np.ndarray], weights: np.ndarray, triples: dict[str, Triples], nodes: NodeTable, names: list[str], shown: int = 20) -> dict:
    """The most confident rules that pass every filter, one per {r1, r2} and head, with how many rules each filter alone leaves."""
    num_relations = len(names)
    table = full_table(counts, num_relations)
    after = collapse(table, collapsed, num_relations)
    masks = filters(table, after, path_rules.same_fact(counts, num_relations))
    passed = np.flatnonzero(np.logical_and.reduce(list(masks.values())))
    near = path_rules.closeness(weights)[table["a"] // 2, table["b"] // 2, table["r"]]
    place = np.zeros(len(near))  # the share of its head's rules DistMult puts above it
    for r in np.unique(table["r"]):
        of_head = np.flatnonzero(table["r"] == r)
        place[of_head] = np.argsort(np.argsort(-near[of_head])) / len(of_head)
    step = lambda sid: names[sid // 2] + (" (backwards)" if sid % 2 else "")
    name = lambda node: f"{nodes.names[node] or nodes.ids[node]} [{nodes.type_names[nodes.primary_type[node]]}]"
    rng, seen, rows = np.random.default_rng(0), set(), []
    for k in passed[np.argsort(-after[passed], kind="stable")]:
        a, b, r = (int(table[c][k]) for c in ("a", "b", "r"))
        if (*sorted((a // 2, b // 2)), r) in seen:
            continue
        seen.add((*sorted((a // 2, b // 2)), r))
        found = example_edge(triples, a, b, r, nodes.num_nodes, rng)
        rows.append({"first": step(a), "second": step(b), "implies": names[r], "confidence_collapsed": float(after[k]), "distmult_place": float(place[k]),
                     **{c: float(table[c][k]) for c in ("confidence", "train", "lift", "held_out_precision", "held_out_lift")},
                     "example": None if found is None else [name(node) for node in found]})
        if len(rows) == shown:
            break
    largest = []  # the rules that account for most edges, whatever their body
    for k in np.argsort(-explained(table), kind="stable")[:200]:
        a, b, r = (int(table[c][k]) for c in ("a", "b", "r"))
        if any(row["implies"] == names[r] for row in largest):
            continue
        found = example_edge(triples, a, b, r, nodes.num_nodes, rng)
        largest.append({"first": step(a), "second": step(b), "implies": names[r], "share_of_edges": float(table["train"][k] / counts["edges_train"][r]), "distmult_place": float(place[k]),
                        **{c: float(table[c][k]) for c in ("confidence", "train", "lift", "held_out_precision")}, "confidence_collapsed": float(after[k]),
                        "example": None if found is None else [name(node) for node in found]})
    return {"largest": largest[:12], "rules": len(after), "left_by_each_filter": {key: int(m.sum()) for key, m in masks.items()}, "left_by_all": len(passed), "shown": rows,
            "median_place_of_passed": float(np.median(place[passed]))}


# ---------------------------------------------------------------- figures


def chosen(valid: dict, set_name: str, mixed: bool, by: str = "mrr") -> str:
    """The configuration of a rule set with the best validation score ``by``, alone or added to DistMult."""
    names = [name for name in valid["scores"] if name.startswith(f"{set_name}/") and ("+" in name) == mixed]
    return max(names, key=lambda name: valid["scores"][name][by])


def figure_closeness(graphs: dict[str, dict], out: Path) -> None:
    """AUC of DistMult's closeness for the good rules, beside the range of 20 shuffles; one panel per graph."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(graphs), figsize=(6.4 * len(graphs), 4.0), sharey=True, squeeze=False)
    labels = ["One step: relations\nthat imply each other", "Two steps: best tenth\nby confidence", "Two steps: best tenth\nby lift over popularity", "Two steps: best tenth by\nheld-out precision", "Two steps: best tenth by\nedges explained"]
    for ax, (graph, q) in zip(axes[0], graphs.items()):
        rows = [(q["one_step"]["distmult"], q["one_step"]["shuffled"])] + [(q["two_step"][by]["distmult"]["distmult"], q["two_step"][by]["shuffled"]) for by in ("confidence", "lift", "held_out_precision", "explained")]
        for y, (value, control) in enumerate(rows):
            ax.plot([control["low"], control["high"]], [y, y], color=GREY, linewidth=7, alpha=0.35, solid_capstyle="round", label="Range of 20 shuffles of the weights" if y == 0 else None)
            ax.scatter([value], [y], s=80, color=ORANGE, zorder=3, label="DistMult's weights" if y == 0 else None)
            ax.annotate(f"{value:.2f}", (value, y), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, color=INK)
        ax.axvline(0.5, color=MUTED, linewidth=1, linestyle=":")
        ax.set_yticks(range(5), labels, fontsize=9)
        ax.set_ylim(4.6, -0.6)
        ax.set_xlim(0.3, 1.03)
        ax.set_xlabel("AUC: chance a good rule is ranked above another (0.5 is guessing)", fontsize=9, color=MUTED)
        _title(ax, graph)
        _style(ax, "x")
    _save(fig, out, legend_from=axes[0][0])


def figure_first(graphs: dict[str, dict], out: Path) -> None:
    """Held-out precision of the first k rules per head relation, by who chose them."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(graphs), figsize=(5.2 * len(graphs), 4.4), squeeze=False)
    for ax, (graph, q) in zip(axes[0], graphs.items()):
        first = q["first_rules"]
        k = first["per_head"]
        take = lambda rows: [row["held_out_precision"] for row in rows]
        ax.plot(k, take(first["counting"]), color=BLUE, linewidth=2, marker="o", markersize=5, label="Counting, by confidence")
        ax.plot(k, take(first["counting_lift"]), color=BLUE, linewidth=2, linestyle="--", label="Counting, by lift")
        ax.plot(k, take(first["distmult"]), color=ORANGE, linewidth=2, marker="o", markersize=5, label="DistMult's closeness")
        control = take(first["shuffled"])
        ax.fill_between(k, [c["low"] for c in control], [c["high"] for c in control], color=GREY, alpha=0.3, linewidth=0, label="20 shuffles")
        ax.set_xscale("log")
        ax.set_xticks(k, [str(v) for v in k])
        ax.minorticks_off()
        ax.set_ylim(0, None)
        ax.set_xlabel("Rules kept per relation", fontsize=9, color=MUTED)
        _title(ax, graph)
        _style(ax)
    axes[0][0].set_ylabel("Share of the rules' new pairs that are held-out edges", fontsize=9, color=MUTED)
    _save(fig, out, legend_from=axes[0][0])


def figure_proposals(graphs: dict[str, dict], out: Path) -> None:
    """Of the N compositions DistMult finds closest, the share that are good rules; with and without those that repeat the head."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2 * len(graphs), figsize=(4.6 * 2 * len(graphs), 4.2), sharey=True, squeeze=False)
    panels = [(f"{graph}: {what}", part) for graph, q in graphs.items() for what, part in (("all compositions", q["proposals"]), ("head's fact not in the body", q["proposals"]["without_head"]))]
    for ax, (title, part) in zip(axes[0], panels):
        ax.plot(PROPOSED, part["distmult"], color=ORANGE, linewidth=2, marker="o", markersize=5, label="DistMult's closest")
        ax.plot(PROPOSED, [c["mean"] for c in part["shuffled"]], color=GREY, linewidth=1.5, label="Shuffled weights (mean and range of 20)")
        ax.fill_between(PROPOSED, [c["low"] for c in part["shuffled"]], [c["high"] for c in part["shuffled"]], color=GREY, alpha=0.3, linewidth=0)
        ax.axhline(part["good"] / part["compositions"], color=INK, linewidth=1, linestyle=":", label="Any composition")
        ax.set_xscale("log")
        ax.set_ylim(0, None)
        ax.set_xlabel("Closest compositions taken", fontsize=9, color=MUTED)
        _title(ax, title)
        _style(ax)
    axes[0][0].set_ylabel(f"Share with confidence of {GOOD_CONFIDENCE} or more", fontsize=9, color=MUTED)
    _save(fig, out, legend_from=axes[0][0])


def figure_prune(graphs: dict[str, dict], out: Path) -> None:
    """The paper's recipe: held-out precision of the first N predictions when closeness prunes the rules and counted confidence ranks them."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(graphs), figsize=(6.4 * len(graphs), 4.2), squeeze=False)
    for ax, (graph, q) in zip(axes[0], graphs.items()):
        part = q["prune_then_count"]
        ax.plot(PREDICTIONS, part["no_pruning"], color=BLUE, linewidth=2, marker="o", markersize=5, label="Every counted rule, no pruning")
        ax.plot(PREDICTIONS, part["euclidean"], color=ORANGE, linewidth=2, marker="o", markersize=5, label="Pruned by DistMult's distance")
        ax.fill_between(PREDICTIONS, [c["low"] for c in part["shuffled"]], [c["high"] for c in part["shuffled"]], color=GREY, alpha=0.3, linewidth=0, label="Pruned by shuffled weights (20)")
        ax.set_xscale("log")
        ax.set_ylim(0, None)
        ax.set_xlabel("New pairs predicted, most confident rules first", fontsize=9, color=MUTED)
        _title(ax, graph)
        _style(ax)
    axes[0][0].set_ylabel("Share that are held-out edges", fontsize=9, color=MUTED)
    _save(fig, out, legend_from=axes[0][0])


def figure_overlap(valid: dict, test: dict, out: Path, min_edges: int = 50) -> None:
    """Test MRR by best stand-in overlap: the predictors, and what adding rules to DistMult changes. Configurations are chosen on validation."""
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5))
    lines = [("distmult", "DistMult", ORANGE, "-"), ("lookup", "Similarity lookup", INK, ":"), (chosen(valid, "counting", False), "Rules found by counting", BLUE, "-"),
             (chosen(valid, "distmult", False), "Rules chosen by DistMult", PURPLE, "--"), (chosen(valid, "shuffled", False), "Rules chosen by shuffled weights", GREY, "--")]
    curve = lambda key: [b for b in test["scores"][key]["by_overlap"] if b["edges"] >= min_edges]
    for key, name, colour, dash in lines:
        if key in test["scores"]:
            left.plot(midpoints(curve(key)), [b["mrr"] for b in curve(key)], color=colour, linestyle=dash, linewidth=2, label=name)
    base = [b["mrr"] for b in curve("distmult")]
    for key, name, colour, dash in (("counting", "Found by counting", BLUE, "-"), ("distmult", "Chosen by DistMult", PURPLE, "--"), ("shuffled", "Chosen by shuffled weights", GREY, "--")):
        rows = curve(chosen(valid, key, True))
        right.plot(midpoints(rows), [b["mrr"] - was for b, was in zip(rows, base)], color=colour, linestyle=dash, linewidth=2, marker="o", markersize=4, label=name)
    right.axhline(0, color=INK, linewidth=1)
    left.set_ylabel("MRR, test edges", fontsize=9, color=MUTED)
    right.set_ylabel("Change in DistMult's MRR when the rules are added", fontsize=9, color=MUTED)
    for ax, title in ((left, "Each predictor alone"), (right, "Rules added to DistMult's score")):
        ax.axvline(TWIN_OVERLAP, color=GRID, linewidth=1.5, zorder=0)
        ax.set_xticks(np.arange(0, 1.01, 0.1))
        ax.set_xlabel("Best stand-in overlap of the edge (a twin from 0.5)", fontsize=9, color=MUTED)
        ax.legend(frameon=False, fontsize=9, loc="best")
        _title(ax, title)
        _style(ax)
    _save(fig, out)


def figure_gain(valid: dict, test: dict, names: list[str], out: Path, shown: int = 10) -> None:
    """What each rule set adds to DistMult on test edges with no twin, and the relations it comes from. ``valid`` and ``test`` map a set to its scores."""
    import matplotlib.pyplot as plt

    rows = [("counting_lift", "Counting, by lift", BLUE), ("counting", "Counting, by confidence", BLUE), ("distmult", "DistMult's closeness", ORANGE),
            ("repeats", "By lift, body holds the head's fact", PURPLE), ("new", "By lift, body does not", PURPLE)] + [(f"shuffled{i}", f"Shuffle {n}", GREY) for n, i in enumerate(("", "_1", "_2", "_3", "_4"), 1)]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8))
    for y, (key, _, colour) in enumerate(rows):
        gain, error = test[key][chosen({"scores": valid[key]}, key, True)]["gain_no_twin"]
        left.errorbar([gain], [y], xerr=[2 * error], color=colour, marker="o", markersize=8, linewidth=2)
        left.annotate(f"{gain:+.3f}", (gain, y), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    left.set_yticks(range(len(rows)), [name for _, name, _ in rows], fontsize=9)
    left.set_ylim(len(rows) - 0.4, -0.8)
    left.axvline(0, color=INK, linewidth=1)
    left.set_xlabel("Change in MRR when added to DistMult (two standard errors)", fontsize=9, color=MUTED)
    by_relation = next(v["no_twin_by_relation"] for k, v in test["counting_lift"].items() if k.startswith(f"counting_lift/{max(path_rules.SET_SIZES)}/fitted+") and "no_twin_by_relation" in v)
    total = sum(n for n, _ in by_relation.values())
    parts = sorted(((n * gain / total, names[int(r)], n, gain) for r, (n, gain) in by_relation.items()), reverse=True)[:shown]
    right.barh(range(len(parts)), [p[0] for p in parts], color=BLUE, height=0.6)
    for y, (part, _, n, gain) in enumerate(parts):
        right.annotate(f"{gain:+.2f} on {n:,} edges", (part, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    right.set_yticks(range(len(parts)), [p[1] for p in parts], fontsize=9)
    right.invert_yaxis()
    right.set_xlim(0, parts[0][0] * 1.7)
    right.set_xlabel("Part of the total change, in MRR", fontsize=9, color=MUTED)
    for ax, title in ((left, "Edges with no twin, by who chose the rules"), (right, "Where it comes from (counting, by lift)")):
        _title(ax, title)
        _style(ax, "x")
    _save(fig, out)


def figures(data_dir: Path, inputs_dir: Path, docs_dir: Path) -> None:
    read = lambda path: json.loads((data_dir / path).read_text())
    robokop, collapsed, fb = read("robokop/quality.json"), read("robokop/quality_collapsed.json"), read("fb15k237/quality.json")
    docs_dir.mkdir(parents=True, exist_ok=True)
    figure_closeness({"ROBOKOP": robokop, "FB15k-237": fb}, docs_dir / "distmult-rules-closeness.png")
    figure_first({"ROBOKOP": robokop, "ROBOKOP, near-duplicates collapsed": collapsed, "FB15k-237": fb}, docs_dir / "distmult-rules-first.png")
    figure_proposals({"ROBOKOP": robokop, "FB15k-237": fb}, docs_dir / "distmult-rules-proposals.png")
    figure_prune({"ROBOKOP": robokop, "FB15k-237": fb}, docs_dir / "distmult-rules-prune.png")
    by_set = lambda split: {name: read(f"robokop/scores_{split}{suffix}.json")["scores"] for kind, suffix in (("main", ""), ("controls", "_controls")) for name in path_rules.SET_NAMES[kind]}
    figure_gain(by_set("valid"), by_set("test"), load_relation_names(inputs_dir), docs_dir / "distmult-rules-gain.png")
    figure_overlap(read("robokop/scores_valid.json"), read("robokop/scores_test.json"), docs_dir / "distmult-rules-overlap.png")
    figure_overlap(read("fb15k237/scores_valid.json"), read("fb15k237/scores_test.json"), docs_dir / "distmult-rules-overlap-fb15k237.png")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Numbers and figures of the DistMult rules page")
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("overlap")
    sub.add_argument("--inputs-dir", type=Path, required=True)
    sub.add_argument("--shards-dir", type=Path, required=True)
    sub.add_argument("--split", required=True, choices=["valid", "test"])
    sub.add_argument("--shard", type=int, default=0)
    sub.add_argument("--num-shards", type=int, default=1)
    sub = commands.add_parser("scores")
    sub.add_argument("--ranks", type=Path, required=True)
    sub.add_argument("--overlap-dir", type=Path, required=True)
    sub.add_argument("--num-shards", type=int, default=1)
    sub.add_argument("--saved-distmult", type=Path, default=None, help="the rank file cleangat.evaluate wrote for the same checkpoint, to check ours against")
    sub.add_argument("--lookup", type=Path, default=None, help="the similarity lookup's rank file for the same split")
    sub.add_argument("--output", type=Path, required=True)
    sub.add_argument("--sets", default="main", choices=sorted(path_rules.SET_NAMES))
    sub = commands.add_parser("quality")
    sub.add_argument("--graph-dir", type=Path, required=True, help="holds counts.npz, weights.npz and, to list rules, counts_collapsed.npz")
    sub.add_argument("--inputs-dir", type=Path, default=None, help="the graph, to list its most convincing rules")
    sub.add_argument("--derived", nargs=4, metavar=("TYPE", "FIRST", "SECOND", "HEAD"), default=None, help="also check whether HEAD from nodes of TYPE is just FIRST then SECOND")
    sub = commands.add_parser("figures")
    sub.add_argument("--data-dir", type=Path, default=Path("data/distmult_rules"))
    sub.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
    sub.add_argument("--docs-dir", type=Path, default=Path("docs/pilot/figures"))
    args = parser.parse_args(argv)
    if args.command == "figures":
        figures(args.data_dir, args.inputs_dir, args.docs_dir)
    elif args.command == "quality":
        counts, model = (path_rules.load_arrays(args.graph_dir / name) for name in ("counts.npz", "weights.npz"))
        (args.graph_dir / "quality.json").write_text(json.dumps(quality(counts, model["weights"], model["node_square"])) + "\n")
        if args.inputs_dir is not None:
            collapsed = path_rules.load_arrays(args.graph_dir / "counts_collapsed.npz")
            (args.graph_dir / "quality_collapsed.json").write_text(json.dumps(quality(collapsed, model["weights"], model["node_square"])) + "\n")
            triples, nodes, names = load_triples(args.inputs_dir), load_node_table(args.inputs_dir), load_relation_names(args.inputs_dir)
            listed = convincing(counts, collapsed, model["weights"], triples, nodes, names)
            if args.derived is not None:
                kind, *relations = args.derived
                listed["derived"] = dict(zip(("subjects", "first", "second", "implies"), args.derived)) | derived(triples, nodes.primary_type == nodes.type_id(kind), *map(names.index, relations))
            (args.graph_dir / "convincing.json").write_text(json.dumps(listed, indent=1) + "\n")
    elif args.command == "overlap":
        args.shards_dir.mkdir(parents=True, exist_ok=True)
        np.savez(args.shards_dir / f"shard_{args.shard:03d}.npz", **overlap_shard(args.inputs_dir, args.split, args.shard, args.num_shards))
    else:
        ranked = path_rules.load_arrays(args.ranks)
        parts = [path_rules.load_arrays(p) for p in path_rules.shard_paths(args.overlap_dir, args.num_shards)]
        sample, overlap = (np.concatenate([p[name] for p in parts]) for name in ("edge", "overlap"))
        agree = None
        if args.saved_distmult is not None:
            saved = path_rules.load_arrays(args.saved_distmult)
            for name in ("src", "rel", "dst"):
                if not np.array_equal(saved[name], ranked[name]):
                    raise ValueError(f"{args.saved_distmult} ranks other edges")
            agree = float((saved["ranks"] == ranked["rank"][:, :, 0]).mean())
        lookup = {} if args.lookup is None else {"lookup": similarity_ranks(args.lookup)["ranks"]}
        result = score_table(ranked, sample, overlap, lookup, args.sets) | {"agreement_with_evaluate": agree}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "scores"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
