"""Does TracIn return paths for accurate RotatE predictions that have nothing to copy, and not for those with a near-identical node?

The question. Where the closest node to copy from is nearly identical, a model
that predicts by similarity needs no path, and TracIn should give diffuse
edges. Where there is nothing to copy, an accurate prediction must rest on
something else, and TracIn should give paths.

The definitions below were written, and committed, before any TracIn score was
looked at by group.

Predictions
  Hidden edges (tuning and final) that RotatE ranks in the top ``MAX_RANK``
  from both ends, against at least ``MIN_RIVALS`` rivals at each. They are
  grouped by the *similarity* of the closest node they could be copied from
  (``lipids.edge_twins``): ``none`` (0: no other node that shares anything with
  S has the edge to O, nor the reverse), ``low`` (above 0, under 0.1), ``middle``
  (0.3 to 0.7) and ``high`` (0.9 and over).

Paths, all in the training graph, read without relation or direction
  - *Direct*: another training edge joins S and O. Not a path, but the
    strongest connection there can be, and TracIn sees it.
  - *Two-step*: S - x - O. Both edges touch an end, so TracIn sees both.
  - *Three-step*: S - x - y - O. TracIn cannot see x - y.

What counts as TracIn returning one
  - *Two-step*: the same x is among the top k nodes at S and the top k at O.
  - *Three-step*: a top-k node at S and a top-k node at O are joined by a
    training edge.
  k is 10, or half the nodes at the less connected end if that is fewer, so
  that the top can differ from a control. Controls (``middle_edge``): random
  nodes at the same end, equally connected ones, ones reached by the same
  relation.

Does TracIn prefer path edges?
  At each end, nodes on a two-step path against the other nodes at that end:
  the chance that the first outscores the second (0.5 is no preference). Raw,
  and comparing only nodes reached by the same relation, or only equally
  connected nodes. Also the share of credit that path edges hold against their
  share of the edges. *Credit* is the positive part of the TracIn score.

Diffuse
  The fewest edges at an end that hold half of its credit, and that number as a
  share of the end's edges.

The prediction holds if path measures above their controls are clearly larger
in ``none`` and ``low`` than in ``high``, and remain so between groups matched
on relation and connectedness.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from cleangat import middle_edge as me
from cleangat.graph_data import KnownTriples, Triples
from cleangat.graph_lookalikes import load_triples
from cleangat.lipids import edge_twins, neighbourhood_matrix

MAX_RANK = 3
MIN_RIVALS = 100
GROUPS = {"none": (0.0, 0.0), "low": (0.0, 0.1), "middle": (0.3, 0.7), "high": (0.9, 1.0)}
TOP = 10


def group_of(similarity: np.ndarray) -> np.ndarray:
    """The index in ``GROUPS`` of each similarity, -1 for those between groups."""
    return np.select([similarity == 0, similarity < 0.1, (similarity >= 0.3) & (similarity < 0.7), similarity >= 0.9], [0, 1, 2, 3], default=-1)


def accurate_edges(rank_files: list[Path], max_rank: int = MAX_RANK, min_rivals: int = MIN_RIVALS) -> dict[str, np.ndarray]:
    """The hidden edges ranked ``max_rank`` or better from both ends against at least ``min_rivals`` rivals; ``split`` is the file each came from."""
    parts = []
    for i, path in enumerate(rank_files):
        with np.load(path) as z:
            good = (z["ranks"].max(axis=1) <= max_rank) & (z["rivals"].min(axis=1) >= min_rivals)
            parts.append({**{name: z[name][good] for name in ("src", "rel", "dst", "ranks", "rivals")}, "split": np.full(int(good.sum()), i)})
    return {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}


def connections(adj: sparse.csr_matrix, src: np.ndarray, dst: np.ndarray, chunk: int = 20_000) -> dict[str, np.ndarray]:
    """For each pair: whether a training edge joins it directly, and how many nodes x make a two-step path between its ends."""
    direct, two_step = [], []
    for start in range(0, len(src), chunk):
        s, o = src[start : start + chunk], dst[start : start + chunk]
        direct.append(np.asarray(adj[s, o]).ravel() > 0)
        two_step.append(np.asarray(adj[s].multiply(adj[o]).sum(axis=1)).ravel().astype(np.int64))
    return {"direct": np.concatenate(direct), "two_step": np.concatenate(two_step)}


def describe_edges(inputs_dir: Path, rank_files: list[Path], output: Path, shard: int, shards: int) -> None:
    """One shard of the accurate edges with their similarity, connectedness and connections (.npz)."""
    train = load_triples(inputs_dir)["train"]
    edges = accurate_edges(rank_files)
    edges = {name: values[shard::shards] for name, values in edges.items()}
    num_nodes = len(np.load(inputs_dir / "node_categories.npy", mmap_mode="r"))
    num_relations = int(train.rel.max()) + 1
    matrix, _ = neighbourhood_matrix(train, num_nodes, num_relations)
    found = edge_twins(matrix, KnownTriples.from_triples([train], num_nodes, num_relations), Triples(edges["src"], edges["rel"], edges["dst"]))
    adj = me.adjacency(train.src, train.dst, num_nodes)
    degree = me.degrees(adj)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **edges, similarity=found["best"], near_copies=found["count"], degree_s=degree[edges["src"]], degree_o=degree[edges["dst"]],
             **connections(adj, edges["src"], edges["dst"]))


def merge_shards(folder: Path, shards: int) -> dict[str, np.ndarray]:
    parts = [dict(np.load(folder / f"edges-{i}.npz")) for i in range(shards)]
    return {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}


def matching_cell(edges: dict[str, np.ndarray]) -> np.ndarray:
    """One integer per edge for its relation and the connectedness of its two ends, each in bins of log2."""
    return (edges["rel"] * 64 + me.degree_bin(edges["degree_s"])) * 64 + me.degree_bin(edges["degree_o"])


def matched_pairs(a: np.ndarray, b: np.ndarray, cell: np.ndarray, rng: np.random.Generator, limit: int) -> tuple[np.ndarray, np.ndarray]:
    """Equally long draws from two sets of edges, the i-th of each from the same cell; at most ``limit`` pairs."""
    left, right = [], []
    for value in np.intersect1d(cell[a], cell[b]):
        x, y = a[cell[a] == value], b[cell[b] == value]
        n = min(len(x), len(y))
        left.append(rng.choice(x, size=n, replace=False))
        right.append(rng.choice(y, size=n, replace=False))
    left, right = np.concatenate(left), np.concatenate(right)
    keep = rng.permutation(len(left))[:limit]
    return left[keep], right[keep]


def choose(edges: dict[str, np.ndarray], per_group: int, pairs: int, seed: int = 0) -> tuple[dict[str, np.ndarray], dict]:
    """The predictions to measure, and the samples they belong to as positions among them.

    ``samples`` holds ``group`` (a plain random draw of ``per_group`` edges from each group, as they come) and ``matched`` (edges with
    a similarity under 0.1, ``none`` and ``low`` together, each paired with one of ``middle`` or of ``high`` in the same ``matching_cell``).
    """
    rng = np.random.default_rng(seed)
    group = group_of(edges["similarity"])
    group[edges["src"] == edges["dst"]] = -1
    names = list(GROUPS)
    plain = {name: rng.choice(np.flatnonzero(group == i), size=per_group, replace=False) for i, name in enumerate(names)}
    under = np.flatnonzero((group == names.index("none")) | (group == names.index("low")))
    matched = {name: matched_pairs(under, np.flatnonzero(group == names.index(name)), matching_cell(edges), rng, pairs) for name in ("middle", "high")}
    used = np.unique(np.concatenate([*plain.values(), *(side for pair in matched.values() for side in pair)]))
    place = lambda index: np.searchsorted(used, index).tolist()
    samples = {"group": {name: place(index) for name, index in plain.items()}, "matched": {name: [place(a), place(b)] for name, (a, b) in matched.items()}}
    return {name: values[used] for name, values in edges.items()}, samples


# --------------------------------------------------------------------------- one prediction


def half_of_credit(score: np.ndarray) -> dict[str, float]:
    """How many edges hold half of the positive credit, out of how many, and the share of it the best edge holds."""
    credit = np.sort(np.maximum(score, 0.0))[::-1]
    total = credit.sum()
    if total == 0:
        return {"edges": len(score), "positive": 0, "half": None, "top_share": None, "credit": 0.0}
    half = int(np.searchsorted(np.cumsum(credit), total / 2) + 1)
    return {"edges": len(score), "positive": int((credit > 0).sum()), "half": half, "top_share": float(credit[0] / total), "credit": float(total)}


def stratified_auc(score: np.ndarray, on: np.ndarray, stratum: np.ndarray) -> float | None:
    """The chance that a node on a path outscores one that is not, comparing only nodes in the same stratum; every such pair counts once."""
    total, pairs = 0.0, 0
    for value in np.unique(stratum[on]):
        inside = stratum == value
        a, b = score[inside & on], score[inside & ~on]
        if len(b):
            total += me.auc(a, b) * len(a) * len(b)
            pairs += len(a) * len(b)
    return total / pairs if pairs else None


def preference(side: me.Side, near_other: np.ndarray, degree: np.ndarray) -> dict:
    """Whether TracIn scores the nodes at one end that are also joined to the other end (``near_other``) above the rest."""
    on = near_other[side.far]
    credit = np.maximum(side.score, 0.0)
    out = {"nodes": len(side.far), "on_path": int(on.sum())}
    if not on.any() or on.all():
        return out | {"auc": None, "auc_relation": None, "auc_degree": None, "auc_both": None, "credit_share": None, "node_share": None}
    bins = me.degree_bin(degree[side.far])
    return out | {
        "auc": me.auc(side.score[on], side.score[~on]), "auc_relation": stratified_auc(side.score, on, side.key),
        "auc_degree": stratified_auc(side.score, on, bins), "auc_both": stratified_auc(side.score, on, side.key * 64 + bins),
        "credit_share": float(credit[on].sum() / credit.sum()) if credit.sum() else None, "node_share": float(on.mean()),
    }


def other_ends(adj: sparse.csr_matrix, degree: np.ndarray, pool: np.ndarray, known: KnownTriples, s: int, r: int, o: int, rng: np.random.Generator, draws: int = 20) -> dict | None:
    """How connected S is to other objects of the relation that have about O's degree and are not true answers; None when there are none."""
    nodes = np.unique(pool)
    nodes = nodes[(me.degree_bin(degree[nodes]) == me.degree_bin(degree[[o]])[0]) & (nodes != s) & (nodes != o)]
    nodes = nodes[~known.contains(np.full(len(nodes), s), np.full(len(nodes), r), nodes)]
    if not len(nodes):
        return None
    chosen = rng.choice(nodes, size=min(draws, len(nodes)), replace=False)
    found = connections(adj, np.full(len(chosen), s), chosen)
    return {"direct": float(found["direct"].mean()), "two_step": float((found["two_step"] > 0).mean()), "two_step_count": float(found["two_step"].mean())}


def measure_prediction(model: me.KGE, train: Triples, adj: sparse.csr_matrix, degree: np.ndarray, known: KnownTriples, s: int, r: int, o: int, rng: np.random.Generator) -> dict:
    """Every measure in the module's docstring for one prediction."""
    touching = (train.src == s) | (train.dst == s) | (train.src == o) | (train.dst == o)
    at = np.flatnonzero(touching | (train.rel == r))
    grad = me.loss_gradient(model, np.array([s]), np.array([r]), np.array([o]), np.array([True]))
    src, rel, dst = train.src[at], train.rel[at], train.dst[at]
    score = me.tracin_scores(model, grad, src, rel, dst, np.ones(len(at), dtype=bool), np.arange(len(at)), len(at), chunk=20_000)
    at_s, at_o = (src == s) | (dst == s), (src == o) | (dst == o)
    both = at_s & at_o
    head, tail = me.side(s, src, rel, dst, score, {o}), me.side(o, src, rel, dst, score, {s})
    near_s, near_o = (np.zeros(adj.shape[0], dtype=bool) for _ in range(2))
    near_s[adj[s].indices], near_o[adj[o].indices] = True, True
    k = min(TOP, len(head.far) // 2, len(tail.far) // 2)
    others_s, others_o = near_s.copy(), near_o.copy()
    others_s[o], others_o[s] = False, False
    joined = float(others_s.astype(np.float64) @ (adj @ others_o.astype(np.float64))) if k else 0.0
    return {
        "s": s, "r": r, "o": o, "k": k,
        "diffuse": {"s": half_of_credit(score[at_s]), "o": half_of_credit(score[at_o]), "relation": half_of_credit(score[~at_s & ~at_o])},
        "direct": {"edges": int(both.sum()), "relations": [int(v) for v in rel[both]], "forward": [bool(v) for v in src[both] == s],
                   "rank_s": [int((score[at_s] > v).sum()) + 1 for v in score[both]], "rank_o": [int((score[at_o] > v).sum()) + 1 for v in score[both]],
                   "credit_share": float(np.maximum(score[both], 0).sum() / max(np.maximum(score[at_s | at_o], 0).sum(), 1e-300))},
        "two_step": int((near_s & near_o).sum()), "three_step_pairs": joined, "pairs": len(head.far) * len(tail.far),
        "other_objects": other_ends(adj, degree, train.dst[train.rel == r], known, s, r, o, rng),
        "prefer_s": preference(head, near_o, degree), "prefer_o": preference(tail, near_s, degree),
        "joins": me.compare_joins(adj, head, tail, (s, o), degree, rng, ks=(k,))[str(k)] if k else None,
    }


def measure(inputs_dir: Path, checkpoint: Path, chosen: Path, output: Path, shard: int, shards: int, seed: int = 0) -> None:
    triples = load_triples(inputs_dir)
    train = triples["train"]
    model = me.load_kge_vectors(checkpoint)
    num_nodes, num_relations = len(model.re), len(model.theta)
    adj = me.adjacency(train.src, train.dst, num_nodes)
    degree = me.degrees(adj)
    known = KnownTriples.from_triples(list(triples.values()), num_nodes, num_relations)
    with np.load(chosen) as z:
        edges = {name: z[name][shard::shards] for name in z.files}
    rows = []
    for i in range(len(edges["src"])):
        s, r, o = (int(edges[name][i]) for name in ("src", "rel", "dst"))
        row = measure_prediction(model, train, adj, degree, known, s, r, o, np.random.default_rng([seed, s, r, o]))
        rows.append(row | {"similarity": float(edges["similarity"][i]), "degree_s": int(degree[s]), "degree_o": int(degree[o]), "ranks": edges["ranks"][i].tolist()})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Does TracIn return paths where RotatE has nothing to copy?")
    commands = parser.add_subparsers(dest="command", required=True)
    describe = commands.add_parser("describe", help="similarity, connectedness and connections of one shard of the accurate hidden edges")
    describe.add_argument("--inputs-dir", type=Path, required=True)
    describe.add_argument("--ranks", type=Path, nargs="+", required=True)
    describe.add_argument("--output-dir", type=Path, required=True)
    describe.add_argument("--shard", type=int, required=True)
    describe.add_argument("--shards", type=int, required=True)
    pick = commands.add_parser("choose", help="draw the predictions to measure from the described edges")
    pick.add_argument("--edges-dir", type=Path, required=True)
    pick.add_argument("--shards", type=int, required=True)
    pick.add_argument("--output-dir", type=Path, required=True)
    pick.add_argument("--per-group", type=int, default=500)
    pick.add_argument("--pairs", type=int, default=500)
    scores = commands.add_parser("measure", help="every path measure for one shard of the chosen predictions")
    scores.add_argument("--inputs-dir", type=Path, required=True)
    scores.add_argument("--checkpoint", type=Path, required=True)
    scores.add_argument("--chosen", type=Path, required=True)
    scores.add_argument("--output-dir", type=Path, required=True)
    scores.add_argument("--shard", type=int, required=True)
    scores.add_argument("--shards", type=int, required=True)
    args = parser.parse_args(argv)
    if args.command == "describe":
        describe_edges(args.inputs_dir, args.ranks, args.output_dir / f"edges-{args.shard}.npz", args.shard, args.shards)
    elif args.command == "choose":
        chosen, samples = choose(merge_shards(args.edges_dir, args.shards), args.per_group, args.pairs)
        np.savez(args.output_dir / "chosen.npz", **chosen)
        (args.output_dir / "samples.json").write_text(json.dumps(samples) + "\n")
        print(len(chosen["src"]), {name: len(pair[0]) for name, pair in samples["matched"].items()})
    elif args.command == "measure":
        measure(args.inputs_dir, args.checkpoint, args.chosen, args.output_dir / f"measure-{args.shard}.json", args.shard, args.shards)


if __name__ == "__main__":
    main()
