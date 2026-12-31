"""Read traces of DistMult training (``cleangat.tracin``) and the runs under different rules for false edges.

``split`` turns one trace into a small JSON: for the traced validation edges
and for the wrong answers traced beside them, the mean credit from each kind
of training example. The *lead* of an edge is its score minus the mean score
of its wrong answers; its credit from a kind is split the same way, so the
kinds add up to the lead. With ranks given, each edge's reciprocal rank is
kept too.

``compare`` takes two traces of the same edges in two graphs and asks, edge
by edge, which kind's change goes with the change in lead and in reciprocal
rank.

``collect`` gathers what every run scored: its validation curve, its best
epoch, and the MRR of that epoch's checkpoint on every edge of each split
ranked.

``cloned-ends`` is the edge by edge test that needs no trace. Where only some
nodes have clones, a held-out edge with neither end cloned has no clone's
version that could be drawn as false. It compares how far such edges fall
with edges that have one end cloned, or both.

``middles`` asks whether what matters forms paths: for the true edges with
the most credit at the head (``S - x``) and at the tail (``S' - O``) of a
traced edge, how often ``x`` and ``S'`` are joined by a training edge.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.graph_data import KnownTriples, Triples, pair_keys, triple_keys
from cleangat.lipids import TWIN_OVERLAP, edge_twins, neighbourhood_matrix
from cleangat.similarity import load_edges
from cleangat.tracin import KINDS, SLOTS, completeness

TOP = 5


def at_epoch(trace: dict, epoch: int) -> int:
    """The position of the kept epoch nearest ``epoch``."""
    return int(np.abs(trace["epoch"] - epoch).argmin())


def leads(values: np.ndarray, owner: np.ndarray, edges: int) -> tuple[np.ndarray, np.ndarray]:
    """Each edge's ``values`` less the mean over its wrong answers, and which edges have a wrong answer to compare with."""
    flat = values.reshape(len(values), -1).astype(np.float64)
    total = np.zeros((edges, flat.shape[1]))
    np.add.at(total, owner[edges:], flat[edges:])
    count = np.bincount(owner[edges:], minlength=edges)
    has = count > 0
    lead = flat[:edges] - total / np.maximum(count, 1)[:, None]
    return lead.reshape(edges, *values.shape[1:]), has


def reciprocal_ranks(path: Path, edges: Triples, num_nodes: int, num_relations: int) -> np.ndarray:
    """The mean of each edge's two reciprocal ranks, from a file written by ``cleangat.evaluate --ranks-output``."""
    with np.load(path) as saved:
        keys = triple_keys(saved["src"], saved["rel"], saved["dst"], num_nodes, num_relations)
        values = (1.0 / saved["ranks"]).mean(axis=1)
    order = np.argsort(keys)
    wanted = triple_keys(edges.src, edges.rel, edges.dst, num_nodes, num_relations)
    at = np.minimum(np.searchsorted(keys[order], wanted), len(keys) - 1)
    if not np.array_equal(keys[order][at], wanted):
        raise ValueError(f"{path} does not rank every traced edge")
    return values[order][at]


def group_split(trace: dict, position: int, chosen: np.ndarray) -> dict:
    """Mean credit by kind (then original or clone, then vector) for the chosen edges, their wrong answers, and the lead."""
    edges, owner = int(trace["edges"]), trace["owner"]
    credit = trace["credit"][position]
    lead, has = leads(credit, owner, edges)
    score_lead, _ = leads(trace["score"][position] - trace["start_score"], owner, edges)
    use = chosen & has
    named = lambda table: {kind: table[k].tolist() for k, kind in enumerate(KINDS)}
    wrong = np.zeros(len(owner), dtype=bool)
    wrong[edges:] = use[owner[edges:]]
    return {
        "edges": int(use.sum()),
        "edge": named(credit[:edges][use].mean(axis=0, dtype=np.float64)),
        "wrong_answer": named(credit[wrong].mean(axis=0, dtype=np.float64)),
        "lead": named(lead[use].mean(axis=0)),
        "lead_se": {kind: float(lead[use][:, k].sum(axis=(1, 2)).std() / np.sqrt(use.sum())) for k, kind in enumerate(KINDS)},
        "real_lead": float(score_lead[use].mean()),
        "wrong_answers_never_called_false": float((credit[wrong][:, KINDS.index("false_self")].sum(axis=(1, 2)) == 0).mean()),
    }


def split(trace: dict, epoch: int, triples: dict[str, Triples], num_nodes: int, num_relations: int, ranks: Path | None = None) -> dict:
    """The JSON for one trace at the kept epoch nearest ``epoch``: all edges, those with a twin, and the rest."""
    position, edges = at_epoch(trace, epoch), int(trace["edges"])
    targets = Triples(trace["src"][:edges], trace["rel"][:edges], trace["dst"][:edges])
    matrix, _ = neighbourhood_matrix(triples["train"], num_nodes, num_relations)
    overlap = edge_twins(matrix, KnownTriples.from_triples([triples["train"]], num_nodes, num_relations), targets)["best"]
    groups = {"all": np.ones(edges, dtype=bool), "twin": overlap >= TWIN_OVERLAP, "no_twin": overlap < TWIN_OVERLAP}
    out = {"epoch": int(trace["epoch"][position]), "slots": SLOTS, "completeness": completeness(trace), "groups": {name: group_split(trace, position, chosen) for name, chosen in groups.items() if chosen.any()}}
    if ranks is not None:
        reciprocal = reciprocal_ranks(ranks, targets, num_nodes, num_relations)
        for name, group in out["groups"].items():
            group["mrr"] = float(reciprocal[groups[name]].mean())
    return out


def compare(before: dict, after: dict, epochs: tuple[int, int], reciprocal: tuple[np.ndarray, np.ndarray]) -> dict:
    """Which kind's change in credit goes with each edge's change in lead and in reciprocal rank.

    For each kind: its mean change, the share of the variance of the change in
    lead it accounts for (its covariance with the change, over the variance;
    the shares add up to one), and its correlation with the change in
    reciprocal rank.
    """
    edges = int(before["edges"])
    if edges != int(after["edges"]) or not all(np.array_equal(before[k][:edges], after[k][:edges]) for k in ("src", "rel", "dst")):
        raise ValueError("The two traces are not of the same edges")
    tables = []
    for trace, epoch in zip((before, after), epochs):
        lead, has = leads(trace["credit"][at_epoch(trace, epoch)].sum(axis=(2, 3), dtype=np.float64), trace["owner"], edges)
        tables.append((lead, has))
    use = tables[0][1] & tables[1][1]
    change = (tables[1][0] - tables[0][0])[use]
    total = change.sum(axis=1)
    rank_change = (reciprocal[1] - reciprocal[0])[use]
    correlate = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None
    return {
        "edges": int(use.sum()),
        "mean_lead": [float(t[0][use].sum(axis=1).mean()) for t in tables],
        "mrr": [float(r[use].mean()) for r in reciprocal],
        "lead_change_against_rank_change": correlate(total, rank_change),
        "kinds": {kind: {"mean_change": float(change[:, k].mean()), "share_of_variance": float(np.cov(change[:, k], total)[0, 1] / total.var(ddof=1)),
                         "against_rank_change": correlate(change[:, k], rank_change)} for k, kind in enumerate(KINDS)},
    }


def nearest_degree(wanted: np.ndarray, candidates: np.ndarray, degree: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For each wanted node, a candidate whose degree is nearest to its own, no candidate used twice; ties are broken at random."""
    left, out = rng.permutation(candidates), []
    for node in wanted[: len(left)]:
        at = int(np.abs(np.log(degree[left]) - np.log(degree[node])).argmin())
        out.append(left[at])
        left = np.delete(left, at)
    return np.array(out, dtype=np.int64)


def middles(trace: dict, train: Triples, num_nodes: int, top: int = TOP, seed: int = 0) -> dict:
    """How often the far ends of the best edges at a prediction's two ends are joined, against two kinds of control.

    ``random`` takes edges at S and O at random. ``degree`` takes, for each
    best edge, another edge at the same node whose far end has the nearest
    number of training edges, because well-connected nodes are joined more
    often whatever a model does. A target counts when both its ends have at
    least ``2 * top`` edges, so that the controls differ from what they are
    compared with. Edges that join S and O themselves are left out.
    """
    rng = np.random.default_rng(seed)
    linked = np.unique(pair_keys(train.src, train.dst, num_nodes))
    degree = np.bincount(np.concatenate([train.src, train.dst]), minlength=num_nodes)
    block = trace["edge_target"].astype(np.int64) * 2 + trace["edge_end"]
    start = np.searchsorted(block, np.arange(2 * int(trace["edges"]) + 1))
    found = {name: {"joined": [], "same_node": [], "any": []} for name in ("best", "degree", "random")}
    for v in range(int(trace["edges"])):
        ends = (int(trace["src"][v]), int(trace["dst"][v]))
        far = {name: [] for name in found}
        for end, node in enumerate(ends):
            rows = slice(start[2 * v + end], start[2 * v + end + 1])
            held, credit = trace["edge_position"][rows], trace["edge_credit"][rows]
            other = np.where(train.src[held] == node, train.dst[held], train.src[held])
            keep = (other != ends[1 - end]) & (other != node)
            other, credit = other[keep], credit[keep]
            # one entry per far node: its best edge
            order = np.argsort(-credit, kind="stable")
            other = other[order][np.sort(np.unique(other[order], return_index=True)[1])]
            if len(other) < 2 * top:
                break
            far["best"].append(other[:top])
            far["random"].append(rng.choice(other, top, replace=False))
            far["degree"].append(nearest_degree(other[:top], other[top:], degree, rng))
        if len(far["best"]) < 2:
            continue
        for name, (x, s) in far.items():
            a, b = np.repeat(x, top), np.tile(s, top)
            keys = pair_keys(a, b, num_nodes)
            joined = (linked[np.minimum(np.searchsorted(linked, keys), len(linked) - 1)] == keys) & (a != b)
            found[name]["joined"].append(joined.mean())
            found[name]["same_node"].append((a == b).mean())
            found[name]["any"].append(joined.any())
    return {"top": top, "targets": len(found["best"]["any"]),
            **{name: {k: float(np.mean(v)) for k, v in table.items()} | {"joined_se": float(np.std(table["joined"]) / np.sqrt(len(table["joined"])))} for name, table in found.items()}}


def best_epoch(run_dir: Path) -> int:
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    return max(rows, key=lambda row: row["valid"]["mrr"])["epoch"]


def collect(root: Path) -> dict:
    """Every run under ``root`` (laid out as in slurm/hatteras/negative-rules.sh): curve, best epoch, and the MRR of its rank files."""
    out = {"rules": {}, "traces": {}, "robokop": {}, "tuning": {}}
    places = {"rules": ("runs/*/*", lambda run: root / "ranks" / run.parent.name, lambda run, split: run.name + ("" if split == "valid" else "-test")),
              "traces": ("traces/fb_*", lambda run: root / "ranks" / "traces", lambda run, split: f"{run.name}_{split}"),
              "robokop": ("traces/robokop_*", lambda run: root / "ranks" / "robokop", lambda run, split: f"{run.name.removeprefix('robokop_')}_{split}"),
              "tuning": ("tuning/*", lambda run: run, lambda run, split: f"ranks_{split}")}
    for group, (pattern, directory, name) in places.items():
        for run in sorted(root.glob(pattern)):
            rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
            entry = {"epochs": rows[-1]["epoch"], "best_epoch": max((r for r in rows if "valid" in r), key=lambda r: r["valid"]["mrr"])["epoch"],
                     "curve": [[r["epoch"], round(r["valid"]["mrr"], 5)] for r in rows if "valid" in r]}
            for split in ("valid", "test"):
                path = directory(run) / f"{name(run, split)}.json"
                if path.exists():
                    scored = json.loads(path.read_text())
                    entry[split] = {k: scored[k] for k in ("mrr", "hits_at_1", "hits_at_10", "relation_mean_mrr", "num_triples", "epoch")}
            out[group][f"{run.parent.name}/{run.name}" if group == "rules" else run.name] = entry
    counts = root / "ranks" / "robokop"
    out["counts"] = {path.stem.removeprefix("count_"): json.loads(path.read_text()) for path in sorted(counts.glob("count_*.json"))}
    return out


def twin_scores(inputs_dir: Path, ranks: dict[str, Path]) -> dict:
    """The MRR of each rank file on the edges with a twin and on the rest, over the same edges in the same graph."""
    triples, num_nodes, num_relations = load_edges(inputs_dir)
    files = {name: np.load(path) for name, path in ranks.items()}
    first = next(iter(files.values()))
    edges = Triples(*(first[k] for k in ("src", "rel", "dst")))
    rng = np.random.default_rng(0)
    chosen = np.sort(rng.choice(len(edges), size=min(30_000, len(edges)), replace=False))
    matrix, _ = neighbourhood_matrix(triples["train"], num_nodes, num_relations)
    picked = edges.take(chosen)
    overlap = edge_twins(matrix, KnownTriples.from_triples([triples["train"]], num_nodes, num_relations), picked)["best"]
    has = overlap >= TWIN_OVERLAP
    out = {"edges": len(picked), "with_twin": float(has.mean()), "models": {}}
    for name, path in ranks.items():
        reciprocal = reciprocal_ranks(path, picked, num_nodes, num_relations)
        out["models"][name] = {"all": float(reciprocal.mean()), "twin": float(reciprocal[has].mean()), "no_twin": float(reciprocal[~has].mean())}
    return out


def by_cloned_ends(inputs_dir: Path, before: Path, after: dict[str, Path]) -> dict:
    """The mean change in reciprocal rank from ``before`` for each rank file, by how many of an edge's ends have a clone."""
    _, num_nodes, num_relations = load_edges(inputs_dir)
    with np.load(before) as saved:
        edges = Triples(*(saved[k] for k in ("src", "rel", "dst")))
    has_clone = np.zeros(num_nodes, dtype=bool)
    has_clone[np.load(inputs_dir / "clone_of.npy")] = True
    ends = has_clone[edges.src].astype(int) + has_clone[edges.dst]
    start = reciprocal_ranks(before, edges, num_nodes, num_relations)
    out = {"edges": np.bincount(ends, minlength=3).tolist(), "before": [float(start[ends == k].mean()) for k in range(3)], "change": {}}
    for name, path in after.items():
        change = reciprocal_ranks(path, edges, num_nodes, num_relations) - start
        out["change"][name] = [{"mean": float(change[ends == k].mean()), "se": float(change[ends == k].std() / np.sqrt((ends == k).sum()))} for k in range(3)]
    return out


def load_trace(run_dir: Path) -> dict:
    with np.load(run_dir / "trace.npz") as saved:
        return {name: saved[name] for name in saved.files}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Summarise traces of DistMult training")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("split")
    one.add_argument("--inputs-dir", type=Path, required=True)
    one.add_argument("--run", type=Path, required=True)
    one.add_argument("--ranks", type=Path, default=None)
    one.add_argument("--epoch", type=int, default=None, help="by default the best by validation MRR")
    one.add_argument("--middles", action="store_true", help="the run was traced with --single-edges")
    two = commands.add_parser("compare")
    two.add_argument("--inputs-dir", type=Path, required=True, help="the larger graph")
    two.add_argument("--runs", type=Path, nargs=2, required=True)
    two.add_argument("--ranks", type=Path, nargs=2, required=True)
    three = commands.add_parser("collect")
    three.add_argument("--root", type=Path, required=True)
    four = commands.add_parser("twins")
    four.add_argument("--inputs-dir", type=Path, required=True)
    four.add_argument("--ranks", nargs="+", required=True, help="name=ranks.npz")
    five = commands.add_parser("cloned-ends")
    five.add_argument("--inputs-dir", type=Path, required=True, help="the cloned graph")
    five.add_argument("--before", type=Path, required=True, help="ranks on the unchanged graph (.npz)")
    five.add_argument("--ranks", nargs="+", required=True, help="name=ranks.npz")
    for command in (one, two, three, four, five):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command in ("collect", "twins", "cloned-ends"):
        ranks = {name: Path(path) for name, path in (word.split("=", 1) for word in getattr(args, "ranks", []))}
        if args.command == "collect":
            result = collect(args.root)
        else:
            result = twin_scores(args.inputs_dir, ranks) if args.command == "twins" else by_cloned_ends(args.inputs_dir, args.before, ranks)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result) + "\n")
        return
    triples, num_nodes, num_relations = load_edges(args.inputs_dir)
    if args.command == "split":
        trace = load_trace(args.run)
        result = split(trace, args.epoch or best_epoch(args.run), triples, num_nodes, num_relations, args.ranks)
        if args.middles:
            result["middles"] = middles(trace, triples["train"], num_nodes)
    else:
        before, after = (load_trace(run) for run in args.runs)
        edges = int(before["edges"])
        targets = Triples(*(before[k][:edges] for k in ("src", "rel", "dst")))
        result = compare(before, after, tuple(best_epoch(run) for run in args.runs), tuple(reciprocal_ranks(p, targets, num_nodes, num_relations) for p in args.ranks))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
