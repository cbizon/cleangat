"""The middle-edge test on the four saved TracIn results (``cleangat.middle_edge`` explains the test).

The saved files list, for one predicted edge each, training edges with TracIn
scores. The model, code and training graph behind them were not kept, so the
graph the far nodes are joined in is a stand-in:

  - every edge of our filtered ROBOKOP 1.0.5 graph (``gat_inputs_mf1_subclass_reduced``,
    all three splits), matched by CURIE. It applies the same filter set as the
    graph the TracIn work used (SimplePredictions' ``multi_filter_1``) to a later
    ROBOKOP build;
  - plus every edge listed in the file itself.

A file's own rows are its scored edges. The candidates for the controls at S
are those rows plus every stand-in edge at S (unscored, so never in a top
list), and likewise at O. Relations are matched on the Biolink predicate
without qualifiers (``affects:abundance`` and ``affects`` are both
``affects``), since the file's predicate ids do not map onto ours.

Coverage is reported against the stand-in and against the full ROBOKOP 1.0.5
dump (``robokop_1.0.5_pairs.tsv.gz``: subject, predicate, object per line).
"""

import argparse
import csv
import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cleangat import middle_edge as me
from cleangat.features import load_node_table, load_relation_names
from cleangat.graph_data import Triples
from cleangat.lipids import neighbourhood_matrix

PATHS_SHOWN = 10
PATH_TOP = 20


@dataclass(frozen=True)
class Saved:
    name: str
    s: str
    o: str
    s_label: str
    o_label: str
    relation: str
    head: np.ndarray  # object: CURIEs
    tail: np.ndarray
    predicate: np.ndarray  # object: Biolink predicate without prefix
    score: np.ndarray
    labels: dict[str, str]
    rows: int  # before duplicates were merged


def base_predicate(name: str) -> str:
    return name.removeprefix("biolink:").split(":", 1)[0]


def load_saved(path: Path) -> Saved:
    """One saved result; a training edge listed more than once (scores differ by about 1e-7) keeps its largest score."""
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} has no rows")
    first = rows[0]
    if len({(r["TestHead"], r["TestRel"], r["TestTail"]) for r in rows}) != 1:
        raise ValueError(f"{path} holds more than one prediction")
    best: dict[tuple[str, str, str], float] = {}
    labels = {first["TestHead"]: first["TestHead_label"], first["TestTail"]: first["TestTail_label"]}
    for r in rows:
        key = (r["TrainHead"], base_predicate(r["TrainRel_label"]), r["TrainTail"])
        best[key] = max(best.get(key, -np.inf), float(r["TracInScore"]))
        labels[r["TrainHead"]], labels[r["TrainTail"]] = r["TrainHead_label"], r["TrainTail_label"]
    keys = list(best)
    return Saved(path.stem, first["TestHead"], first["TestTail"], first["TestHead_label"], first["TestTail_label"], base_predicate(first["TestRel_label"]),
                 np.array([k[0] for k in keys], dtype=object), np.array([k[2] for k in keys], dtype=object), np.array([k[1] for k in keys], dtype=object),
                 np.array([best[k] for k in keys]), labels, len(rows))


@dataclass(frozen=True)
class StandIn:
    ids: list[str]
    index: dict[str, int]
    names: list[str]
    predicates: list[str]
    src: np.ndarray
    rel: np.ndarray  # index into predicates
    dst: np.ndarray
    graph_edges: int  # how many of the edges come from our graph; the rest are from the files
    graph_nodes: int  # how many of the nodes are our graph's; the rest appear only in the files


def stand_in(inputs_dir: Path, saved: list[Saved]) -> StandIn:
    """Our graph's edges in every split, plus the files' edges, over one node index (our nodes first)."""
    nodes = load_node_table(inputs_dir)
    ids, names = list(nodes.ids), list(nodes.names)
    index = {node: i for i, node in enumerate(ids)}
    predicates = sorted({base_predicate(n) for n in load_relation_names(inputs_dir)} | {p for s in saved for p in s.predicate})
    pred_at = {p: i for i, p in enumerate(predicates)}
    ours = [pred_at[base_predicate(n)] for n in load_relation_names(inputs_dir)]
    with np.load(inputs_dir / "edges.npz") as z:
        src, dst, rel = z["src"].astype(np.int64), z["dst"].astype(np.int64), np.array(ours, dtype=np.int64)[z["edge_type"]]
    extra_src, extra_rel, extra_dst = [], [], []
    for s in saved:
        for node in np.concatenate([s.head, s.tail, [s.s, s.o]]):
            if node not in index:
                index[node] = len(ids)
                ids.append(node)
                names.append(s.labels.get(node, node))
        extra_src += [index[h] for h in s.head]
        extra_dst += [index[t] for t in s.tail]
        extra_rel += [pred_at[p] for p in s.predicate]
    return StandIn(ids, index, names, predicates, np.concatenate([src, extra_src]).astype(np.int64), np.concatenate([rel, extra_rel]).astype(np.int64),
                   np.concatenate([dst, extra_dst]).astype(np.int64), len(src), nodes.num_nodes)


def pair_keys(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    return np.minimum(a, b) * n + np.maximum(a, b)


def dump_pairs(dump: Path, wanted: set[str]) -> set[tuple[str, str]]:
    """Unordered node pairs of the dump whose two ends are both in ``wanted``."""
    found = set()
    with gzip.open(dump, "rt") as handle:
        for line in handle:
            subject, _, rest = line.partition("\t")
            if subject not in wanted:
                continue
            obj = rest.rstrip("\n").rpartition("\t")[2]
            if obj in wanted:
                found.add((min(subject, obj), max(subject, obj)))
    return found


def coverage(s: Saved, graph: StandIn, dump_found: set[tuple[str, str]] | None) -> dict:
    n = len(graph.ids)
    ours = np.unique(pair_keys(graph.src[: graph.graph_edges], graph.dst[: graph.graph_edges], n))
    nodes = set(s.head) | set(s.tail)
    ours_nodes = set(graph.ids[: graph.graph_nodes])
    keys = pair_keys(np.array([graph.index[h] for h in s.head]), np.array([graph.index[t] for t in s.tail]), n)
    out = {"edges": int(len(s.score)), "rows": s.rows, "nodes": len(nodes), "nodes_in_graph": float(np.mean([x in ours_nodes for x in nodes])),
           "edges_in_graph": float(np.isin(keys, ours).mean())}
    if dump_found is not None:
        out["edges_in_dump"] = float(np.mean([(min(h, t), max(h, t)) in dump_found for h, t in zip(s.head, s.tail)]))
    return out


def unrelated_scores(s: Saved, graph: StandIn, adj, si: int, oi: int) -> dict:
    """Among the file's rows that share neither node nor relation with the prediction: do possible middle edges score higher?"""
    h = np.array([graph.index[x] for x in s.head])
    t = np.array([graph.index[x] for x in s.tail])
    rel = np.array([graph.predicates.index(p) for p in s.predicate])
    kinds = me.edge_kinds(h, rel, t, si, oi, graph.predicates.index(s.relation))
    middle = me.middle_edges(h, t, adj, si, oi)
    near = np.zeros(adj.shape[0], dtype=bool)
    near[np.concatenate([adj[si].indices, adj[oi].indices])] = True
    unrelated = kinds == 3
    u_score, u_middle, u_near = s.score[unrelated], middle[unrelated], (near[h] | near[t])[unrelated]
    order = np.argsort(-u_score)
    bins = np.array_split(order, 10) if len(order) >= 10 else []  # deciles only when every one has an edge
    return {
        "kinds": {label: {"edges": int((kinds == k).sum()), "max": float(s.score[kinds == k].max()) if (kinds == k).any() else None,
                          "median": float(np.median(s.score[kinds == k])) if (kinds == k).any() else None}
                  for k, label in enumerate(("head", "tail", "relation_only", "unrelated"))},
        "unrelated_middle": int(u_middle.sum()),
        "middle_auc": me.auc(u_score[u_middle], u_score[~u_middle]),
        "near_auc": me.auc(u_score[u_near], u_score[~u_near]),
        "middle_share_by_decile": [float(u_middle[b].mean()) for b in bins],
        "near_share_by_decile": [float(u_near[b].mean()) for b in bins],
        "middle_share_top1000": float(u_middle[order[:1000]].mean()),
        "near_share_top1000": float(u_near[order[:1000]].mean()),
        "negative_share": float((u_score < 0).mean()),
    }


def relations_between(graph: StandIn, a: int, b: int) -> list[str]:
    m = ((graph.src == a) & (graph.dst == b)) | ((graph.src == b) & (graph.dst == a))
    return sorted({graph.predicates[r] + ("" if graph.src[i] == a else " (reversed)") for i, r in zip(np.flatnonzero(m), graph.rel[m])})


def completed_paths(s: Saved, graph: StandIn, adj, si: int, oi: int, top: int = PATH_TOP, shown: int = PATHS_SHOWN) -> list[dict]:
    """The best S - x - S' - O (and S - x - O) paths through the top far nodes, ranked by the sum of the two ranks."""
    h = np.array([graph.index[x] for x in s.head])
    t = np.array([graph.index[x] for x in s.tail])
    rel = np.array([graph.predicates.index(p) for p in s.predicate])
    head, tail = me.side(si, h, rel, t, s.score, {oi}), me.side(oi, h, rel, t, s.score, {si})
    cats = me.join_categories(adj, head.far[:top], tail.far[:top], (si, oi))
    found = []
    for i, j in zip(*np.nonzero(cats <= me.CATEGORIES.index("linked"))):
        x, y = int(head.far[i]), int(tail.far[j])
        found.append({
            "rank_sum": int(i + j), "x_rank": int(i), "y_rank": int(j), "kind": me.CATEGORIES[cats[i, j]],
            "s_x": relations_between(graph, si, x), "x": graph.names[x], "x_id": graph.ids[x], "x_score": float(head.score[i]),
            "x_y": relations_between(graph, x, y) if x != y else [], "y": graph.names[y], "y_id": graph.ids[y],
            "y_o": relations_between(graph, y, oi), "y_score": float(tail.score[j]),
        })
    return sorted(found, key=lambda p: (p["rank_sum"], p["x_rank"]))[:shown]


def compute(files: list[Path], inputs_dir: Path, dump: Path | None, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    saved = [load_saved(f) for f in files]
    graph = stand_in(inputs_dir, saved)
    adj = me.adjacency(graph.src, graph.dst, len(graph.ids))
    typed = neighbourhood_matrix(Triples(graph.src, graph.rel, graph.dst), len(graph.ids), len(graph.predicates))[0]
    degree = me.degrees(adj)
    found = dump_pairs(dump, {x for s in saved for x in set(s.head) | set(s.tail)}) if dump is not None else None
    out = {"stand_in_edges": int(graph.graph_edges), "file_edges": int(len(graph.src) - graph.graph_edges), "hub_degree": me.HUB_DEGREE,
           "hubs": int((degree >= me.HUB_DEGREE).sum()), "ks": list(me.KS), "control_draws": me.CONTROL_DRAWS, "predictions": []}
    for s in saved:
        si, oi = graph.index[s.s], graph.index[s.o]
        h = np.array([graph.index[x] for x in s.head])
        t = np.array([graph.index[x] for x in s.tail])
        rel = np.array([graph.predicates.index(p) for p in s.predicate])
        # unscored stand-in edges at S and O join the candidates, ranked after every scored one
        at = np.flatnonzero(np.isin(graph.src, [si, oi]) | np.isin(graph.dst, [si, oi]))
        src = np.concatenate([h, graph.src[at]])
        dst = np.concatenate([t, graph.dst[at]])
        rels = np.concatenate([rel, graph.rel[at]])
        score = np.concatenate([s.score, np.full(len(at), -np.inf)])
        entry = me.read_prediction(adj, typed, degree, si, graph.predicates.index(s.relation), oi, src, rels, dst, score, rng)
        entry.update({"name": s.name, "s_id": s.s, "o_id": s.o, "s_label": s.s_label, "o_label": s.o_label, "relation": s.relation,
                      "coverage": coverage(s, graph, found), "unrelated": unrelated_scores(s, graph, adj, si, oi),
                      "paths": completed_paths(s, graph, adj, si, oi),
                      "scored_head_far": int(len(me.side(si, h, rel, t, s.score, {oi}).far)),
                      "scored_tail_far": int(len(me.side(oi, h, rel, t, s.score, {si}).far))})
        out["predictions"].append(entry)
    out["shared_edges"] = shared_edges(saved)
    return out


def shared_edges(saved: list[Saved]) -> list[dict]:
    """For each pair of files: how many training edges both list, and how alike their scores are on those edges."""
    from scipy.stats import pearsonr, spearmanr

    out = []
    for i in range(len(saved)):
        for j in range(i + 1, len(saved)):
            a = {k: v for k, v in zip(zip(saved[i].head, saved[i].predicate, saved[i].tail), saved[i].score)}
            pairs = [(a[k], v) for k, v in zip(zip(saved[j].head, saved[j].predicate, saved[j].tail), saved[j].score) if k in a]
            entry = {"a": saved[i].name, "b": saved[j].name, "shared": len(pairs)}
            if len(pairs) > 2:
                x, y = np.array(pairs).T
                entry |= {"pearson": float(pearsonr(x, y)[0]), "spearman": float(spearmanr(x, y)[0])}
            out.append(entry)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="The middle-edge test on saved TracIn results")
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--inputs-dir", type=Path, required=True, help="our graph in the GAT input format, with nodes.tsv and edge_types.json")
    parser.add_argument("--dump", type=Path, default=None, help="subject/predicate/object lines of the full ROBOKOP dump, gzipped, for coverage")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    result = compute(args.files, args.inputs_dir, args.dump, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
