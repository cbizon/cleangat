"""The look-alike structure of any graph in the GAT input format, and how a set of ranks follows it.

This is the ROBOKOP analysis of ``relation_scores``, ``no_twins`` and
``lipids`` made to run on one graph at a time and to write one small JSON, so
that ROBOKOP, Hetionet, PrimeKG and FB15k-237 can be put side by side
(``other_graphs``). It needs no text embeddings and no model, only the edges,
the node table and, optionally, per-edge ranks saved by
``cleangat.evaluate --ranks-output`` or anything that writes the same file.

Terms, all over the training edges only:

  - A node's *neighbourhood* is its set of (relation, direction, neighbour).
  - Two nodes are *look-alikes* (twins) when the Jaccard overlap of their
    neighbourhoods is at least 0.5.
  - A node's *degree* is the number of training edges it is on, which is the
    size of its neighbourhood.
  - A held-out edge ``(s, r, o)`` *has a look-alike* when some other node
    ``s'`` has ``(s', r, o)`` in training and is a look-alike of ``s``, or the
    same on the object side. Its *overlap* is that of its closest stand-in,
    0 when no other node has the edge at all.

Differences from the earlier ROBOKOP pages, so that the graphs are comparable:

  - Every stand-in is compared (``lipids.edge_twins``), where
    ``relation_scores.twin_overlaps`` sampled 20 a side. Sampling misses the
    closest stand-in more often where a node has many, and how many it has
    differs a great deal between graphs.
  - A relation is reported when it has at least ``MIN_RELATION_EDGES``
    validation edges, all of them ranked, where the ROBOKOP page had to work
    from 20,000 sampled edges per epoch.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.features import NodeTable, load_node_table, load_relation_names
from cleangat.graph_data import SPLIT_IDS, KnownTriples, Triples, load_excluded, triples_without_nodes
from cleangat.lipids import TWIN_BINS, TWIN_OVERLAP, duplicate_classes, edge_twins, neighbourhood_matrix, twins
from cleangat.no_twins import by_overlap, load_ranks
from cleangat.relation_scores import rank_correlation
from cleangat.twins import twin_families

MIN_RELATION_EDGES = 50
# The similarity baseline's score used here: the sum of squared overlaps over every look-alike that has the edge,
# with no threshold on the overlap, so nothing about it is tuned to a graph.
SIMILARITY_VARIANT = "sum_squared"
SIMILARITY_THRESHOLD = 0.0
FAMILY_ROWS = 2  # MinHash rows per band for families at 50% overlap, as in the ROBOKOP run thinned at 50%


def load_triples(inputs_dir: Path) -> dict[str, Triples]:
    """The edges of each split, without the text embeddings ``graph_data.load_inputs`` would also read."""
    with np.load(inputs_dir / "edges.npz") as edges:
        src, dst = edges["src"].astype(np.int64), edges["dst"].astype(np.int64)
        rel, split = edges["edge_type"].astype(np.int64), edges["split"]
    return {name: Triples(src[split == i], rel[split == i], dst[split == i]) for name, i in SPLIT_IDS.items()}


def similarity_ranks(path: Path, variant: str = SIMILARITY_VARIANT, threshold: float = SIMILARITY_THRESHOLD) -> dict:
    """One score variant and threshold of a ``cleangat.similarity`` rank file, in the layout ``no_twins.load_ranks`` returns."""
    from cleangat.similarity import GRID, VARIANTS

    with np.load(path) as saved:
        rank = saved["rank"][:, :, VARIANTS.index(variant), GRID.index(threshold)]
        return {"src": saved["src"], "rel": saved["rel"], "dst": saved["dst"], "ranks": rank.astype(np.float64), "rivals": saved["rivals"]}


def twin_distribution(count: np.ndarray) -> dict:
    """How many look-alikes nodes have: the share of nodes in each band, and a few quantiles."""
    edges = [low for low, _ in TWIN_BINS] + [np.inf]
    return {
        "bands": [{"label": label, "share": float(((count >= low) & (count < high)).mean())} for (low, label), high in zip(TWIN_BINS, edges[1:])],
        "median": float(np.median(count)),
        "p90": float(np.quantile(count, 0.9)),
        "p99": float(np.quantile(count, 0.99)),
        "max": int(count.max()),
    }


def describe_members(members: np.ndarray, matrix, codes: np.ndarray, nodes: NodeTable, relation_names: list[str], shown: int = 4) -> dict:
    """What a group of nodes is: its commonest type, a few names, and the edges most of its members have."""
    n = nodes.num_nodes
    types, type_counts = np.unique(nodes.primary_type[members], return_counts=True)
    top = int(np.argmax(type_counts))
    held = np.asarray(matrix[members].sum(axis=0)).ravel()
    common = np.argsort(-held, kind="stable")[:shown]
    return {
        "size": int(len(members)),
        "type": nodes.type_names[types[top]],
        "type_share": float(type_counts[top] / len(members)),
        "median_neighbours": float(np.median(np.diff(matrix.indptr)[members])),
        "examples": [str(nodes.names[members[i]] or nodes.ids[members[i]])[:60] for i in sorted({0, len(members) // 2, len(members) - 1})],
        "shared": [
            {"edge": f"{relation_names[codes[c] // n // 2]} {'to' if (codes[c] // n) % 2 == 0 else 'from'} {nodes.names[codes[c] % n] or nodes.ids[codes[c] % n]}"[:90],
             "share": float(held[c] / len(members))}
            for c in common if held[c] > 0
        ],
    }


def node_structure(train: Triples, nodes: NodeTable, relation_names: list[str], listed: int = 5) -> dict:
    """Look-alikes among nodes: how common, how many per node, by node type, and the largest groups."""
    n = nodes.num_nodes
    matrix, codes = neighbourhood_matrix(train, n, len(relation_names))
    found = twins(matrix, np.arange(n))
    classes = duplicate_classes(matrix)
    class_size = np.bincount(classes)
    has_twin = found["count"] > 0
    by_type = []
    for t, name in enumerate(nodes.type_names):
        member = nodes.primary_type == t
        by_type.append({"type": name, "nodes": int(member.sum()), "with_twin": float(has_twin[member].mean()),
                        "median_twins": float(np.median(found["count"][member])), "max_twins": int(found["count"][member].max())})
    families = twin_families(train, n, threshold=TWIN_OVERLAP, rows=FAMILY_ROWS)
    family_size = np.bincount(families)
    return {
        "nodes": n,
        "nodes_with_training_edges": int((np.diff(matrix.indptr) > 0).sum()),
        "with_twin": float(has_twin.mean()),
        "with_exact_duplicate": float((class_size[classes] > 1).mean()),
        "twin_counts": twin_distribution(found["count"]),
        "by_type": sorted(by_type, key=lambda row: -row["nodes"]),
        "largest_duplicate_sets": [
            describe_members(np.flatnonzero(classes == c), matrix, codes, nodes, relation_names)
            for c in np.argsort(-class_size, kind="stable")[:listed] if class_size[c] > 1
        ],
        "families": {
            "definition": f"connected groups of nodes with at least {TWIN_OVERLAP:.0%} overlap and at least 5 neighbours each (cleangat.twins)",
            "count": int((family_size > 1).sum()),
            "nodes_in_a_family": float((family_size[families] > 1).mean()),
            "largest": [
                describe_members(np.flatnonzero(families == f), matrix, codes, nodes, relation_names)
                for f in np.argsort(-family_size, kind="stable")[:listed] if family_size[f] > 1
            ],
        },
    }


def held_out_sample(valid: Triples, num_relations: int, rng: np.random.Generator, sample: int, per_relation: int) -> tuple[np.ndarray, np.ndarray]:
    """Validation edges to compare: a uniform sample, plus up to ``per_relation`` more from each supported relation.

    Returns the sorted indices of all of them and which belong to the uniform
    sample. Within one relation the union is still a uniform draw of its edges.
    """
    uniform = rng.choice(len(valid), size=min(sample, len(valid)), replace=False)
    picked = [uniform]
    counts = np.bincount(valid.rel, minlength=num_relations)
    for r in np.flatnonzero(counts >= MIN_RELATION_EDGES):
        edges = np.flatnonzero(valid.rel == r)
        picked.append(rng.choice(edges, size=min(per_relation, len(edges)), replace=False))
    chosen = np.unique(np.concatenate(picked))
    return chosen, np.isin(chosen, uniform)


def align_ranks(ranks: dict, edges: Triples, num_nodes: int, num_relations: int) -> np.ndarray:
    """For each of ``edges``, its row in a rank file; every edge must have been ranked exactly once."""
    key = lambda s, r, o: (s.astype(np.int64) * num_relations + r) * num_nodes + o
    ranked = key(ranks["src"], ranks["rel"], ranks["dst"])
    order = np.argsort(ranked, kind="stable")
    if len(ranked) > 1 and (np.diff(ranked[order]) == 0).any():
        raise ValueError("The rank file ranks an edge twice")
    wanted = key(edges.src, edges.rel, edges.dst)
    at = np.minimum(np.searchsorted(ranked[order], wanted), len(ranked) - 1)
    if (ranked[order][at] != wanted).any():
        raise ValueError(f"{int((ranked[order][at] != wanted).sum())} sampled edges are not in the rank file")
    return order[at]


DEGREE_ENDS = ("lower", "higher")  # an edge has two endpoints; each is reported by the degree of the less and of the more connected one


def edge_degrees(matrix, edges: Triples) -> dict[str, np.ndarray]:
    """For each edge, the training degree (number of training edges) of its less and of its more connected endpoint."""
    degree = np.diff(matrix.indptr)
    ends = np.stack([degree[edges.src], degree[edges.dst]])
    return {"lower": ends.min(axis=0), "higher": ends.max(axis=0)}


def by_degree(degree: np.ndarray, overlap: np.ndarray, reciprocal: np.ndarray | None = None) -> list[dict]:
    """Edges in bins of degree that double in width (0, 1, 2 to 3, 4 to 7, ...); empty bins are left out.

    Without ``reciprocal``: how close the best stand-in is in each bin. With
    it: the MRR in each bin, over all its edges and over those with and
    without a twin, so degree can be told apart from overlap.
    """
    which = np.where(degree > 0, np.floor(np.log2(np.maximum(degree, 1))).astype(int) + 1, 0)
    rows = []
    for b in np.unique(which):
        of_bin = which == b
        row = {"low": int(2 ** (b - 1)) if b else 0, "high": int(2**b) if b else 1, "edges": int(of_bin.sum())}
        twin = overlap[of_bin] >= TWIN_OVERLAP
        if reciprocal is None:
            q25, median, q75 = np.quantile(overlap[of_bin], [0.25, 0.5, 0.75])
            row |= {"median_overlap": float(median), "q25_overlap": float(q25), "q75_overlap": float(q75), "twin_share": float(twin.mean())}
        else:
            values = reciprocal[of_bin]
            row |= {"mrr": float(values.mean()), "edges_with_twin": int(twin.sum()), "mrr_with_twin": float(values[twin].mean()) if twin.any() else None,
                    "mrr_without_twin": float(values[~twin].mean()) if (~twin).any() else None}
        rows.append(row)
    return rows


def scores(ranks: dict, valid: Triples, chosen: np.ndarray, uniform: np.ndarray, overlap: np.ndarray, relations: list[dict], num_nodes: int, num_relations: int,
           degrees: dict[str, np.ndarray] | None = None) -> dict:
    """How one set of ranks follows the look-alike structure: per relation, per edge, by overlap and, given ``degrees``, by degree."""
    reciprocal = (1.0 / ranks["ranks"]).mean(axis=1)  # one number per edge: the mean over its object rank and its subject rank
    rows = align_ranks(ranks, valid.take(chosen), num_nodes, num_relations)
    per_edge, has_twin = reciprocal[rows][uniform], overlap[uniform] >= TWIN_OVERLAP
    nothing = overlap[uniform] == 0  # no other node has the edge at all, so there is nothing to copy from
    per_relation = {r["id"]: float(reciprocal[ranks["rel"] == r["id"]].mean()) for r in relations}
    rivals = {r["id"]: float(ranks["rivals"][ranks["rel"] == r["id"]].mean()) for r in relations}
    mrr = np.array([per_relation[r["id"]] for r in relations])
    # A rank correlation over fewer than three relations says nothing; report none.
    correlate = lambda key: rank_correlation(np.array([r[key] for r in relations]), mrr) if len(relations) >= 3 else None
    of_degree = {} if degrees is None else {
        "by_degree": {end: by_degree(degrees[end][uniform], overlap[uniform], per_edge) for end in DEGREE_ENDS},
        "correlation_per_edge_with_degree": {end: rank_correlation(degrees[end][uniform].astype(float), per_edge) for end in DEGREE_ENDS},
    }
    return of_degree | {
        "ranked_edges": int(len(reciprocal)),
        "mrr": float(reciprocal.mean()),
        "hits_at_1": float((ranks["ranks"] <= 1).mean()),
        "hits_at_10": float((ranks["ranks"] <= 10).mean()),
        "relation_mean_mrr": float(mrr.mean()) if len(mrr) else None,
        "per_relation_mrr": {str(k): v for k, v in per_relation.items()},
        "per_relation_rivals": {str(k): v for k, v in rivals.items()},
        "correlation_with_twin_share": correlate("twin_share"),
        "correlation_with_train_edges": correlate("train_edges"),
        "sample_mrr": float(per_edge.mean()),
        "mrr_with_twin": float(per_edge[has_twin].mean()) if has_twin.any() else None,
        "mrr_without_twin": float(per_edge[~has_twin].mean()) if (~has_twin).any() else None,
        "edges_no_stand_in": int(nothing.sum()),
        "mrr_no_stand_in": float(per_edge[nothing].mean()) if nothing.any() else None,
        "correlation_per_edge": rank_correlation(overlap[uniform], per_edge),
        "by_overlap": by_overlap(overlap[uniform], per_edge),
    }


def overlap_ignoring_direction(train: Triples, sampled: Triples, num_nodes: int, num_relations: int, relations: np.ndarray) -> np.ndarray:
    """Best stand-in overlap of each sampled edge when edges of ``relations`` have no direction.

    A graph whose undirected edges had to be pointed some way (PrimeKG's
    between two nodes of one type, Hetionet's gene - interacts - gene) can make
    two nodes with the same neighbour look different, because one is the
    subject of its edge and the other the object. Here such an edge puts the
    neighbour in both nodes' neighbourhoods in the same way, and counts for a
    stand-in whichever way it points.
    """
    undirected = np.isin(train.rel, relations)
    # Listing an undirected edge both ways and keeping only what its subject sees leaves one entry per neighbour.
    src, rel, dst = (np.concatenate([a, b[undirected]]) for a, b in ((train.src, train.dst), (train.rel, train.rel), (train.dst, train.src)))
    both_ways = Triples(src, rel, dst)
    matrix, codes = neighbourhood_matrix(both_ways, num_nodes, num_relations)
    direction, relation = codes // num_nodes % 2, codes // num_nodes // 2
    matrix = matrix[:, np.flatnonzero((direction == 0) | ~np.isin(relation, relations))].tocsr()
    matrix.sort_indices()
    return edge_twins(matrix, KnownTriples.from_triples([both_ways], num_nodes, num_relations), sampled)["best"]


def compute(inputs_dir: Path, ranks: dict[str, Path], seed: int = 0, sample: int = 30_000, per_relation: int = 300, with_nodes: bool = True,
            similarity: dict[str, Path] | None = None, exclude_nodes: Path | None = None, undirected: list[str] | None = None) -> dict:
    """Everything for one graph. ``ranks`` are GAT rank files by name; ``similarity`` are similarity-baseline rank files by name.

    ``exclude_nodes`` is a file of nodes to leave out of the graph first, with
    every edge that touches one, as ``cleangat.train --exclude-nodes`` does.
    ``undirected`` names relations whose direction means nothing; the share of
    edges with a twin is then also given with their direction ignored.
    """
    triples = load_triples(inputs_dir)
    nodes = load_node_table(inputs_dir)
    relation_names = load_relation_names(inputs_dir)
    n, num_relations = nodes.num_nodes, len(relation_names)
    if exclude_nodes is not None:
        triples = triples_without_nodes(triples, load_excluded(exclude_nodes, n), n, num_relations)
    train, valid = triples["train"], triples["valid"]
    rng = np.random.default_rng(seed)

    matrix, _ = neighbourhood_matrix(train, n, num_relations)
    known = KnownTriples.from_triples([train], n, num_relations)
    chosen, uniform = held_out_sample(valid, num_relations, rng, sample, per_relation)
    found = edge_twins(matrix, known, valid.take(chosen))
    overlap = found["best"]
    degrees = edge_degrees(matrix, valid.take(chosen))
    train_counts = np.bincount(train.rel, minlength=num_relations)
    valid_counts = np.bincount(valid.rel, minlength=num_relations)
    relations = []
    for r in np.flatnonzero(valid_counts >= MIN_RELATION_EDGES):
        of_relation = valid.rel[chosen] == r
        relations.append({
            "id": int(r), "name": relation_names[r], "train_edges": int(train_counts[r]), "valid_edges": int(valid_counts[r]),
            "compared": int(of_relation.sum()), "twin_share": float((overlap[of_relation] >= TWIN_OVERLAP).mean()),
            "median_overlap": float(np.median(overlap[of_relation])),
        })
    out = {
        "inputs_dir": str(inputs_dir),
        "nodes": n,
        "relations": num_relations,
        "edges": {name: len(t) for name, t in triples.items()},
        "relations_reported": relations,
        "reported_share_of_valid": float(valid_counts[valid_counts >= MIN_RELATION_EDGES].sum() / len(valid)),
        "held_out": {
            "sampled": int(uniform.sum()),
            "with_twin": float((overlap[uniform] >= TWIN_OVERLAP).mean()),
            "with_no_stand_in": float((overlap[uniform] == 0).mean()),
            "median_overlap": float(np.median(overlap[uniform])),
            "median_twins_per_edge": float(np.median(found["count"][uniform])),
            "by_overlap": [{k: row[k] for k in ("low", "high", "edges")} for row in by_overlap(overlap[uniform], np.zeros(int(uniform.sum())))],
            "by_degree": {end: by_degree(degrees[end][uniform], overlap[uniform]) for end in DEGREE_ENDS},
            "correlation_overlap_with_degree": {end: rank_correlation(degrees[end][uniform].astype(float), overlap[uniform]) for end in DEGREE_ENDS},
        },
    }
    if undirected:
        unknown = sorted(set(undirected) - set(relation_names))
        if unknown:
            raise ValueError(f"Not relations of this graph: {unknown}")
        ids = np.array([relation_names.index(name) for name in undirected])
        ignoring = overlap_ignoring_direction(train, valid.take(chosen[uniform]), n, num_relations, ids)
        out["held_out"]["ignoring_direction"] = {
            "relations": undirected, "share_of_train": float(np.isin(train.rel, ids).mean()),
            "with_twin": float((ignoring >= TWIN_OVERLAP).mean()), "with_no_stand_in": float((ignoring == 0).mean()), "median_overlap": float(np.median(ignoring)),
        }
    loaded = {name: load_ranks(path) for name, path in ranks.items()} | {name: similarity_ranks(path) for name, path in (similarity or {}).items()}
    out["scores"] = {name: scores(saved, valid, chosen, uniform, overlap, relations, n, num_relations, degrees) for name, saved in loaded.items()}
    if with_nodes:
        out["node_structure"] = node_structure(train, nodes, relation_names)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Look-alike structure of a graph in the GAT input format, and how saved ranks follow it")
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--ranks", nargs="*", default=[], metavar="NAME=PATH", help="per-edge validation ranks, as cleangat.evaluate --ranks-output writes them")
    parser.add_argument("--similarity", nargs="*", default=[], metavar="NAME=PATH",
                        help=f"rank files from cleangat.similarity merge; the {SIMILARITY_VARIANT} score at threshold {SIMILARITY_THRESHOLD} is read")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=30_000, help="validation edges in the uniform sample")
    parser.add_argument("--per-relation", type=int, default=300, help="further validation edges compared per relation")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exclude-nodes", type=Path, default=None, help="a .npy of node indices to leave out of the graph, with their edges")
    parser.add_argument("--skip-nodes", action="store_true", help="leave out the node-level structure, which compares every node with every other")
    parser.add_argument("--undirected", nargs="*", default=[], metavar="RELATION",
                        help="relations whose direction means nothing: also report how many held-out edges have a twin when it is ignored")
    args = parser.parse_args(argv)
    named = {"ranks": {}, "similarity": {}}
    for kind in named:
        for item in getattr(args, kind):
            name, _, path = item.partition("=")
            if not name or not path:
                raise ValueError(f"--{kind} takes NAME=PATH, got {item!r}")
            named[kind][name] = Path(path)
    result = compute(args.inputs_dir, named["ranks"], args.seed, args.sample, args.per_relation, with_nodes=not args.skip_nodes, similarity=named["similarity"],
                     exclude_nodes=args.exclude_nodes, undirected=args.undirected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k in ("nodes", "relations", "edges", "held_out")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
