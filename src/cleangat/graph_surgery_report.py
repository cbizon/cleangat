"""The numbers, figures and page for docs/pilot/graph-surgery.md.

``clones`` reads each FB15k-237 variant that ``cleangat.graph_surgery clone``
wrote, with the per-edge validation ranks of the GAT trained on it and of the
similarity lookup run on it, and writes one JSON. Every variant ranks the
original graph's validation edges against the original graph's candidates,
so the same edge can be followed from variant to variant. For each edge it
finds the best stand-in overlap in the variant (every stand-in compared, as
``cleangat.graph_lookalikes`` does) and whether a clone gave it a stand-in,
then averages each predictor's reciprocal rank over groups of edges.

``write`` draws the figures and the page from that file, from the
``cleangat.graph_lookalikes`` results for each thinned ROBOKOP, and from the
attention measurement (``cleangat.twin_attention``).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.graph_data import KnownTriples, Triples
from cleangat.graph_lookalikes import SIMILARITY_THRESHOLD, SIMILARITY_VARIANT, align_ranks, load_triples, similarity_ranks
from cleangat.lipids import TWIN_OVERLAP, edge_twins, neighbourhood_matrix
from cleangat.no_twins import load_ranks

GROUPS = {
    "all": "every validation edge",
    "twin": "edges with a twin in this variant",
    "no_twin": "edges with no twin in this variant",
    "gained": "edges a clone gave a stand-in",
    "not_gained": "edges no clone gave a stand-in",
    "no_twin_originally": "edges with no twin in the original graph",
    "twin_originally": "edges with a twin in the original graph",
}
PREDICTORS = ("gat", "lookup")


def clone_stand_ins(train: Triples, valid: Triples, clones: np.ndarray, clone_of: np.ndarray, num_nodes: int, num_relations: int) -> np.ndarray:
    """For each validation edge (s, r, o): whether the clone of s has (s', r, o) in training, or the clone of o has (s, r, o')."""
    clone = np.full(num_nodes, -1, dtype=np.int64)
    clone[clone_of] = clones
    known = KnownTriples.from_triples([train], num_nodes, num_relations)
    s_clone, o_clone = clone[valid.src], clone[valid.dst]
    # a node with no clone is looked up as itself, which a held-out edge never matches: the edge is not in training
    by_subject = (s_clone >= 0) & known.contains(np.where(s_clone >= 0, s_clone, valid.src), valid.rel, valid.dst)
    by_object = (o_clone >= 0) & known.contains(valid.src, valid.rel, np.where(o_clone >= 0, o_clone, valid.dst))
    return by_subject | by_object


def tenths(overlap: np.ndarray) -> np.ndarray:
    return np.minimum((overlap * 10).astype(int), 9)


def group_means(reciprocal: dict[str, np.ndarray], masks: dict[str, np.ndarray]) -> dict:
    """Edges, each predictor's MRR and the GAT's lead over the lookup (with its standard error over edges) in each group."""
    out = {}
    for name, mask in masks.items():
        row = {"edges": int(mask.sum())}
        if mask.any():
            row |= {p: float(reciprocal[p][mask].mean()) for p in PREDICTORS}
            lead = (reciprocal["gat"] - reciprocal["lookup"])[mask]
            row |= {"gap": float(lead.mean()), "gap_se": float(lead.std(ddof=1) / np.sqrt(len(lead))) if len(lead) > 1 else None}
        out[name] = row
    return out


def by_tenth(reciprocal: dict[str, np.ndarray], overlap: np.ndarray, mask: np.ndarray | None = None) -> list[dict]:
    """``group_means`` for the edges in each tenth of ``overlap``, optionally only those in ``mask``."""
    which = tenths(overlap)
    mask = np.ones(len(overlap), dtype=bool) if mask is None else mask
    return [{"low": b / 10, "high": (b + 1) / 10} | group_means(reciprocal, {"bin": (which == b) & mask})["bin"] for b in range(10)]


def training_log(run_dir: Path) -> dict:
    """Epochs run, the best epoch by logged validation MRR and its value, and whether the best was within the last tenth of the run."""
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    validated = [row for row in rows if "valid" in row]
    best = max(validated, key=lambda row: row["valid"]["mrr"])
    return {"epochs": len(rows), "best_epoch": best["epoch"], "best_logged_valid_mrr": best["valid"]["mrr"],
            "best_in_last_tenth": bool(best["epoch"] > 0.9 * len(rows)), "seconds_per_epoch": float(np.mean([row["seconds"] for row in rows]))}


def variant(inputs_dir: Path, gat_ranks: Path, lookup_ranks: Path, valid: Triples, original_overlap: np.ndarray | None, num_relations: int) -> tuple[dict, np.ndarray]:
    """One graph's record, and each validation edge's best stand-in overlap in it.

    ``valid`` is the original graph's validation edges, which the variant
    must hold unchanged. ``original_overlap`` is their overlap in the
    original graph, or None when this is the original graph.
    """
    triples = load_triples(inputs_dir)
    num_nodes = np.load(inputs_dir / "node_categories.npy", mmap_mode="r").shape[0]
    held = triples["valid"]
    if not (np.array_equal(held.src, valid.src) and np.array_equal(held.rel, valid.rel) and np.array_equal(held.dst, valid.dst)):
        raise ValueError(f"{inputs_dir} does not hold the original validation edges")
    train = triples["train"]
    matrix, _ = neighbourhood_matrix(train, num_nodes, num_relations)
    overlap = edge_twins(matrix, KnownTriples.from_triples([train], num_nodes, num_relations), valid)["best"]
    cloned = (inputs_dir / "clones.npy").exists()
    gained = np.zeros(len(valid), dtype=bool)
    provenance = {"share": 0.0, "copy": None, "clones": 0}
    if cloned:
        gained = clone_stand_ins(train, valid, np.load(inputs_dir / "clones.npy"), np.load(inputs_dir / "clone_of.npy"), num_nodes, num_relations)
        provenance = {key: value for key, value in json.loads((inputs_dir / "provenance.json").read_text()).items() if key in ("share", "copy", "keep", "clones", "edges_added")}
    original = overlap if original_overlap is None else original_overlap

    reciprocal = {}
    for name, saved in (("gat", load_ranks(gat_ranks)), ("lookup", similarity_ranks(lookup_ranks))):
        rows = align_ranks(saved, valid, num_nodes, num_relations)
        if len(saved["src"]) != len(valid):
            raise ValueError(f"{name}: {len(saved['src'])} edges ranked, {len(valid)} validation edges")
        reciprocal[name] = (1.0 / saved["ranks"]).mean(axis=1)[rows]
    twin = overlap >= TWIN_OVERLAP
    masks = {"all": np.ones(len(valid), dtype=bool), "twin": twin, "no_twin": ~twin, "gained": gained, "not_gained": ~gained,
             "no_twin_originally": original < TWIN_OVERLAP, "twin_originally": original >= TWIN_OVERLAP}
    record = provenance | {
        "inputs_dir": str(inputs_dir), "nodes": int(num_nodes), "train_edges": int(len(train)), "validation_edges": int(len(valid)),
        "twin_share": float(twin.mean()), "median_overlap": float(np.median(overlap)), "no_stand_in": float((overlap == 0).mean()),
        "overlap_shares": (np.bincount(tenths(overlap), minlength=10) / len(valid)).tolist(),
        "groups": group_means(reciprocal, masks),
        "by_overlap": by_tenth(reciprocal, overlap),
        # the edges no clone touched, placed by where they were in the original graph: the same edges at every dose, fewer of them as it rises
        "not_gained_by_original_overlap": by_tenth(reciprocal, original, ~gained),
    }
    return record, overlap


def compute_clones(source: Path, variants: dict[str, Path], ranks_dir: Path, runs_dir: Path, results_dir: Path, original: str, lookup_dir: Path | None = None) -> dict:
    """Every variant's record. ``original`` names the entry of ``variants`` that is the unchanged graph trained with the first seed.

    The model whose ranks are in ``ranks_dir`` is called ``gat`` throughout,
    whatever it is. The lookup's ranks are read from ``lookup_dir``, by
    default the same directory.
    """
    lookup_dir = ranks_dir if lookup_dir is None else lookup_dir
    valid = load_triples(source)["valid"]
    num_relations = len(json.loads((source / "edge_types.json").read_text()))
    out, original_overlap = {}, None
    for name in [original] + [n for n in variants if n != original]:
        record, overlap = variant(variants[name], ranks_dir / f"{name}.npz", lookup_dir / f"{name}-lookup.npz", valid, original_overlap, num_relations)
        if name == original:
            original_overlap = overlap
        record["training"] = training_log(runs_dir / name)
        looked = json.loads((results_dir / f"{name}.json").read_text())
        record["nodes_with_twin"] = looked["node_structure"]["with_twin"]
        record["lookalikes_twin_share"] = looked["held_out"]["with_twin"]
        out[name] = record
        print(name, f"twin share {record['twin_share']:.3f}", {p: round(record["groups"]["all"][p], 3) for p in PREDICTORS}, flush=True)
    return {"source": str(source), "original": original, "lookup": {"variant": SIMILARITY_VARIANT, "threshold": SIMILARITY_THRESHOLD},
            "groups": GROUPS, "variants": out}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Numbers, figures and page for the graph surgery experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    clones = commands.add_parser("clones", help="per-edge comparison of the FB15k-237 variants; run where the inputs and ranks are")
    clones.add_argument("--source", type=Path, required=True, help="the original graph's inputs directory")
    clones.add_argument("--inputs-root", type=Path, required=True, help="holds one inputs directory per cloned variant")
    clones.add_argument("--ranks-dir", type=Path, required=True)
    clones.add_argument("--lookup-dir", type=Path, default=None, help="where the lookup's ranks are, if not in --ranks-dir")
    clones.add_argument("--runs-dir", type=Path, required=True)
    clones.add_argument("--results-dir", type=Path, required=True, help="cleangat.graph_lookalikes results, one per variant")
    clones.add_argument("--originals", nargs="+", required=True, help="names of the runs on the unchanged graph; the first is the reference")
    clones.add_argument("--variants", nargs="+", required=True, help="names of the cloned variants")
    clones.add_argument("--output", type=Path, required=True)
    write = commands.add_parser("write", help="figures and page from the result files")
    write.add_argument("--results-dir", type=Path, required=True, help="clones.json, robokop_<thinning>.json, thin_<thinning>.json, twin_attention.json")
    write.add_argument("--other-graphs", type=Path, required=True, help="data/other_graphs/models of the earlier comparison, for the unchanged graphs")
    write.add_argument("--docs-dir", type=Path, default=Path("docs"))
    args = parser.parse_args(argv)
    if args.command == "clones":
        variants = {name: args.source for name in args.originals} | {name: args.inputs_root / name for name in args.variants}
        result = compute_clones(args.source, variants, args.ranks_dir, args.runs_dir, args.results_dir, args.originals[0], args.lookup_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result) + "\n")
        return
    from cleangat.graph_surgery_page import write_page

    write_page(args.results_dir, args.other_graphs, args.docs_dir)


if __name__ == "__main__":
    main()
