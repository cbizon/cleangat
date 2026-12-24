"""Merge nodes the graph cannot tell apart, and write model inputs for the merged graph.

Many nodes have exactly the same edges as other nodes: one set of 11,527
lipid chemicals shares a single neighbourhood (``docs/pilot/lipids.md``).
A graph model gives such nodes the same neighbourhood messages, so they
differ only in their own text. They count many times over in every
statistic of a layer, in the loss, and in the held-out edges.

This builds the graph with one node per distinct neighbourhood:

  - **Which nodes merge** (``merge_classes``). Two nodes merge when they
    have the same category flags and the same set of (relation, direction,
    neighbour) over all edges. One pass is enough: if merging p with q
    made u and v identical, u would be a neighbour of p and so, p and q
    having the same edges, of q as well, and u and v were identical already.
  - **What a merged node is** (``write_merged``). It keeps the identifier,
    name, text and category flags of its first member, and its text
    embedding is the mean of its members' embeddings. Parallel edges
    collapse to one. The train/validation/test split is drawn again by node
    pair, with the original seed and fractions, because copies of one edge
    could sit in different splits.

Nothing a graph model could use is lost: merged nodes had the same edges, so
only their names and text differed.
"""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

from cleangat.gat_inputs import SPLITS, split_by_pair
from cleangat.graph_data import Triples
from cleangat.lipids import duplicate_classes, neighbourhood_matrix

LISTED = 12


def in_first_seen_order(keys: np.ndarray) -> np.ndarray:
    """A group number per row of ``keys`` (equal rows share one), numbered by each group's first row."""
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(len(first))
    return rank[inverse.ravel()]


def merge_classes(edges: Triples, categories: np.ndarray, num_relations: int) -> np.ndarray:
    """The merged node of every node. Merged nodes are numbered by their first member, so a graph with no duplicates comes back unchanged."""
    matrix, _ = neighbourhood_matrix(edges, len(categories), num_relations)
    return in_first_seen_order(np.column_stack([duplicate_classes(matrix), in_first_seen_order(categories)]))


def merged_edges(edges: Triples, classes: np.ndarray, num_relations: int) -> Triples:
    """The edges between merged nodes, each distinct (subject, relation, object) once, in the input builder's order."""
    count = int(classes.max()) + 1
    key = np.unique((classes[edges.src] * num_relations + edges.rel) * count + classes[edges.dst])
    return Triples(key // count // num_relations, (key // count) % num_relations, key % count)


def mean_over_members(values: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Per merged node, the mean of its members' rows of ``values``, in float32."""
    count = int(classes.max()) + 1
    size = np.bincount(classes, minlength=count)
    average = sparse.csr_matrix((1.0 / size[classes], (classes, np.arange(len(classes)))), shape=(count, len(classes)), dtype=np.float32)
    return average @ np.asarray(values, dtype=np.float32)


def write_merged(inputs_dir: Path, output_dir: Path) -> dict:
    """Write the merged graph's inputs to ``output_dir`` (which must not exist) and return a report of what changed."""
    provenance = json.loads((inputs_dir / "provenance.json").read_text())
    with np.load(inputs_dir / "edges.npz") as saved:
        edges = Triples(saved["src"].astype(np.int64), saved["edge_type"].astype(np.int64), saved["dst"].astype(np.int64))
    categories = np.load(inputs_dir / "node_categories.npy")
    relation_names = [entry["name"] for entry in json.loads((inputs_dir / "edge_types.json").read_text())]
    num_relations = len(relation_names)

    classes = merge_classes(edges, categories, num_relations)
    count = int(classes.max()) + 1
    size = np.bincount(classes, minlength=count)
    first_member = np.full(count, len(classes), dtype=np.int64)
    np.minimum.at(first_member, classes, np.arange(len(classes)))
    merged = merged_edges(edges, classes, num_relations)
    loops_before, loops_after = int((edges.src == edges.dst).sum()), int((merged.src == merged.dst).sum())
    if loops_after > loops_before:
        raise ValueError(f"Merging made {loops_after - loops_before} edges from a node to itself")

    output_dir.mkdir(parents=True, exist_ok=False)
    lines = (inputs_dir / "nodes.tsv").read_text().split("\n")
    header, rows = lines[0], [line.split("\t", 3) for line in lines[1:] if line]
    if len(rows) != len(classes):
        raise ValueError(f"nodes.tsv has {len(rows)} nodes, node_categories has {len(classes)}")
    with open(output_dir / "nodes.tsv", "w") as out:
        out.write(header + "\n")
        for new, old in enumerate(first_member):
            out.write("\t".join([str(new), *rows[old][1:]]) + "\n")
    texts = (inputs_dir / "node_text.jsonl").read_bytes().split(b"\n")
    with open(output_dir / "node_text.jsonl", "wb") as out:
        for old in first_member:
            out.write(texts[old] + b"\n")
    np.save(output_dir / "node_categories.npy", categories[first_member])
    np.save(output_dir / "merge_map.npy", classes.astype(np.int32))  # original node -> merged node
    shutil.copy(inputs_dir / "categories.json", output_dir / "categories.json")

    fractions = (provenance["split"]["valid_fraction"], provenance["split"]["test_fraction"])
    split = split_by_pair(merged.src, merged.dst, count, fractions, provenance["split"]["seed"])
    np.savez(output_dir / "edges.npz", src=merged.src.astype(np.int32), dst=merged.dst.astype(np.int32), edge_type=merged.rel.astype(np.int32), split=split)
    relation_counts = np.bincount(merged.rel, minlength=num_relations)
    (output_dir / "edge_types.json").write_text(
        json.dumps([{"name": name, "count": int(c)} for name, c in zip(relation_names, relation_counts)], indent=1) + "\n")

    embedding = json.loads((inputs_dir / "text_embeddings.json").read_text())
    text = mean_over_members(np.load(inputs_dir / "text_embeddings.npy", mmap_mode="r"), classes)
    np.save(output_dir / "text_embeddings.npy", text.astype(np.float16))
    (output_dir / "text_embeddings.json").write_text(
        json.dumps({**embedding, "shape": list(text.shape), "merged": "mean of the embeddings of each merged node's members"}, indent=2) + "\n")

    types = np.array([row[2] for row in rows], dtype=object)
    train_nodes = np.zeros(count, dtype=bool)
    train_nodes[merged.src[split == 0]] = True
    train_nodes[merged.dst[split == 0]] = True
    largest = np.argsort(-size, kind="stable")[:LISTED]
    members_of = {int(c): np.flatnonzero(classes == c) for c in largest}
    report = {
        "merged_from": str(inputs_dir),
        "nodes_before": len(classes), "nodes": count, "edges_before": len(edges), "edges": len(merged),
        "merged_nodes": int((size > 1).sum()), "nodes_merged_away": int(len(classes) - count),
        "type_counts_before": dict(Counter(types.tolist()).most_common()), "type_counts": dict(Counter(types[first_member].tolist()).most_common()),
        "relation_edges": [{"name": name, "before": int(b), "after": int(a)}
                           for name, b, a in zip(relation_names, np.bincount(edges.rel, minlength=num_relations), relation_counts)],
        "largest": [{"size": int(size[c]), "type": str(types[first_member[c]]), "edges": int(((merged.src == c) | (merged.dst == c)).sum()),
                     "examples": [rows[m][3][:60] for m in members_of[int(c)][[0, len(members_of[int(c)]) // 2, -1]]]} for c in largest],
        "split_edges": {name: int(n) for name, n in zip(SPLITS, np.bincount(split, minlength=3))},
        "nodes_without_train_edges": int(count - train_nodes.sum()),
    }
    (output_dir / "provenance.json").write_text(json.dumps({**provenance, "nodes": count, "edges": len(merged), "primary_type_counts": report["type_counts"],
                                                            "split_edges": report["split_edges"],
                                                            "nodes_without_train_edges": report["nodes_without_train_edges"],
                                                            "merge": {k: report[k] for k in ("merged_from", "nodes_before", "edges_before",
                                                                                             "merged_nodes", "nodes_merged_away")}}, indent=2) + "\n")
    (output_dir / "merge_report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def page(report: dict, relations_listed: int = 20) -> str:
    def change(before: int, after: int) -> str:
        if not before:
            return "0 | 0 | n/a"
        percent = round(100 * (after / before - 1))
        return f"{before:,} | {after:,} | {percent:+d}%" if percent else f"{before:,} | {after:,} | 0%"

    lines = [
        "# The graph with identical nodes merged", "",
        "*Generated by `python -m cleangat.merge`. Supplement to [where-we-are.md](../where-we-are.md).*", "",
        "## What was done", "",
        "- Two nodes are merged when they have the same category flags and exactly the same edges: the same set of",
        "  (relation, direction, neighbour). A graph model cannot tell such nodes apart except by their own text.",
        "- One pass settles it: merging identical nodes cannot make other nodes identical that were not already.",
        "- A merged node keeps its first member's identifier, name and text. Its text embedding is the mean of its members'.",
        "- Parallel edges collapse to one, and the train/validation/test split is drawn again by node pair with the same seed.",
        "- Why: [why the lipids stand out](lipids.md). One set of 11,527 lipid chemicals shares a single neighbourhood.", "",
        "## What changed", "",
        "| | Before | After | Change |", "|---|---|---|---|",
        f"| Nodes | {change(report['nodes_before'], report['nodes'])} |",
        f"| Edges | {change(report['edges_before'], report['edges'])} |", "",
        f"- {report['merged_nodes']:,} merged nodes stand for more than one original; {report['nodes_merged_away']:,} originals were merged away.",
        f"- Edges after merging: " + ", ".join(f"{n:,} {name}" for name, n in report["split_edges"].items()) + ".",
        f"- {report['nodes_without_train_edges']:,} nodes have no training edge.", "",
        "**Nodes by type**", "", "| Node type | Before | After | Change |", "|---|---|---|---|",
    ]
    lines += [f"| {name} | {change(before, report['type_counts'].get(name, 0))} |" for name, before in report["type_counts_before"].items()]
    ordered = sorted(report["relation_edges"], key=lambda r: -r["before"])
    lines += ["", f"**Edges by relation**, the {relations_listed} commonest", "", "| Relation | Before | After | Change |", "|---|---|---|---|"]
    lines += [f"| {r['name']} | {change(r['before'], r['after'])} |" for r in ordered[:relations_listed]]
    lines += ["", "**The largest sets merged into one node**", "", "| Nodes merged | Node type | Edges of the merged node | Examples |", "|---|---|---|---|"]
    lines += [f"| {entry['size']:,} | {entry['type']} | {entry['edges']:,} | " + "; ".join(x.replace("|", "/") for x in entry["examples"]) + " |"
              for entry in report["largest"]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Merge nodes with identical edges and write model inputs for the merged graph")
    parser.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/gat_inputs_merged_duplicates"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs/pilot"))
    args = parser.parse_args(argv)
    report_path = args.output_dir / "merge_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else write_merged(args.inputs_dir, args.output_dir)
    (args.docs_dir / "merged-graph.md").write_text(page(report))
    print(f"{report['nodes_before']:,} nodes -> {report['nodes']:,}; {report['edges_before']:,} edges -> {report['edges']:,}; wrote {args.docs_dir / 'merged-graph.md'}", flush=True)


if __name__ == "__main__":
    main()
