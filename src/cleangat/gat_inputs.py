"""Turn a filtered KGX graph into compact arrays for GAT training.

Outputs, all indexed by node position in ``nodes.tsv``:
  - ``nodes.tsv``: index, id, primary type, name.
  - ``node_text.jsonl``: the text to embed for each node (name, then
    description if any).
  - ``node_categories.npy``: uint8 multi-hot over ``categories.json``.
  - ``edges.npz``: ``src``, ``dst``, ``edge_type`` (int32), ``split`` (uint8:
    0 train, 1 valid, 2 test).
  - ``edge_types.json``: edge type names and counts.
  - ``provenance.json``.

An edge type is the predicate plus its object aspect and direction
qualifiers, e.g. ``affects:activity:decreased``. Records with the same
(subject, type, object) collapse to one edge.

The primary type of a node is its deepest non-mixin category in the biolink
``is_a`` tree, with ties broken by name. One exception: a node that is a Gene
stays a Gene, because Babel merges genes with their protein products and those
nodes also carry Protein. The primary type is for reporting; the model can
read the multi-hot.

Splits are made over unordered node pairs, so all edges between two nodes,
in either direction and of any type, land in the same split. Otherwise a
held-out ``treats`` edge could be read off a training
``applied_to_treat`` edge between the same pair.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import orjson
import yaml

from cleangat.robokop_filter import read_lines

SPLITS = ("train", "valid", "test")


def edge_type_name(edge: dict) -> str:
    """Predicate plus object aspect and direction qualifiers, without prefixes."""
    parts = [edge["predicate"]]
    for key in ("object_aspect_qualifier", "object_direction_qualifier"):
        if edge.get(key):
            parts.append(edge[key])
    return ":".join(part.removeprefix("biolink:") for part in parts)


def node_text(node: dict) -> str:
    name = node.get("name") or node["id"]
    description = (node.get("description") or "").strip()
    return f"{name}. {description}" if description else name


GENE = "biolink:Gene"


def _curie(class_name: str) -> str:
    return "biolink:" + "".join(word[0].upper() + word[1:] for word in class_name.split())


def load_biolink_classes(model_path: Path) -> tuple[dict[str, tuple[str | None, bool]], str]:
    """Map each biolink class CURIE to (is_a parent CURIE, is mixin); also return the model version."""
    model = yaml.safe_load(model_path.read_text())
    classes = {
        _curie(name): (_curie(spec["is_a"]) if spec and spec.get("is_a") else None, bool(spec and spec.get("mixin")))
        for name, spec in model["classes"].items()
    }
    return classes, str(model.get("version"))


def _depth(category: str, classes: dict[str, tuple[str | None, bool]]) -> int:
    depth = 0
    while (parent := classes[category][0]) is not None:
        category, depth = parent, depth + 1
    return depth


def primary_type(categories: list[str], classes: dict[str, tuple[str | None, bool]]) -> tuple[str, bool]:
    """Return a node's primary type and whether another category tied with it."""
    unknown = [c for c in categories if c not in classes]
    if unknown:
        raise ValueError(f"Categories not in the biolink model: {unknown}")
    candidates = [c for c in set(categories) if not classes[c][1]]
    if not candidates:
        raise ValueError(f"Only mixin categories: {categories}")
    if GENE in candidates:
        return GENE, False
    depths = {c: _depth(c, classes) for c in candidates}
    deepest = max(depths.values())
    tied = sorted(c for c, d in depths.items() if d == deepest)
    return tied[0], len(tied) > 1


def split_by_pair(src: np.ndarray, dst: np.ndarray, n_nodes: int, fractions: tuple[float, float], seed: int) -> np.ndarray:
    """Assign each unordered node pair to train/valid/test; edges follow their pair."""
    lo = np.minimum(src, dst).astype(np.int64)
    hi = np.maximum(src, dst).astype(np.int64)
    pairs, pair_of_edge = np.unique(lo * n_nodes + hi, return_inverse=True)
    order = np.random.default_rng(seed).permutation(len(pairs))
    n_valid = round(fractions[0] * len(pairs))
    n_test = round(fractions[1] * len(pairs))
    pair_split = np.zeros(len(pairs), dtype=np.uint8)
    pair_split[order[:n_valid]] = 1
    pair_split[order[n_valid : n_valid + n_test]] = 2
    return pair_split[pair_of_edge]


def build_inputs(
    graph_dir: Path, output_dir: Path, biolink_model: Path, valid_fraction: float, test_fraction: float, seed: int
) -> dict:
    classes, biolink_version = load_biolink_classes(biolink_model)
    output_dir.mkdir(parents=True, exist_ok=False)

    index: dict[str, int] = {}
    category_lists: list[list[str]] = []
    rows: list[tuple[str, str]] = []
    with open(output_dir / "node_text.jsonl", "wb") as text_out:
        for line in read_lines(graph_dir / "nodes.jsonl.gz"):
            node = orjson.loads(line)
            if node["id"] in index:
                raise ValueError(f"Duplicate node id {node['id']}")
            if not node.get("category"):
                raise ValueError(f"Node {node['id']} has no category")
            index[node["id"]] = len(index)
            category_lists.append(node["category"])
            rows.append((node["id"], node.get("name") or ""))
            text_out.write(orjson.dumps({"id": node["id"], "text": node_text(node)}) + b"\n")

    typed = [primary_type(categories, classes) for categories in category_lists]
    types = [node_type for node_type, _ in typed]
    tied_types = Counter(node_type.removeprefix("biolink:") for node_type, tied in typed if tied)
    with open(output_dir / "nodes.tsv", "w") as nodes_out:
        nodes_out.write("index\tid\tprimary_type\tname\n")
        for i, ((node_id, name), node_type) in enumerate(zip(rows, types)):
            clean_name = " ".join(name.split())  # names can hold tabs or newlines
            nodes_out.write(f"{i}\t{node_id}\t{node_type.removeprefix('biolink:')}\t{clean_name}\n")

    categories = sorted({c for categories in category_lists for c in categories})
    category_index = {c: i for i, c in enumerate(categories)}
    multi_hot = np.zeros((len(index), len(categories)), dtype=np.uint8)
    for i, node_categories in enumerate(category_lists):
        multi_hot[i, [category_index[c] for c in node_categories]] = 1
    np.save(output_dir / "node_categories.npy", multi_hot)
    (output_dir / "categories.json").write_text(json.dumps(categories, indent=1) + "\n")

    type_index: dict[str, int] = {}
    src, dst, edge_type = [], [], []
    records = 0
    for line in read_lines(graph_dir / "edges.jsonl.gz"):
        edge = orjson.loads(line)
        records += 1
        try:
            src.append(index[edge["subject"]])
            dst.append(index[edge["object"]])
        except KeyError as missing:
            raise ValueError(f"Edge references unknown node {missing}") from None
        edge_type.append(type_index.setdefault(edge_type_name(edge), len(type_index)))

    n = len(index)
    key = (np.array(src, dtype=np.int64) * len(type_index) + np.array(edge_type, dtype=np.int64)) * n + np.array(dst, dtype=np.int64)
    key = np.unique(key)
    dst_u = (key % n).astype(np.int32)
    edge_type_u = ((key // n) % len(type_index)).astype(np.int32)
    src_u = (key // n // len(type_index)).astype(np.int32)
    split = split_by_pair(src_u, dst_u, n, (valid_fraction, test_fraction), seed)
    np.savez(output_dir / "edges.npz", src=src_u, dst=dst_u, edge_type=edge_type_u, split=split)

    type_names = list(type_index)
    type_counts = np.bincount(edge_type_u, minlength=len(type_names))
    (output_dir / "edge_types.json").write_text(
        json.dumps([{"name": name, "count": int(count)} for name, count in zip(type_names, type_counts)], indent=1) + "\n"
    )

    split_counts = np.bincount(split, minlength=3)
    train_nodes = np.zeros(n, dtype=bool)
    train_nodes[src_u[split == 0]] = True
    train_nodes[dst_u[split == 0]] = True
    provenance = {
        "graph_dir": str(graph_dir),
        "graph_provenance": json.loads((graph_dir / "provenance.json").read_text()).get("input_graph", {}),
        "nodes": n,
        "edge_records": records,
        "edges": int(len(key)),
        "edge_types": len(type_names),
        "categories": len(categories),
        "biolink_model_version": biolink_version,
        "primary_type_counts": dict(Counter(t.removeprefix("biolink:") for t in types).most_common()),
        "primary_type_ties": dict(tied_types.most_common()),
        "split": {"seed": seed, "valid_fraction": valid_fraction, "test_fraction": test_fraction, "unit": "unordered node pair"},
        "split_edges": {name: int(count) for name, count in zip(SPLITS, split_counts)},
        "nodes_without_train_edges": int(n - train_nodes.sum()),
    }
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build GAT input arrays from a filtered KGX graph")
    parser.add_argument("--graph-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--biolink-model", type=Path, required=True, help="biolink-model.yaml, for the category hierarchy")
    parser.add_argument("--valid-fraction", type=float, default=0.05)
    parser.add_argument("--test-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    provenance = build_inputs(args.graph_dir, args.output_dir, args.biolink_model, args.valid_fraction, args.test_fraction, args.seed)
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
