"""Build a filtered ROBOKOP graph.

A reimplementation of SimplePredictions' ``multi_filter_1``. It is a cleanup of
the whole graph, not a slice by node type.

Node rules (an edge touching an excluded node is dropped):
  - OrganismTaxon nodes.
  - Gene/Protein nodes whose taxon is not human.
  - Gene/Protein nodes with no taxon (protein classes, isoforms, ortholog
    groups). NodeNorm supplies no taxa for these either, so it is not queried.
  - Reactome pathways (``REACT`` prefix) whose name does not end in
    "(Homo sapiens)".
  - MONDO non-human animal diseases.

Edge rules:
  - Text-mined edges (``agent_type == "text_mining_agent"``).
  - BindingDB ``affects`` edges with affinity below 7.
  - ``subclass_of`` between two NCIT terms.

Next, ``subclass_of`` edges implied by a longer ``subclass_of`` path are
dropped (a transitive reduction). Ubergraph supplies mostly the closure, which
links every class straight to each of its ancestors up to the roots. Edges
inside a subclass cycle (e.g. HP and MP terms marked as subclasses of each
other) are kept, since a reduction is not unique there.

Then nodes with at most two distinct neighbors are removed repeatedly until
none remain (the 3-core). Parallel edges collapse to one neighbor and a
self-loop does not count as a neighbor.

The input is streamed twice. Pass 1 parses every edge and keeps only integer
arrays for the edges that survive the rules. Pass 2 copies the surviving raw
lines byte for byte, so output records are exactly the input records.
"""

import argparse
import json
import subprocess
import time
from array import array
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

import numpy as np
import orjson
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

HUMAN_TAXON = "NCBITaxon:9606"
SUBCLASS_OF = "biolink:subclass_of"
MIN_BINDINGDB_AFFINITY = 7.0
LOW_DEGREE_THRESHOLD = 2

NODE_REASONS = (
    "organism_taxon",
    "nonhuman_gene_protein",
    "no_taxon_gene_protein",
    "nonhuman_reactome",
    "nonhuman_animal_disease",
)
_NODE_REASON_CODE = {reason: code for code, reason in enumerate(NODE_REASONS, start=1)}


def node_exclusion_reason(node: dict) -> str | None:
    """Return why a node is excluded, or None to keep it."""
    categories = node.get("category", [])
    if "biolink:OrganismTaxon" in categories:
        return "organism_taxon"
    if "biolink:Gene" in categories or "biolink:Protein" in categories:
        taxon = node.get("taxon")
        if taxon is not None and not isinstance(taxon, str):
            raise ValueError(f"Unexpected taxon value {taxon!r} on {node['id']}")
        if not taxon:
            return "no_taxon_gene_protein"
        if taxon != HUMAN_TAXON:
            return "nonhuman_gene_protein"
    if node["id"].startswith("REACT") and not node.get("name", "").endswith("(Homo sapiens)"):
        return "nonhuman_reactome"
    if node.get("MONDO_SUPERCLASS_non_human_animal_disease") is True:
        return "nonhuman_animal_disease"
    return None


def edge_exclusion_reason(edge: dict) -> str | None:
    """Return why an edge is excluded by the edge rules, or None to keep it."""
    if edge.get("agent_type") == "text_mining_agent":
        return "text_mined"
    predicate = edge["predicate"]
    if (
        predicate == "biolink:affects"
        and "bindingdb" in edge.get("primary_knowledge_source", "").lower()
        and edge.get("affinity") is not None
        and float(edge["affinity"]) < MIN_BINDINGDB_AFFINITY
    ):
        return "low_affinity_bindingdb"
    if (
        predicate == "biolink:subclass_of"
        and edge["subject"].startswith("NCIT:")
        and edge["object"].startswith("NCIT:")
    ):
        return "ncit_subclass"
    return None


@contextmanager
def _subprocess_stream(args: list[str], **kwargs):
    proc = subprocess.Popen(args, **kwargs)
    try:
        yield proc
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    if proc.wait() != 0:
        raise RuntimeError(f"{args[0]} exited with status {proc.returncode}")


def read_lines(path: Path) -> Iterator[bytes]:
    """Yield raw lines from a .jsonl or .jsonl.gz file.

    Gzip is decompressed by a separate gzip process so it runs on its own core.
    """
    if path.suffix != ".gz":
        with open(path, "rb") as handle:
            yield from handle
        return
    with _subprocess_stream(["gzip", "-dc", str(path)], stdout=subprocess.PIPE, bufsize=1 << 20) as proc:
        yield from proc.stdout
        proc.stdout.close()


@contextmanager
def gzip_writer(path: Path) -> Iterator[IO[bytes]]:
    """Write a gzip file through a separate gzip process."""
    with open(path, "wb") as out:
        with _subprocess_stream(["gzip", "-1"], stdin=subprocess.PIPE, stdout=out, bufsize=1 << 20) as proc:
            yield proc.stdin
            proc.stdin.close()


def _with_newline(line: bytes) -> bytes:
    return line if line.endswith(b"\n") else line + b"\n"


@dataclass
class NodeScan:
    index: dict[str, int]
    reason_code: np.ndarray  # uint8 per node: 0 kept, else 1 + NODE_REASONS position
    reason_counts: Counter = field(default_factory=Counter)
    no_taxon_prefix_counts: Counter = field(default_factory=Counter)


def scan_nodes(nodes_path: Path) -> NodeScan:
    """Index every node and record which node rule, if any, excludes it."""
    index: dict[str, int] = {}
    codes = array("B")
    reason_counts: Counter = Counter()
    no_taxon_prefixes: Counter = Counter()
    for line in read_lines(nodes_path):
        node = orjson.loads(line)
        node_id = node["id"]
        if node_id in index:
            raise ValueError(f"Duplicate node id {node_id}")
        index[node_id] = len(codes)
        reason = node_exclusion_reason(node)
        if reason is None:
            codes.append(0)
            continue
        codes.append(_NODE_REASON_CODE[reason])
        reason_counts[reason] += 1
        if reason == "no_taxon_gene_protein":
            no_taxon_prefixes[node_id.split(":", 1)[0]] += 1
    return NodeScan(index, np.frombuffer(codes, dtype=np.uint8).copy(), reason_counts, no_taxon_prefixes)


@dataclass
class EdgeScan:
    total_edges: int
    line_numbers: np.ndarray  # int64, line number of each edge that passed the rules
    src: np.ndarray  # int64 node index
    dst: np.ndarray  # int64 node index
    predicate_code: np.ndarray  # int32 index into predicates
    predicates: list[str]
    drop_counts: Counter


def scan_edges(edges_path: Path, nodes: NodeScan) -> EdgeScan:
    """Pass 1: apply node and edge rules, keeping integer arrays for survivors."""
    line_numbers = array("q")
    src = array("q")
    dst = array("q")
    predicate_code = array("i")
    predicate_index: dict[str, int] = {}
    drop_counts: Counter = Counter()
    index = nodes.index
    reason_code = nodes.reason_code
    total = 0
    for line_number, line in enumerate(read_lines(edges_path)):
        total += 1
        edge = orjson.loads(line)
        try:
            s = index[edge["subject"]]
            o = index[edge["object"]]
        except KeyError as missing:
            raise ValueError(f"Edge on line {line_number} references unknown node {missing}") from None
        node_reason = reason_code[s] or reason_code[o]
        if node_reason:
            drop_counts[f"node:{NODE_REASONS[node_reason - 1]}"] += 1
            continue
        edge_reason = edge_exclusion_reason(edge)
        if edge_reason is not None:
            drop_counts[f"edge:{edge_reason}"] += 1
            continue
        line_numbers.append(line_number)
        src.append(s)
        dst.append(o)
        predicate_code.append(predicate_index.setdefault(edge["predicate"], len(predicate_index)))
    return EdgeScan(
        total_edges=total,
        line_numbers=np.frombuffer(line_numbers, dtype=np.int64).copy(),
        src=np.frombuffer(src, dtype=np.int64).copy(),
        dst=np.frombuffer(dst, dtype=np.int64).copy(),
        predicate_code=np.frombuffer(predicate_code, dtype=np.int32).copy(),
        predicates=list(predicate_index),
        drop_counts=drop_counts,
    )


def _boolean_matrix(rows: np.ndarray, cols: np.ndarray, size: int) -> csr_matrix:
    matrix = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(size, size))
    matrix.sum_duplicates()
    matrix.data[:] = 1
    return matrix


def transitively_implied(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, dict]:
    """Mark edges u -> v that are implied by a longer path from u to v.

    Strongly connected components are condensed first and edges inside one are
    never marked. Between components, an edge is implied when the condensed
    graph has a path of two or more steps along it. Returns the mask and
    counts for provenance.
    """
    if len(src) == 0:
        return np.zeros(0, dtype=bool), {"components_with_cycles": 0, "nodes_in_cycles": 0, "closure_squarings": 0}
    nodes, compact = np.unique(np.concatenate([src, dst]), return_inverse=True)
    s, d = compact[: len(src)], compact[len(src) :]
    n_components, label = connected_components(
        _boolean_matrix(s, d, len(nodes)), directed=True, connection="strong"
    )
    between = label[s] != label[d]
    a, b = label[s][between], label[d][between]
    implied = np.zeros(len(src), dtype=bool)
    squarings = 0
    if len(a):
        step = _boolean_matrix(a, b, n_components)
        reach = step  # reach[x, y]: a path of one or more steps leads from x to y
        while True:
            longer = reach + reach @ reach
            longer.data[:] = 1
            squarings += 1
            if longer.nnz == reach.nnz:
                break
            reach = longer
        two_or_more = step @ reach
        implied[between] = np.asarray(two_or_more[a, b]).ravel() > 0
    component_sizes = np.bincount(label, minlength=n_components)
    stats = {
        "components_with_cycles": int((component_sizes > 1).sum()),
        "nodes_in_cycles": int(component_sizes[component_sizes > 1].sum()),
        "closure_squarings": squarings,
    }
    return implied, stats


def prune_low_degree(
    src: np.ndarray, dst: np.ndarray, n_nodes: int, threshold: int = LOW_DEGREE_THRESHOLD
) -> tuple[np.ndarray, int]:
    """Repeatedly remove nodes with at most ``threshold`` distinct neighbors.

    Returns a boolean mask of surviving nodes and the number of removal rounds.
    Nodes that appear in no edge are not survivors.
    """
    alive = np.zeros(n_nodes, dtype=bool)
    alive[src] = True
    alive[dst] = True
    not_loop = src != dst
    lo = np.minimum(src[not_loop], dst[not_loop])
    hi = np.maximum(src[not_loop], dst[not_loop])
    pairs = np.unique(lo * n_nodes + hi)
    lo, hi = pairs // n_nodes, pairs % n_nodes
    rounds = 0
    while True:
        degree = np.bincount(lo, minlength=n_nodes) + np.bincount(hi, minlength=n_nodes)
        removed = alive & (degree <= threshold)
        if not removed.any():
            return alive, rounds
        rounds += 1
        alive &= ~removed
        keep = alive[lo] & alive[hi]
        lo, hi = lo[keep], hi[keep]


def copy_selected_lines(source: Path, destination: Path, selected: np.ndarray) -> int:
    """Copy the lines whose line number is True in ``selected`` to a gzip file."""
    written = 0
    with gzip_writer(destination) as out:
        for line_number, line in enumerate(read_lines(source)):
            if selected[line_number]:
                out.write(_with_newline(line))
                written += 1
    return written


def _graph_metadata(input_dir: Path) -> dict:
    path = input_dir / "graph-metadata.json"
    if not path.exists():
        return {}
    metadata = json.loads(path.read_text())
    keys = ("@id", "name", "version", "orion:buildVersion", "orion:biolinkVersion", "orion:babelVersion")
    return {key: metadata[key] for key in keys if key in metadata}


def build_graph(input_dir: Path, output_dir: Path, threshold: int = LOW_DEGREE_THRESHOLD) -> dict:
    """Filter ``input_dir``'s KGX files into ``output_dir`` and return provenance."""
    nodes_path = input_dir / "nodes.jsonl.gz"
    edges_path = input_dir / "edges.jsonl.gz"
    output_dir.mkdir(parents=True, exist_ok=False)
    timings = {}

    start = time.monotonic()
    nodes = scan_nodes(nodes_path)
    timings["scan_nodes"] = time.monotonic() - start
    print(f"Nodes: {len(nodes.index):,}; excluded by rules: {dict(nodes.reason_counts)}", flush=True)

    start = time.monotonic()
    edges = scan_edges(edges_path, nodes)
    timings["scan_edges"] = time.monotonic() - start
    print(f"Edges: {edges.total_edges:,}; after rules: {len(edges.src):,}", flush=True)

    start = time.monotonic()
    is_subclass = np.zeros(len(edges.src), dtype=bool)
    if SUBCLASS_OF in edges.predicates:
        is_subclass = edges.predicate_code == edges.predicates.index(SUBCLASS_OF)
    redundant = np.zeros(len(edges.src), dtype=bool)
    implied, reduction_stats = transitively_implied(edges.src[is_subclass], edges.dst[is_subclass])
    redundant[is_subclass] = implied
    timings["subclass_reduction"] = time.monotonic() - start
    print(f"Subclass reduction: {int(redundant.sum()):,} of {int(is_subclass.sum()):,} subclass_of edges implied", flush=True)

    start = time.monotonic()
    # An implied edge u -> v has another path from u to v, so no node loses its last edge here.
    reduced = ~redundant
    alive, rounds = prune_low_degree(edges.src[reduced], edges.dst[reduced], len(nodes.index), threshold)
    kept = reduced & alive[edges.src] & alive[edges.dst]
    timings["prune"] = time.monotonic() - start
    print(f"Pruning: {rounds} rounds; {int(alive.sum()):,} nodes and {int(kept.sum()):,} edges remain", flush=True)

    start = time.monotonic()
    selected_edges = np.zeros(edges.total_edges, dtype=bool)
    selected_edges[edges.line_numbers[kept]] = True
    edge_count = copy_selected_lines(edges_path, output_dir / "edges.jsonl.gz", selected_edges)
    node_count = copy_selected_lines(nodes_path, output_dir / "nodes.jsonl.gz", alive)
    timings["write"] = time.monotonic() - start

    nodes_with_edges = np.zeros(len(nodes.index), dtype=bool)
    nodes_with_edges[edges.src] = True
    nodes_with_edges[edges.dst] = True
    predicate_counts = np.bincount(edges.predicate_code[kept], minlength=len(edges.predicates))
    provenance = {
        "filter": "multi_filter_1 (reimplemented) + subclass_of transitive reduction",
        "input_dir": str(input_dir),
        "input_graph": _graph_metadata(input_dir),
        "parameters": {
            "human_taxon": HUMAN_TAXON,
            "min_bindingdb_affinity": MIN_BINDINGDB_AFFINITY,
            "low_degree_threshold": threshold,
        },
        "input_nodes": len(nodes.index),
        "input_edges": edges.total_edges,
        "nodes_excluded_by_rule": dict(nodes.reason_counts),
        "no_taxon_gene_protein_by_prefix": dict(nodes.no_taxon_prefix_counts.most_common()),
        "edges_dropped_by_rule": dict(edges.drop_counts.most_common()),
        "edges_after_rules": len(edges.src),
        "nodes_after_rules": int(nodes_with_edges.sum()),
        "subclass_edges_after_rules": int(is_subclass.sum()),
        "subclass_edges_removed_as_implied": int(redundant.sum()),
        "subclass_reduction": reduction_stats,
        "prune_rounds": rounds,
        "nodes_removed_by_pruning": int(nodes_with_edges.sum() - alive.sum()),
        "edges_removed_by_pruning": int(reduced.sum() - kept.sum()),
        "output_nodes": node_count,
        "output_edges": edge_count,
        "predicate_counts": {
            edges.predicates[code]: int(predicate_counts[code])
            for code in np.argsort(-predicate_counts)
            if predicate_counts[code]
        },
        "seconds": {step: round(seconds, 1) for step, seconds in timings.items()},
    }
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with nodes.jsonl.gz and edges.jsonl.gz")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the filtered graph")
    parser.add_argument("--low-degree-threshold", type=int, default=LOW_DEGREE_THRESHOLD)
    args = parser.parse_args(argv)
    provenance = build_graph(args.input_dir, args.output_dir, args.low_degree_threshold)
    print(f"Wrote {provenance['output_nodes']:,} nodes and {provenance['output_edges']:,} edges to {args.output_dir}")


if __name__ == "__main__":
    main()
