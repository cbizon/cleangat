"""Graphs built by other people, converted to this project's GAT input format.

Graphs to ask whether what the ROBOKOP models show is a property of ROBOKOP:
Hetionet, ogbl-biokg, PrimeKG and its successor OptimusKG (biomedical) and
FB15k-237 (Freebase, not biomedical). ``SOURCES`` records where each comes from, its version and its
licence. Each reader takes a directory holding the files as downloaded and
returns a ``RawGraph``; ``write_inputs`` turns that into the directory
``graph_data.load_inputs`` reads.

Choices that apply to all three:

  - **Node features are noise.** Each node gets a fixed random 768-vector in
    place of a text embedding, as in ``random_features``, scaled to the same
    length as ROBOKOP's (``ROW_LENGTH``). The ROBOKOP models keep most of
    their behaviour without text, FB15k-237 has only names, and this keeps
    the three graphs comparable. The vector still tells nodes apart.
  - **Node types are flags.** One column per node type, one flag per node.
    FB15k-237 has no node types, so it gets a single column that is 1 for
    every node and says nothing.
  - **Splits.** Hetionet and PrimeKG are split as ROBOKOP was: by unordered
    node pair, 5% validation and 5% test (``gat_inputs.split_by_pair``).
    So is ogbl-biokg: its own random split is by edge, which would let a
    held-out edge be read off another edge between the same two nodes.
    FB15k-237 keeps its published train/valid/test files.
  - **One edge per (subject, relation, object).** OptimusKG marks some edges
    as undirected; those are pointed the same way as PrimeKG's, described
    next, so that a pair listed in both directions is still one edge.
    PrimeKG's file lists every
    edge in both directions. Each pair of rows becomes one edge, pointed from
    the node whose (type, index) sorts first, so a relation between two node
    types always points the same way. The model adds the reverse message
    itself, as it does for ROBOKOP.
"""

import argparse
import csv
import gzip
import hashlib
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cleangat.gat_inputs import SPLITS, split_by_pair

FEATURE_DIM = 768
# Length of each row of ROBOKOP's random-vector inputs (data/gat_inputs_random_text/text_embeddings.json),
# itself the mean length of its SapBERT embeddings.
ROW_LENGTH = 15.4135

SOURCES = {
    "hetionet": {
        "title": "Hetionet",
        "version": "v1.0",
        "licence": "CC0 1.0 for the integrated graph; some of its 29 source databases carry their own terms (see the repository's licence table)",
        "citation": "Himmelstein et al., eLife 2017, doi:10.7554/eLife.26726",
        "files": {
            "hetionet-v1.0-nodes.tsv": "https://github.com/hetio/hetionet/raw/main/hetnet/tsv/hetionet-v1.0-nodes.tsv",
            "hetionet-v1.0-edges.sif.gz": "https://github.com/hetio/hetionet/raw/main/hetnet/tsv/hetionet-v1.0-edges.sif.gz",
            "metaedges.tsv": "https://github.com/hetio/hetionet/raw/main/describe/edges/metaedges.tsv",
        },
    },
    "primekg": {
        "title": "PrimeKG",
        "version": "Harvard Dataverse doi:10.7910/DVN/IXA7BM, version 2.1, file kg.csv",
        "licence": "CC0 1.0 (Harvard Dataverse record)",
        "citation": "Chandak, Huang and Zitnik, Scientific Data 2023, doi:10.1038/s41597-023-01960-3",
        "files": {"kg.csv": "https://dataverse.harvard.edu/api/access/datafile/6180620"},
    },
    "ogbl_biokg": {
        "title": "ogbl-biokg",
        "version": "Open Graph Benchmark, ogbl-biokg release v1 (biokg.zip, raw files with the edges of its own validation and test splits added back)",
        "licence": "CC0 1.0 (OGB dataset licence table)",
        "citation": "Hu et al., Open Graph Benchmark, NeurIPS 2020, arXiv:2005.00687",
        "files": {"biokg.zip": "http://snap.stanford.edu/ogb/data/linkproppred/biokg.zip, unpacked: biokg/raw, biokg/mapping and biokg/split/random/{valid,test}.pt are read"},
    },
    "optimuskg": {
        "title": "OptimusKG",
        "version": "Harvard Dataverse doi:10.7910/DVN/IYNGEV, gold layer, full graph (nodes.parquet and edges.parquet), fetched with the optimuskg client 1.0.1",
        "licence": "no single licence: each of its 65 primary sources keeps its own terms, some academic or non-commercial (client is MIT)",
        "citation": "Vittor et al., Scientific Data 2026, doi:10.1038/s41597-026-08302-z",
        "files": {"nodes.parquet": "optimuskg.get_file('nodes.parquet')", "edges.parquet": "optimuskg.get_file('edges.parquet')"},
    },
    "fb15k237": {
        "title": "FB15k-237",
        "version": "FB15K-237.2 (Microsoft Research release)",
        "licence": "Microsoft Research Data License Agreement for the release; the underlying Freebase data is CC BY 2.5",
        "citation": "Toutanova and Chen, CVSC 2015",
        "files": {
            "train.txt": "FB15K-237.2.zip from https://download.microsoft.com/download/8/7/0/8700516A-AB3D-4850-B4BB-805C515AECE1/FB15K-237.2.zip, Release/train.txt",
            "valid.txt": "same archive, Release/valid.txt",
            "test.txt": "same archive, Release/test.txt",
            "entity2text.txt": "https://raw.githubusercontent.com/yao8839836/kg-bert/master/data/FB15k-237/entity2text.txt (names only, for reporting)",
        },
    },
}


@dataclass(frozen=True)
class RawGraph:
    """A graph as read from its source, before splitting and deduplication."""

    node_ids: list[str]
    node_names: list[str]
    node_types: list[str]
    src: np.ndarray  # int64 index into the node lists
    rel: np.ndarray  # int64 index into relation_names
    dst: np.ndarray
    relation_names: list[str]
    split: np.ndarray | None = None  # uint8 per edge when the source publishes a split
    notes: dict = field(default_factory=dict)


def read_hetionet(source_dir: Path) -> RawGraph:
    """Hetionet v1.0 from its node table, its edge list and the table that names its edge types."""
    ids, names, types = [], [], []
    with open(source_dir / "hetionet-v1.0-nodes.tsv", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            ids.append(row["id"])
            names.append(row["name"])
            types.append(row["kind"])
    index = {node_id: i for i, node_id in enumerate(ids)}
    if len(index) != len(ids):
        raise ValueError("Duplicate node ids in the Hetionet node table")
    with open(source_dir / "metaedges.tsv", newline="") as handle:
        full_name = {row["abbreviation"]: row["metaedge"] for row in csv.DictReader(handle, delimiter="\t")}
    relation_index: dict[str, int] = {}
    src, rel, dst = [], [], []
    with gzip.open(source_dir / "hetionet-v1.0-edges.sif.gz", "rt", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            src.append(index[row["source"]])
            dst.append(index[row["target"]])
            rel.append(relation_index.setdefault(row["metaedge"], len(relation_index)))
    relation_names = [f"{abbreviation} ({full_name[abbreviation]})" for abbreviation in relation_index]
    return RawGraph(ids, names, types, np.array(src), np.array(rel), np.array(dst), relation_names, notes={"edge_rows": len(src)})


def read_primekg(source_dir: Path) -> RawGraph:
    """PrimeKG from ``kg.csv``, with each edge's two rows folded into one."""
    nodes: dict[int, tuple[str, str, str]] = {}
    relation_index: dict[str, int] = {}
    src, rel, dst = [], [], []
    with open(source_dir / "kg.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            x, y = int(row["x_index"]), int(row["y_index"])
            nodes.setdefault(x, (f"{row['x_source']}:{row['x_id']}", row["x_name"], row["x_type"]))
            nodes.setdefault(y, (f"{row['y_source']}:{row['y_id']}", row["y_name"], row["y_type"]))
            if (row["x_type"], x) > (row["y_type"], y):
                x, y = y, x
            src.append(x)
            dst.append(y)
            rel.append(relation_index.setdefault(row["relation"], len(relation_index)))
    order = sorted(nodes)
    position = np.full(max(order) + 1, -1, dtype=np.int64)
    position[order] = np.arange(len(order))
    ids, names, types = (list(column) for column in zip(*(nodes[i] for i in order)))
    return RawGraph(ids, names, types, position[np.array(src)], np.array(rel), position[np.array(dst)], list(relation_index),
                    notes={"edge_rows": len(src), "orientation": "from the node whose (type, index) sorts first"})


class _ArraysOnly(pickle.Unpickler):
    """Reads pickled NumPy arrays and plain Python values, and refuses anything else, since a pickle can otherwise run code."""

    def find_class(self, module: str, name: str):
        allowed = name in ("_reconstruct", "ndarray", "dtype", "scalar", "_frombuffer") and module.split(".")[0] == "numpy"
        if allowed or (module, name) in (("_codecs", "encode"), ("__builtin__", "bytes")):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Refusing to load {module}.{name}")


def read_ogb_split(path: Path) -> dict:
    """One split file of a knowledge graph of the Open Graph Benchmark: a dict of arrays, in PyTorch's old file format.

    That format is four pickles in a row, the last of them the contents.
    """
    with open(path, "rb") as handle:
        for _ in range(3):
            _ArraysOnly(handle).load()
        return _ArraysOnly(handle).load()


def read_ogbl_biokg(source_dir: Path) -> RawGraph:
    """ogbl-biokg, whole: its unpacked raw files, one edge list per (head type, relation, tail type), and the edges its own split hides.

    The raw files hold the benchmark's training edges only. The edges of its
    validation and test splits are in no raw file, so they are read from the
    split files. A relation that lists every training edge in both directions
    has its hidden edges in one direction only; the other is added here.

    Nodes are numbered within their type in the source; here the types are
    laid end to end in the order of ``num-node-dict``. A node's id and name
    are its source identifier from ``mapping`` (a PubChem CID, an Entrez gene
    id, a UMLS CUI, a GO id); the release has no readable names.
    """
    raw, mapping = source_dir / "biokg" / "raw", source_dir / "biokg" / "mapping"
    with gzip.open(raw / "num-node-dict.csv.gz", "rt", newline="") as handle:
        type_names, counts = list(csv.reader(handle))
    offset, ids, names, types = {}, [], [], []
    for type_name, count in zip(type_names, counts):
        offset[type_name] = len(ids)
        with gzip.open(mapping / f"{type_name}_entidx2name.csv.gz", "rt", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if [int(row["ent idx"]) for row in rows] != list(range(int(count))):
            raise ValueError(f"The {type_name} mapping does not number its {count} nodes from 0")
        ids += [f"{type_name}:{row['ent name']}" for row in rows]
        names += [row["ent name"] for row in rows]
        types += [type_name] * len(rows)
    with gzip.open(raw / "triplet-type-list.csv.gz", "rt", newline="") as handle:
        triplets = [tuple(row) for row in csv.reader(handle)]
    relation_names = [relation for _, relation, _ in triplets]
    if len(set(relation_names)) != len(relation_names):
        raise ValueError("A relation name is used for more than one pair of node types")
    src, rel, dst = [], [], []
    for index, (head, relation, tail) in enumerate(triplets):
        with gzip.open(raw / "relations" / f"{head}___{relation}___{tail}" / "edge.csv.gz", "rt") as handle:
            edges = np.loadtxt(handle, delimiter=",", dtype=np.int64, ndmin=2)
        if len(edges) and (edges[:, 0].max() >= int(counts[type_names.index(head)]) or edges[:, 1].max() >= int(counts[type_names.index(tail)])):
            raise ValueError(f"{relation} has an endpoint beyond its node type's count")
        src.append(edges[:, 0] + offset[head])
        dst.append(edges[:, 1] + offset[tail])
        rel.append(np.full(len(edges), index, dtype=np.int64))
    n = len(ids)
    undirected = np.array([head == tail and len(s) > 0 and bool(np.isin(d * n + s, s * n + d).all()) for (head, _, tail), s, d in zip(triplets, src, dst)])
    with gzip.open(mapping / "relidx2relname.csv.gz", "rt", newline="") as handle:
        place = np.array([relation_names.index(row["rel name"]) for row in csv.DictReader(handle)])
    notes = {"raw_rows": sum(len(s) for s in src), "edges_as_listed": "no direction is folded"}
    listed = np.concatenate([(s * len(triplets) + r) * n + d for s, r, d in zip(src, rel, dst)])
    for name in ("valid", "test"):
        hidden = read_ogb_split(source_dir / "biokg" / "split" / "random" / f"{name}.pt")
        r = place[np.asarray(hidden["relation"], dtype=np.int64)]
        for end, position in (("head", 0), ("tail", 2)):
            if list(hidden[f"{end}_type"]) != [triplets[i][position] for i in r]:
                raise ValueError(f"The {name} split gives a relation another {end} type than the raw files do")
        s, d = (np.asarray(hidden[end], dtype=np.int64) + np.array([offset[t] for t in hidden[f"{end}_type"]], dtype=np.int64) for end in ("head", "tail"))
        if np.isin((s * len(triplets) + r) * n + d, listed).any():
            raise ValueError(f"The raw files already hold an edge of the {name} split")
        turned = undirected[r]
        src += [s, d[turned]]
        rel += [r, r[turned]]
        dst += [d, s[turned]]
        notes[f"{name}_split_rows"] = len(s)
    src, rel, dst = np.concatenate(src), np.concatenate(rel), np.concatenate(dst)
    return RawGraph(ids, names, types, src, rel, dst, relation_names, notes={"edge_rows": len(src), **notes})


def read_optimuskg(source_dir: Path) -> RawGraph:
    """OptimusKG from its gold ``nodes.parquet`` and ``edges.parquet``.

    A node's type is its ``label`` and its name the ``name`` in its JSON
    properties. An edge's type is its ``relation``. Edge properties are not read.
    """
    import orjson
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    nodes = pq.read_table(source_dir / "nodes.parquet", columns=["id", "label", "properties"])
    ids, types = nodes["id"].to_pylist(), nodes["label"].to_pylist()
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate node ids in the OptimusKG node table")
    names = [str(orjson.loads(properties).get("name") or "") if properties else "" for properties in nodes["properties"].to_pylist()]
    edges = pq.read_table(source_dir / "edges.parquet", columns=["from", "to", "label", "relation", "undirected"])
    id_set = nodes["id"].combine_chunks()
    src, dst = (pc.index_in(edges[column], value_set=id_set).combine_chunks() for column in ("from", "to"))
    if src.null_count or dst.null_count:
        raise ValueError(f"{src.null_count + dst.null_count} edge endpoints are not in the node table")
    src, dst = src.to_numpy().astype(np.int64), dst.to_numpy().astype(np.int64)
    relation = edges["relation"].combine_chunks().dictionary_encode()
    undirected = edges["undirected"].combine_chunks().to_numpy(zero_copy_only=False).astype(bool)
    # An undirected edge points from the node whose (type, position) sorts first, as for PrimeKG.
    rank = np.empty(len(ids), dtype=np.int64)
    rank[sorted(range(len(ids)), key=lambda i: (types[i], i))] = np.arange(len(ids))
    swap = undirected & (rank[src] > rank[dst])
    src, dst = np.where(swap, dst, src), np.where(swap, src, dst)
    return RawGraph(ids, names, types, src, relation.indices.to_numpy().astype(np.int64), dst, relation.dictionary.to_pylist(),
                    notes={"edge_rows": len(src), "undirected_rows": int(undirected.sum()), "edge_labels": len(pc.unique(edges["label"])),
                           "orientation": "an undirected edge points from the node whose (type, position) sorts first"})


def read_fb15k237(source_dir: Path) -> RawGraph:
    """FB15k-237 from its three split files; names from ``entity2text.txt`` where it has them."""
    rows = []
    for split_id, name in enumerate(SPLITS):
        with open(source_dir / f"{name}.txt") as handle:
            for line in handle:
                head, relation, tail = line.rstrip("\n").split("\t")
                rows.append((head, relation, tail, split_id))
    ids = sorted({r[0] for r in rows} | {r[2] for r in rows})
    relation_names = sorted({r[1] for r in rows})
    index = {node_id: i for i, node_id in enumerate(ids)}
    relation_index = {name: i for i, name in enumerate(relation_names)}
    text = {}
    with open(source_dir / "entity2text.txt") as handle:
        for line in handle:
            node_id, name = line.rstrip("\n").split("\t", 1)
            text[node_id] = name
    return RawGraph(
        ids, [text.get(node_id, "") for node_id in ids], ["Entity"] * len(ids),
        np.array([index[r[0]] for r in rows]), np.array([relation_index[r[1]] for r in rows]), np.array([index[r[2]] for r in rows]),
        relation_names, split=np.array([r[3] for r in rows], dtype=np.uint8),
        notes={"edge_rows": len(rows), "entities_without_a_name": sum(node_id not in text for node_id in ids)},
    )


READERS = {"hetionet": read_hetionet, "ogbl_biokg": read_ogbl_biokg, "primekg": read_primekg, "optimuskg": read_optimuskg, "fb15k237": read_fb15k237}


def random_vectors(num_nodes: int, seed: int, dim: int = FEATURE_DIM, length: float = ROW_LENGTH, chunk: int = 32768) -> np.ndarray:
    """One fixed random direction per node, every row ``length`` long, as float16."""
    rng = np.random.default_rng(seed)
    out = np.empty((num_nodes, dim), dtype=np.float16)
    for start in range(0, num_nodes, chunk):
        block = rng.standard_normal((min(chunk, num_nodes - start), dim), dtype=np.float32)
        out[start : start + chunk] = block * (length / np.linalg.norm(block, axis=1, keepdims=True))
    return out


def unique_edges(graph: RawGraph) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Distinct (subject, relation, object) in key order, with the published split when there is one.

    A triple the source lists in two different splits is an error, not something to pick a side on.
    """
    n, r = len(graph.node_ids), len(graph.relation_names)
    key = (graph.src.astype(np.int64) * r + graph.rel) * n + graph.dst
    keys, first = np.unique(key, return_index=True)
    split = None
    if graph.split is not None:
        split = graph.split[first]
        if not np.array_equal(split[np.searchsorted(keys, key)], graph.split):
            raise ValueError("A triple appears in more than one split")
    return keys // n // r, (keys // n) % r, keys % n, split


def write_inputs(graph: RawGraph, output_dir: Path, source: dict, valid_fraction: float = 0.05, test_fraction: float = 0.05, seed: int = 0) -> dict:
    """Write the arrays ``graph_data.load_inputs`` and ``features.load_node_table`` read, and a provenance record."""
    output_dir.mkdir(parents=True, exist_ok=False)
    n = len(graph.node_ids)
    src, rel, dst, split = unique_edges(graph)
    published = split is not None
    if not published:
        split = split_by_pair(src, dst, n, (valid_fraction, test_fraction), seed)
    relation_counts = np.bincount(rel, minlength=len(graph.relation_names))
    train_counts = np.bincount(rel[split == 0], minlength=len(graph.relation_names))
    if (relation_counts == 0).any():
        raise ValueError(f"Relations with no edges: {[graph.relation_names[i] for i in np.flatnonzero(relation_counts == 0)]}")
    if (train_counts == 0).any():
        # Candidates and negatives are drawn from a relation's training edges, so such a relation cannot be trained or ranked.
        raise ValueError(f"Relations with no training edge: {[graph.relation_names[i] for i in np.flatnonzero(train_counts == 0)]}")
    np.savez(output_dir / "edges.npz", src=src.astype(np.int32), dst=dst.astype(np.int32), edge_type=rel.astype(np.int32), split=split.astype(np.uint8))
    (output_dir / "edge_types.json").write_text(
        json.dumps([{"name": name, "count": int(count)} for name, count in zip(graph.relation_names, relation_counts)], indent=1) + "\n"
    )

    type_names = sorted(set(graph.node_types))
    type_index = {name: i for i, name in enumerate(type_names)}
    flags = np.zeros((n, len(type_names)), dtype=np.uint8)
    flags[np.arange(n), [type_index[t] for t in graph.node_types]] = 1
    np.save(output_dir / "node_categories.npy", flags)
    (output_dir / "categories.json").write_text(json.dumps(type_names, indent=1) + "\n")
    with open(output_dir / "nodes.tsv", "w") as out:
        out.write("index\tid\tprimary_type\tname\n")
        for i, (node_id, node_type, name) in enumerate(zip(graph.node_ids, graph.node_types, graph.node_names)):
            out.write(f"{i}\t{' '.join(node_id.split())}\t{node_type}\t{' '.join(name.split())}\n")

    vectors = random_vectors(n, seed)
    np.save(output_dir / "text_embeddings.npy", vectors)
    (output_dir / "text_embeddings.json").write_text(
        json.dumps({"model": None, "random": True, "seed": seed, "dtype": str(vectors.dtype), "shape": list(vectors.shape), "row_length": ROW_LENGTH}, indent=2) + "\n"
    )

    in_train = np.zeros(n, dtype=bool)
    in_train[src[split == 0]] = True
    in_train[dst[split == 0]] = True
    type_counts = np.bincount([type_index[t] for t in graph.node_types], minlength=len(type_names))
    provenance = {
        "source": {key: value for key, value in source.items() if key != "files"},
        "source_files": source["files"],
        "nodes": n,
        "edges": int(len(src)),
        "edge_types": len(graph.relation_names),
        "node_types": {name: int(count) for name, count in zip(type_names, type_counts)},
        "split": {"unit": "as published"} if published else {"seed": seed, "valid_fraction": valid_fraction, "test_fraction": test_fraction, "unit": "unordered node pair"},
        "split_edges": {name: int(count) for name, count in zip(SPLITS, np.bincount(split, minlength=3))},
        "nodes_without_train_edges": int(n - in_train.sum()),
        "node_features": {"kind": "fixed random vectors", "dim": FEATURE_DIM, "row_length": ROW_LENGTH, "seed": seed},
        "notes": graph.notes,
    }
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def file_digests(source_dir: Path, names: list[str]) -> dict[str, str]:
    """SHA-256 of each source file, so a later download can be checked against this one."""
    out = {}
    for name in names:
        digest = hashlib.sha256()
        with open(source_dir / name, "rb") as handle:
            while block := handle.read(1 << 22):
                digest.update(block)
        out[name] = digest.hexdigest()
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convert Hetionet, ogbl-biokg, PrimeKG, OptimusKG or FB15k-237 to GAT inputs with random node vectors")
    parser.add_argument("graph", choices=sorted(READERS))
    parser.add_argument("--source-dir", type=Path, required=True, help="directory holding the files listed in SOURCES for this graph")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    source = SOURCES[args.graph]
    graph = READERS[args.graph](args.source_dir)
    provenance = write_inputs(graph, args.output_dir, source, seed=args.seed)
    provenance["source_sha256"] = file_digests(args.source_dir, list(source["files"]))
    (args.output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
