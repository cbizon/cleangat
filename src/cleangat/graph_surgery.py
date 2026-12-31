"""Change how much look-alike structure a graph has, leaving everything else alone.

``clone`` and ``thin`` are each the reverse of the other in what they do to a graph; ``scramble`` is a control for ``clone``.

``clone`` adds near-copies of nodes. A share of the nodes is picked at random
and each gets a clone: a new node that carries a random ``keep`` (90%) of its
source's edges. Each (clone, original edge) pair gets one coin. An edge
between two cloned nodes S and O gives the clone S' the edge to O when S's
coin says so, O' the edge from S when O's coin says so, and the edge between
S' and O' when both do. A clone's neighbourhood is then a subset of its
source's, so their overlap is about ``keep`` whatever share of the graph is
cloned.

Every edge a clone gets is a training edge. Nothing else changes: the
original nodes keep their indices, features and edges, and the validation and
test edges are the original ones, so the same held-out edges can be scored in
every variant (``cleangat.evaluate --candidates-exclude-nodes clones.npy``
ranks them against the original graph's candidates, draw for draw).

What a clone copies is the choice that matters:

  - ``--copy all`` (the *twin* variant): the clone copies its source's
    held-out edges too, as training edges. When (S, r, O) is held out, S' has
    (S', r, O) in training. That is what a twin is in ROBOKOP: the definition
    of a held-out edge having a twin is that another node much like S has the
    same edge in training. It is not a leak of the kind the split forbids: S
    and O are still never linked in training.
  - ``--copy train`` (the *bystander* variant): the clone copies training
    edges only. S' is as much a copy of S as before and sits in the same
    places in the graph, but it never has an edge that is held out for S, so
    it can stand in for none of S's held-out edges. The graph gains the same
    number of near-identical nodes and no held-out edge gains a twin.

A clone's fixed random vector is drawn independently of its source's, so
nothing but the edges says the two are alike. It copies its source's category
flags.

``scramble`` takes a cloned graph and makes the clones resemble nobody. Within
each relation, and separately for the edges from a clone, to a clone and
between two clones, the far ends of the added edges are shuffled. Every added
node keeps its number of edges of each relation in each direction, every
original node keeps the number of edges it gained, and each relation keeps
the same heads and tails to draw false edges from. Only the likeness goes. It
is the control for having more nodes and edges to learn.

``thin`` is the other direction, for ROBOKOP: it lists nodes to leave out so
that no two of the nodes left are look-alikes. ``cleangat.twins`` keeps one
node of each connected family of look-alikes, which at a low threshold chains
unlike nodes together and removes far more than it needs to. Here nodes are
taken in order of degree, best-connected first, and a node is left out only if
it overlaps a node already kept by at least the threshold. Overlaps are those
of the graph as given, every pair compared exactly. Leaving nodes out changes
the neighbourhoods of the nodes that stay, so two kept nodes can overlap more
afterwards than they did; ``--exclude-nodes`` thins a graph that has already
been thinned, for a second pass. The output is a file of node indices for
``--exclude-nodes``.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from cleangat.external_graphs import random_vectors
from cleangat.graph_data import SPLIT_IDS, TRAIN, Triples, load_excluded, triples_without_nodes
from cleangat.similarity import incidence, load_edges, overlaps, pack

DEFAULT_KEEP = 0.9
COPIES = ("all", "train")


def clone_edges(src: np.ndarray, rel: np.ndarray, dst: np.ndarray, copied: np.ndarray, clone_of: np.ndarray, num_nodes: int, keep: float,
                rng: np.random.Generator) -> Triples:
    """The edges the clones get. ``copied`` marks the original edges a clone may copy; ``clone_of`` lists the cloned nodes.

    The clone of ``clone_of[i]`` is node ``num_nodes + i``.
    """
    clone = np.full(num_nodes, -1, dtype=np.int64)
    clone[clone_of] = num_nodes + np.arange(len(clone_of))
    edges = np.flatnonzero(copied)
    s, r, o = src[edges], rel[edges], dst[edges]
    # one coin for each end of each edge: whether that end's clone, if it has one, takes this edge
    subject_takes = (clone[s] >= 0) & (rng.random(len(edges)) < keep)
    object_takes = (clone[o] >= 0) & (rng.random(len(edges)) < keep)
    both = subject_takes & object_takes
    return Triples(
        np.concatenate([clone[s[subject_takes]], s[object_takes], clone[s[both]]]),
        np.concatenate([r[subject_takes], r[object_takes], r[both]]),
        np.concatenate([o[subject_takes], clone[o[object_takes]], clone[o[both]]]),
    )


def clone(inputs_dir: Path, output_dir: Path, share: float, copy: str = "all", keep: float = DEFAULT_KEEP, seed: int = 0) -> dict:
    """Write a copy of ``inputs_dir`` in which ``share`` of the nodes that have a training edge each have a clone."""
    if copy not in COPIES:
        raise ValueError(f"copy must be one of {COPIES}, got {copy!r}")
    if not 0 < share <= 1 or not 0 < keep <= 1:
        raise ValueError("share and keep must be in (0, 1]")
    output_dir.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    with np.load(inputs_dir / "edges.npz") as edges:
        src, dst, rel, split = edges["src"].astype(np.int64), edges["dst"].astype(np.int64), edges["edge_type"].astype(np.int64), edges["split"]
    categories = np.load(inputs_dir / "node_categories.npy")
    text = np.load(inputs_dir / "text_embeddings.npy")
    features = json.loads((inputs_dir / "text_embeddings.json").read_text())
    if not features.get("random"):
        raise ValueError("Cloning needs inputs whose node vectors are fixed random vectors: a clone of a node with a text embedding would need a text")
    n = len(categories)

    connected = np.zeros(n, dtype=bool)
    connected[src[split == TRAIN]] = True
    connected[dst[split == TRAIN]] = True
    eligible = np.flatnonzero(connected)
    clone_of = np.sort(rng.choice(eligible, size=int(round(share * len(eligible))), replace=False))
    copied = np.ones(len(src), dtype=bool) if copy == "all" else split == TRAIN
    added = clone_edges(src, rel, dst, copied, clone_of, n, keep, rng)

    np.savez(
        output_dir / "edges.npz",
        src=np.concatenate([src, added.src]).astype(np.int32), dst=np.concatenate([dst, added.dst]).astype(np.int32),
        edge_type=np.concatenate([rel, added.rel]).astype(np.int32), split=np.concatenate([split, np.full(len(added), TRAIN, dtype=split.dtype)]),
    )
    np.save(output_dir / "node_categories.npy", np.concatenate([categories, categories[clone_of]]))
    # a different seed from the originals' vectors, or the first clones would repeat the first nodes' vectors
    vectors = random_vectors(len(clone_of), seed + 1_000_003, dim=text.shape[1], length=features["row_length"])
    np.save(output_dir / "text_embeddings.npy", np.concatenate([text, vectors.astype(text.dtype)]))
    np.save(output_dir / "clones.npy", n + np.arange(len(clone_of), dtype=np.int64))
    np.save(output_dir / "clone_of.npy", clone_of)
    lines = (inputs_dir / "nodes.tsv").read_text().splitlines()
    if len(lines) != n + 1:
        raise ValueError(f"nodes.tsv has {len(lines) - 1} rows, node_categories {n}")
    with open(output_dir / "nodes.tsv", "w") as out:
        out.write("\n".join(lines) + "\n")
        for i, source in enumerate(clone_of):
            _, node_id, primary, name = lines[source + 1].split("\t", 3)
            out.write(f"{n + i}\t{node_id}#clone\t{primary}\tclone of {name}\n")
    for name in ("categories.json", "edge_types.json"):
        shutil.copy2(inputs_dir / name, output_dir / name)
    (output_dir / "text_embeddings.json").write_text(json.dumps(features | {"shape": [n + len(clone_of), text.shape[1]], "clones_seed": seed + 1_000_003}, indent=2) + "\n")
    provenance = {
        "source": str(inputs_dir), "operation": "clone", "share": share, "copy": copy, "keep": keep, "seed": seed,
        "nodes": n + len(clone_of), "original_nodes": n, "clones": int(len(clone_of)),
        "edges_added": int(len(added)), "edges_added_touching_two_clones": int(((added.src >= n) & (added.dst >= n)).sum()),
        "split_edges": {name: int((split == i).sum()) + (len(added) if i == TRAIN else 0) for name, i in SPLIT_IDS.items()},
    }
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def scrambled_edges(added: Triples, num_original: int, rng: np.random.Generator) -> Triples:
    """``added`` with tails shuffled among the edges of the same relation and the same kind (which ends are added nodes)."""
    kind = (added.rel * 2 + (added.src >= num_original)) * 2 + (added.dst >= num_original)
    order = np.argsort(kind, kind="stable")
    shuffled = np.lexsort((rng.random(len(added)), kind))
    dst = np.empty_like(added.dst)
    dst[order] = added.dst[shuffled]
    return Triples(added.src, added.rel, dst)


def scramble(cloned_dir: Path, output_dir: Path, seed: int = 0) -> dict:
    """Write a copy of a cloned graph whose added nodes have the same number of edges but resemble nobody."""
    output_dir.mkdir(parents=True, exist_ok=False)
    original = int(np.load(cloned_dir / "clones.npy")[0])
    with np.load(cloned_dir / "edges.npz") as edges:
        src, dst, rel, split = (edges[name] for name in ("src", "dst", "edge_type", "split"))
    is_added = (src >= original) | (dst >= original)
    added = Triples(src[is_added].astype(np.int64), rel[is_added].astype(np.int64), dst[is_added].astype(np.int64))
    if (split[is_added] != TRAIN).any():
        raise ValueError(f"{cloned_dir} has held-out edges on its added nodes")
    moved = scrambled_edges(added, original, np.random.default_rng(seed))
    # shuffling can repeat an edge or join a node to itself; both are dropped and counted
    _, first = np.unique(np.stack([moved.src, moved.rel, moved.dst]), axis=1, return_index=True)
    moved = moved.take(np.sort(first[moved.src[first] != moved.dst[first]]))
    kept = ~is_added
    np.savez(output_dir / "edges.npz", src=np.concatenate([src[kept], moved.src]).astype(np.int32), dst=np.concatenate([dst[kept], moved.dst]).astype(np.int32),
             edge_type=np.concatenate([rel[kept], moved.rel]).astype(np.int32), split=np.concatenate([split[kept], np.full(len(moved), TRAIN, dtype=split.dtype)]))
    for name in ("node_categories.npy", "text_embeddings.npy", "text_embeddings.json", "clones.npy", "nodes.tsv", "categories.json", "edge_types.json"):
        shutil.copy2(cloned_dir / name, output_dir / name)
    provenance = {"source": str(cloned_dir), "operation": "scramble", "seed": seed, "original_nodes": original, "edges_added": len(moved),
                  "edges_dropped_as_repeats_or_loops": len(added) - len(moved)}
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def greedy_thinning(train: Triples, num_nodes: int, threshold: float, min_neighbours: int = 1, budget: float = 3e7) -> np.ndarray:
    """Nodes to leave out so that no kept node overlaps an earlier-kept node by ``threshold`` or more.

    Nodes are decided in order of degree, highest first, lowest index among
    equals. A node with fewer than ``min_neighbours`` neighbourhood entries is
    always kept and never causes another to be left out. Overlaps are
    measured in the graph as given, before anything is left out.
    """
    a, _ = incidence(train, num_nodes)
    a_t = a.T.tocsr()
    degree = np.diff(a.indptr)
    column_degree = np.diff(a_t.indptr)
    order = np.lexsort((np.arange(num_nodes), -degree))
    order = order[degree[order] >= max(min_neighbours, 1)]
    position = np.full(num_nodes, num_nodes, dtype=np.int64)  # nodes that are not decided come after every node that is
    position[order] = np.arange(len(order))
    kept = np.zeros(num_nodes, dtype=bool)
    work = np.asarray(a[order] @ column_degree.astype(np.float64)).ravel()
    for start, stop in pack(work, budget):
        chunk = order[start:stop]
        row, other, _ = overlaps(a, a_t, degree, chunk, threshold)
        earlier = position[other] < position[chunk[row]]
        row, other = row[earlier], other[earlier]
        ptr = np.searchsorted(row, np.arange(len(chunk) + 1))
        # in order, because whether a node stays depends on the nodes of its own chunk decided before it
        for i, node in enumerate(chunk):
            kept[node] = not kept[other[ptr[i] : ptr[i + 1]]].any()
    return np.flatnonzero(~kept & (position < num_nodes))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Add near-copies of nodes to a graph, or list nodes to leave out so that none are left")
    commands = parser.add_subparsers(dest="command", required=True)
    cloning = commands.add_parser("clone")
    cloning.add_argument("--inputs-dir", type=Path, required=True)
    cloning.add_argument("--output-dir", type=Path, required=True)
    cloning.add_argument("--share", type=float, required=True, help="share of the nodes with a training edge that get a clone")
    cloning.add_argument("--copy", choices=COPIES, default="all", help="whether a clone copies its source's held-out edges (as training edges) or only its training edges")
    cloning.add_argument("--keep", type=float, default=DEFAULT_KEEP, help="share of its source's edges a clone carries")
    cloning.add_argument("--seed", type=int, default=0)
    scrambling = commands.add_parser("scramble")
    scrambling.add_argument("--inputs-dir", type=Path, required=True, help="a graph written by clone")
    scrambling.add_argument("--output-dir", type=Path, required=True)
    scrambling.add_argument("--seed", type=int, default=0)
    thinning = commands.add_parser("thin")
    thinning.add_argument("--inputs-dir", type=Path, required=True)
    thinning.add_argument("--output", type=Path, required=True, help="node indices to leave out (.npy)")
    thinning.add_argument("--threshold", type=float, required=True)
    thinning.add_argument("--min-neighbours", type=int, default=1)
    thinning.add_argument("--exclude-nodes", type=Path, default=None,
                          help="nodes already left out (.npy): the graph without them is thinned, and the output lists them too")
    args = parser.parse_args(argv)
    if args.command == "clone":
        print(json.dumps(clone(args.inputs_dir, args.output_dir, args.share, args.copy, args.keep, args.seed), indent=2), flush=True)
        return
    if args.command == "scramble":
        print(json.dumps(scramble(args.inputs_dir, args.output_dir, args.seed), indent=2), flush=True)
        return
    triples, num_nodes, num_relations = load_edges(args.inputs_dir)
    already = np.zeros(0, dtype=np.int64) if args.exclude_nodes is None else load_excluded(args.exclude_nodes, num_nodes)
    thinned = triples_without_nodes(triples, already, num_nodes, num_relations)["train"]
    excluded = np.union1d(already, greedy_thinning(thinned, num_nodes, args.threshold, args.min_neighbours))
    train = triples["train"]
    out = np.zeros(num_nodes, dtype=bool)
    out[excluded] = True
    lost = out[train.src] | out[train.dst]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, excluded)
    print(f"{len(excluded):,} of {num_nodes:,} nodes left out ({len(excluded) / num_nodes:.1%}); {int(lost.sum()):,} of {len(train):,} training edges go with them "
          f"({lost.mean():.1%}); wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
