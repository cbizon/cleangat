"""Files that say which made-up edges training may not call false, and counts of what it does call false.

``cleangat.train`` and ``cleangat.kge`` make false edges by swapping one end
of a true one. This module writes what ``--never-false`` and
``--near-duplicates`` read (``train.negative_rules``).

For a graph from ``cleangat.graph_surgery clone``:

  - ``clone-versions --of held-out``: every held-out edge with one or both ends
    swapped for their clones. Leaving these out of the false edges uses the
    held-out edges to build training data. It is a diagnostic and can never
    be a method.
  - ``clone-versions --of train``: the same for the training edges: the edges a
    clone would have had if it had copied everything. This uses nothing that
    is hidden.
  - ``clone-pairs``: each clone with its original.

For any graph, ``overlap-pairs`` lists the pairs of nodes whose training
neighbourhoods overlap by at least a threshold.

``decoys`` writes a copy of a graph whose validation edges are made up: each is
a real validation edge with one end swapped, and an edge of no split. The real
validation edges are dropped. A model cannot learn anything true about a decoy,
so whatever score decoys get above that of any other absent edge comes from
how false edges are drawn. ``split-edges`` writes one split's edges as a file
for ``--never-false``, to shield some held-out edges and not others.

``count`` draws one epoch's false edges and counts the kinds that matter.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from cleangat.graph_data import SPLIT_IDS, KnownTriples, RelationPools, Triples, pair_keys
from cleangat.similarity import incidence, load_edges, overlaps, pack
from cleangat.train import add_negative_arguments, negative_rules, sample_negatives


def concatenate(parts: list[Triples]) -> Triples:
    return Triples(*(np.concatenate([getattr(part, name) for part in parts]) for name in ("src", "rel", "dst")))


def clone_versions(edges: Triples, clone_of: np.ndarray, num_original: int) -> Triples:
    """``edges``, which join original nodes, with the head, the tail, or both swapped for their clones, where they have one."""
    clone = np.full(num_original, -1, dtype=np.int64)
    clone[clone_of] = num_original + np.arange(len(clone_of))
    head, tail = clone[edges.src], clone[edges.dst]
    has_head, has_tail = head >= 0, tail >= 0
    both = has_head & has_tail
    return concatenate([
        Triples(head[has_head], edges.rel[has_head], edges.dst[has_head]),
        Triples(edges.src[has_tail], edges.rel[has_tail], tail[has_tail]),
        Triples(head[both], edges.rel[both], tail[both]),
    ])


def overlap_pairs(train: Triples, num_nodes: int, threshold: float, budget: float = 3e7) -> np.ndarray:
    """Every pair of nodes (P, 2), lower index first, whose training neighbourhoods overlap by at least ``threshold``."""
    a, _ = incidence(train, num_nodes)
    a_t = a.T.tocsr()
    degree = np.diff(a.indptr)
    nodes = np.flatnonzero(degree)
    work = np.asarray(a[nodes] @ np.diff(a_t.indptr).astype(np.float64)).ravel()
    found = []
    for start, stop in pack(work, budget):
        chunk = nodes[start:stop]
        row, other, _ = overlaps(a, a_t, degree, chunk, threshold)
        lower = chunk[row] < other
        found.append(np.stack([chunk[row][lower], other[lower]], axis=1).astype(np.int32))
    return np.concatenate(found)


def count_false(triples: dict[str, Triples], num_nodes: int, num_relations: int, pairs: np.ndarray, rules: tuple[KnownTriples, np.ndarray | None],
                num_negatives: int = 4, seed: int = 0, versions: Triples | None = None, batch: int = 1 << 18) -> dict:
    """One epoch's false edges by kind. ``pairs`` are the node pairs called near-duplicates.

    ``swaps`` are false edges made by swapping a node for its near-duplicate:
    the near-duplicate version of the very training edge they came from.
    ``versions`` counts the draws that are one of the edges given.
    """
    train = triples["train"]
    known, spared = rules
    pools = RelationPools.from_train(train, num_relations)
    rng = np.random.default_rng(seed)
    alike = np.unique(pair_keys(pairs[:, 0], pairs[:, 1], num_nodes))
    held_out = KnownTriples.from_triples([triples["valid"], triples["test"]], num_nodes, num_relations)
    wanted = None if versions is None else KnownTriples.from_triples([versions], num_nodes, num_relations)
    out = {"training_edges": len(train), "false_edges": 0, "left_out": 0, "held_out_edges": 0, "swaps": 0, "versions": 0}
    for start in range(0, len(train), batch):
        positives = train.take(np.arange(start, min(start + batch, len(train))))
        drawn, unusable = sample_negatives(positives, pools, known, num_negatives, rng, near_duplicates=spared)
        from_edge = positives.take(np.repeat(np.arange(len(positives)), num_negatives)[~unusable])
        drawn = drawn.take(np.flatnonzero(~unusable))
        head = drawn.src != from_edge.src
        swapped = pair_keys(np.where(head, from_edge.src, from_edge.dst), np.where(head, drawn.src, drawn.dst), num_nodes)
        out["false_edges"] += len(drawn)
        out["left_out"] += int(unusable.sum())
        out["held_out_edges"] += int(held_out.contains(drawn.src, drawn.rel, drawn.dst).sum())
        out["swaps"] += int(np.isin(swapped, alike).sum())
        if wanted is not None:
            out["versions"] += int(wanted.contains(drawn.src, drawn.rel, drawn.dst).sum())
    return out


def decoy_edges(valid: Triples, pools: RelationPools, known: KnownTriples, seed: int) -> Triples:
    """One made-up edge per validation edge, drawn as the evaluation draws wrong answers, without repeats."""
    drawn, unusable = sample_negatives(valid, pools, known, 1, np.random.default_rng(seed))
    drawn = drawn.take(np.flatnonzero(~unusable))
    _, first = np.unique(np.stack([drawn.src, drawn.rel, drawn.dst]), axis=1, return_index=True)
    return drawn.take(np.sort(first))


def write_decoys(inputs_dir: Path, output_dir: Path, seed: int = 0) -> int:
    """Copy a graph with its validation edges replaced by ``decoy_edges``; returns how many there are."""
    triples, num_nodes, num_relations = load_edges(inputs_dir)
    known = KnownTriples.from_triples(list(triples.values()), num_nodes, num_relations)
    decoys = decoy_edges(triples["valid"], RelationPools.from_train(triples["train"], num_relations), known, seed)
    output_dir.mkdir(parents=True, exist_ok=False)
    parts = {"train": triples["train"], "valid": decoys, "test": triples["test"]}
    every = concatenate(list(parts.values()))
    np.savez(output_dir / "edges.npz", src=every.src.astype(np.int32), dst=every.dst.astype(np.int32), edge_type=every.rel.astype(np.int32),
             split=np.concatenate([np.full(len(part), SPLIT_IDS[name], dtype=np.uint8) for name, part in parts.items()]))
    for name in ("node_categories.npy", "text_embeddings.npy"):
        shutil.copy2(inputs_dir / name, output_dir / name)
    return len(decoys)


def load_clones(inputs_dir: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """The clones' indices, what each is a clone of, and the number of original nodes."""
    clones, clone_of = np.load(inputs_dir / "clones.npy"), np.load(inputs_dir / "clone_of.npy")
    return clones, clone_of, int(clones[0])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write the edges and node pairs that false training edges must avoid, or count what is drawn")
    commands = parser.add_subparsers(dest="command", required=True)
    versions = commands.add_parser("clone-versions")
    versions.add_argument("--of", choices=("held-out", "train"), required=True, help="held-out is a diagnostic: it uses the held-out edges")
    one_split = commands.add_parser("split-edges")
    one_split.add_argument("--split", choices=tuple(SPLIT_IDS), required=True)
    made_up = commands.add_parser("decoys")
    alike = commands.add_parser("overlap-pairs")
    alike.add_argument("--threshold", type=float, default=0.5)
    counting = commands.add_parser("count")
    counting.add_argument("--pairs", type=Path, required=True, help="the node pairs to call near-duplicates (.npy)")
    counting.add_argument("--versions", type=Path, default=None, help="edges to count among those drawn (.npz)")
    add_negative_arguments(counting)
    for command in (versions, commands.add_parser("clone-pairs"), one_split, made_up, alike, counting):
        command.add_argument("--inputs-dir", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "decoys":
        print(f"{write_decoys(args.inputs_dir, args.output):,} decoys", flush=True)
        return
    triples, num_nodes, num_relations = load_edges(args.inputs_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "clone-versions":
        _, clone_of, original = load_clones(args.inputs_dir)
        edges = triples["train"] if args.of == "train" else concatenate([triples["valid"], triples["test"]])
        edges = edges.take(np.flatnonzero((edges.src < original) & (edges.dst < original)))
        found = clone_versions(edges, clone_of, original)
        np.savez(args.output, src=found.src, rel=found.rel, dst=found.dst)
        print(f"{len(found):,} edges", flush=True)
    elif args.command == "split-edges":
        chosen = triples[args.split]
        np.savez(args.output, src=chosen.src, rel=chosen.rel, dst=chosen.dst)
        print(f"{len(chosen):,} edges", flush=True)
    elif args.command == "clone-pairs":
        clones, clone_of, _ = load_clones(args.inputs_dir)
        np.save(args.output, np.stack([clone_of, clones], axis=1))
        print(f"{len(clones):,} pairs", flush=True)
    elif args.command == "overlap-pairs":
        pairs = overlap_pairs(triples["train"], num_nodes, args.threshold)
        np.save(args.output, pairs)
        print(f"{len(pairs):,} pairs", flush=True)
    else:
        from cleangat.graph_data import load_triple_file

        rules = negative_rules(triples, num_nodes, num_relations, args.negative_filter, args.never_false, args.near_duplicates)
        counted = count_false(triples, num_nodes, num_relations, np.load(args.pairs), rules,
                              versions=None if args.versions is None else load_triple_file(args.versions, num_nodes, num_relations))
        args.output.write_text(json.dumps(counted, indent=2) + "\n")
        print(json.dumps(counted), flush=True)


if __name__ == "__main__":
    main()
