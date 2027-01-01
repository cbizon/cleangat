"""Does TracIn return paths for accurate RotatE predictions that have nothing to copy, and not for those with a near-identical node?

The question. Where the closest node to copy from is nearly identical, a model
that predicts by similarity needs no path, and TracIn should give diffuse
edges. Where there is nothing to copy, an accurate prediction must rest on
something else, and TracIn should give paths.

The definitions below were written, and committed, before any TracIn score was
looked at by group.

Predictions
  Hidden edges (tuning and final) that RotatE ranks in the top ``MAX_RANK``
  from both ends, against at least ``MIN_RIVALS`` rivals at each. They are
  grouped by the *similarity* of the closest node they could be copied from
  (``lipids.edge_twins``): ``none`` (0: no other node that shares anything with
  S has the edge to O, nor the reverse), ``low`` (above 0, under 0.1), ``middle``
  (0.3 to 0.7) and ``high`` (0.9 and over).

Paths, all in the training graph, read without relation or direction
  - *Direct*: another training edge joins S and O. Not a path, but the
    strongest connection there can be, and TracIn sees it.
  - *Two-step*: S - x - O. Both edges touch an end, so TracIn sees both.
  - *Three-step*: S - x - y - O. TracIn cannot see x - y.

What counts as TracIn returning one
  - *Two-step*: the same x is among the top k nodes at S and the top k at O.
  - *Three-step*: a top-k node at S and a top-k node at O are joined by a
    training edge.
  k is 10, or half the nodes at the less connected end if that is fewer, so
  that the top can differ from a control. Controls (``middle_edge``): random
  nodes at the same end, equally connected ones, ones reached by the same
  relation.

Does TracIn prefer path edges?
  At each end, nodes on a two-step path against the other nodes at that end:
  the chance that the first outscores the second (0.5 is no preference). Raw,
  and comparing only nodes reached by the same relation, or only equally
  connected nodes. Also the share of credit that path edges hold against their
  share of the edges. *Credit* is the positive part of the TracIn score.

Diffuse
  The fewest edges at an end that hold half of its credit, and that number as a
  share of the end's edges.

The prediction holds if path measures above their controls are clearly larger
in ``none`` and ``low`` than in ``high``, and remain so between groups matched
on relation and connectedness.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy import sparse

from cleangat import middle_edge as me
from cleangat.graph_data import KnownTriples, Triples
from cleangat.graph_lookalikes import load_triples
from cleangat.lipids import edge_twins, neighbourhood_matrix

MAX_RANK = 3
MIN_RIVALS = 100
GROUPS = {"none": (0.0, 0.0), "low": (0.0, 0.1), "middle": (0.3, 0.7), "high": (0.9, 1.0)}
TOP = 10


def group_of(similarity: np.ndarray) -> np.ndarray:
    """The index in ``GROUPS`` of each similarity, -1 for those between groups."""
    return np.select([similarity == 0, similarity < 0.1, (similarity >= 0.3) & (similarity < 0.7), similarity >= 0.9], [0, 1, 2, 3], default=-1)


def accurate_edges(rank_files: list[Path], max_rank: int = MAX_RANK, min_rivals: int = MIN_RIVALS) -> dict[str, np.ndarray]:
    """The hidden edges ranked ``max_rank`` or better from both ends against at least ``min_rivals`` rivals; ``split`` is the file each came from."""
    parts = []
    for i, path in enumerate(rank_files):
        with np.load(path) as z:
            good = (z["ranks"].max(axis=1) <= max_rank) & (z["rivals"].min(axis=1) >= min_rivals)
            parts.append({**{name: z[name][good] for name in ("src", "rel", "dst", "ranks", "rivals")}, "split": np.full(int(good.sum()), i)})
    return {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}


def connections(adj: sparse.csr_matrix, src: np.ndarray, dst: np.ndarray, chunk: int = 20_000) -> dict[str, np.ndarray]:
    """For each pair: whether a training edge joins it directly, and how many nodes x make a two-step path between its ends."""
    direct, two_step = [], []
    for start in range(0, len(src), chunk):
        s, o = src[start : start + chunk], dst[start : start + chunk]
        direct.append(np.asarray(adj[s, o]).ravel() > 0)
        two_step.append(np.asarray(adj[s].multiply(adj[o]).sum(axis=1)).ravel().astype(np.int64))
    return {"direct": np.concatenate(direct), "two_step": np.concatenate(two_step)}


def describe_edges(inputs_dir: Path, rank_files: list[Path], output: Path, shard: int, shards: int) -> None:
    """One shard of the accurate edges with their similarity, connectedness and connections (.npz)."""
    train = load_triples(inputs_dir)["train"]
    edges = accurate_edges(rank_files)
    edges = {name: values[shard::shards] for name, values in edges.items()}
    num_nodes = len(np.load(inputs_dir / "node_categories.npy", mmap_mode="r"))
    num_relations = int(train.rel.max()) + 1
    matrix, _ = neighbourhood_matrix(train, num_nodes, num_relations)
    found = edge_twins(matrix, KnownTriples.from_triples([train], num_nodes, num_relations), Triples(edges["src"], edges["rel"], edges["dst"]))
    adj = me.adjacency(train.src, train.dst, num_nodes)
    degree = me.degrees(adj)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **edges, similarity=found["best"], near_copies=found["count"], degree_s=degree[edges["src"]], degree_o=degree[edges["dst"]],
             **connections(adj, edges["src"], edges["dst"]))


def merge_shards(folder: Path, shards: int) -> dict[str, np.ndarray]:
    parts = [dict(np.load(folder / f"edges-{i}.npz")) for i in range(shards)]
    return {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Does TracIn return paths where RotatE has nothing to copy?")
    commands = parser.add_subparsers(dest="command", required=True)
    describe = commands.add_parser("describe", help="similarity, connectedness and connections of one shard of the accurate hidden edges")
    describe.add_argument("--inputs-dir", type=Path, required=True)
    describe.add_argument("--ranks", type=Path, nargs="+", required=True)
    describe.add_argument("--output-dir", type=Path, required=True)
    describe.add_argument("--shard", type=int, required=True)
    describe.add_argument("--shards", type=int, required=True)
    args = parser.parse_args(argv)
    if args.command == "describe":
        describe_edges(args.inputs_dir, args.ranks, args.output_dir / f"edges-{args.shard}.npz", args.shard, args.shards)


if __name__ == "__main__":
    main()
