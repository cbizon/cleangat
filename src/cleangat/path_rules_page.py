"""The numbers and figures of docs/pilot/distmult-rules.md, from what ``cleangat.path_rules`` wrote.

``overlap`` and ``scores`` run where the rank files are (Hatteras). ``overlap``
finds the best stand-in overlap of a uniform sample of a split's edges, the
sample ``graph_lookalikes`` draws, in shards because it is a Python loop.
``scores`` reads every configuration's ranks against it and writes a small
JSON. ``quality`` compares the methods' choices of rules and ``figures`` draws.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat import path_rules
from cleangat.graph_data import KnownTriples
from cleangat.graph_lookalikes import load_triples, similarity_ranks
from cleangat.lipids import TWIN_OVERLAP, edge_twins, neighbourhood_matrix
from cleangat.no_twins import by_overlap

SAMPLE = 30_000
SET_NAMES = ("counting", "counting_lift", "distmult", "shuffled")


def sampled_edges(num_edges: int, sample: int = SAMPLE, seed: int = 0) -> np.ndarray:
    """The uniform sample ``graph_lookalikes.held_out_sample`` draws first, sorted."""
    return np.sort(np.random.default_rng(seed).choice(num_edges, size=min(sample, num_edges), replace=False))


def overlap_shard(inputs_dir: Path, split: str, shard: int, num_shards: int, sample: int = SAMPLE) -> dict[str, np.ndarray]:
    triples = load_triples(inputs_dir)
    train = triples["train"]
    num_nodes = np.load(inputs_dir / "node_categories.npy", mmap_mode="r").shape[0]
    num_relations = int(max(t.rel.max() for t in triples.values())) + 1
    edge = sampled_edges(len(triples[split]), sample)[shard::num_shards]
    matrix, _ = neighbourhood_matrix(train, num_nodes, num_relations)
    found = edge_twins(matrix, KnownTriples.from_triples([train], num_nodes, num_relations), triples[split].take(edge))
    return {"edge": edge, "overlap": found["best"]}


def summarise(reciprocal: np.ndarray, overlap: np.ndarray, sample: np.ndarray) -> dict:
    """One predictor: MRR over every edge, and on the sample by best stand-in overlap. ``reciprocal`` is per edge, the mean of its two sides."""
    of_sample = reciprocal[sample]
    twin, nothing = overlap >= TWIN_OVERLAP, overlap == 0
    mean = lambda values: float(values.mean()) if len(values) else None
    return {"mrr": float(reciprocal.mean()), "sample_mrr": mean(of_sample), "with_twin": mean(of_sample[twin]), "no_twin": mean(of_sample[~twin]),
            "no_stand_in": mean(of_sample[nothing]), "by_overlap": by_overlap(overlap, of_sample)}


def score_table(ranked: dict[str, np.ndarray], sample: np.ndarray, overlap: np.ndarray, others: dict[str, np.ndarray]) -> dict:
    """Every column of a ``path_rules`` rank file, and ``others`` (ranks (edges, 2) by name), summarised.

    Keys are ``distmult``, ``<set>/<size>/<aggregation>`` for rules alone and
    ``<set>/<size>/<aggregation>+<mix>`` for rules added to DistMult.
    """
    names = ["/".join(map(str, c)) for c in path_rules.configurations(list(SET_NAMES))]
    columns = ["distmult"] + names + [f"{name}+{mix}" for mix in path_rules.MIXES for name in names]
    if ranked["rank"].shape[2] != len(columns):
        raise ValueError(f"The rank file has {ranked['rank'].shape[2]} scores, expected {len(columns)}")
    out = {name: summarise((1.0 / ranked["rank"][:, :, i]).mean(axis=1), overlap, sample) for i, name in enumerate(columns)}
    out |= {name: summarise((1.0 / rank).mean(axis=1), overlap, sample) for name, rank in others.items()}
    reached = ranked["reached"]
    twin = overlap >= TWIN_OVERLAP
    return {"scores": out, "edges": len(reached), "sample": len(sample), "no_twin_edges": int((~twin).sum()), "no_stand_in_edges": int((overlap == 0).sum()),
            "reached": {"all": float(reached.mean()), "no_twin": float(reached[sample][~twin].mean()), "no_stand_in": float(reached[sample][overlap == 0].mean()) if (overlap == 0).any() else None}}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Numbers and figures of the DistMult rules page")
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("overlap")
    sub.add_argument("--inputs-dir", type=Path, required=True)
    sub.add_argument("--shards-dir", type=Path, required=True)
    sub.add_argument("--split", required=True, choices=["valid", "test"])
    sub.add_argument("--shard", type=int, default=0)
    sub.add_argument("--num-shards", type=int, default=1)
    sub = commands.add_parser("scores")
    sub.add_argument("--ranks", type=Path, required=True)
    sub.add_argument("--overlap-dir", type=Path, required=True)
    sub.add_argument("--num-shards", type=int, default=1)
    sub.add_argument("--saved-distmult", type=Path, required=True, help="the rank file cleangat.evaluate wrote for the same checkpoint, to check ours against")
    sub.add_argument("--lookup", type=Path, default=None, help="the similarity lookup's rank file for the same split")
    sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "overlap":
        args.shards_dir.mkdir(parents=True, exist_ok=True)
        np.savez(args.shards_dir / f"shard_{args.shard:03d}.npz", **overlap_shard(args.inputs_dir, args.split, args.shard, args.num_shards))
    else:
        ranked = path_rules.load_arrays(args.ranks)
        parts = [path_rules.load_arrays(p) for p in path_rules.shard_paths(args.overlap_dir, args.num_shards)]
        sample, overlap = (np.concatenate([p[name] for p in parts]) for name in ("edge", "overlap"))
        saved = path_rules.load_arrays(args.saved_distmult)
        for name in ("src", "rel", "dst"):
            if not np.array_equal(saved[name], ranked[name]):
                raise ValueError(f"{args.saved_distmult} ranks other edges")
        agree = float((saved["ranks"] == ranked["rank"][:, :, 0]).mean())
        lookup = {} if args.lookup is None else {"lookup": similarity_ranks(args.lookup)["ranks"]}
        result = score_table(ranked, sample, overlap, lookup) | {"agreement_with_evaluate": agree}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "scores"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
