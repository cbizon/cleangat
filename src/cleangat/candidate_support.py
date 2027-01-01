"""Why copying ranks a hidden edge where it does: what the other candidates have going for them.

A hidden edge asks two *questions*, one for each end that is removed. For each
question of a sample of hidden edges this scores the same candidates that
``cleangat.evaluate`` and ``cleangat.similarity`` rank, in several simple
ways, and counts the wrong answers that do better than the right one or
exactly as well:

  - ``copying``   the lookup of ``cleangat.similarity``: support from every similar node, weighted by similarity squared.
  - ``near``      the same, from near-copies only (similarity at least ``NEAR``).
  - ``popular``   how many training edges of this relation the candidate is on, at the end being asked for.
  - ``shared``    how many neighbours the candidate has in common with the node that is kept, over all relations and both directions.
  - ``shared_rare``  the same, each shared neighbour counting one over its own number of neighbours.

``shared`` and ``shared_rare`` are two-step paths from the kept node to the
candidate. Copying never looks at those: it goes from the kept node to a
similar node and hands over that node's edge.

Copying also uses only nodes similar to the node that is kept. ``answer``
does the same thing from the other end: a candidate is supported by every
node similar to *it* that has the edge to the kept node. ``both`` adds the
two. Each has a version from near-copies only.

Candidates are drawn in proportion to how many edges they have, with
replacement, so one node can be drawn many times for one question. Each count
is therefore given twice: over the candidates as drawn, which is what an MRR
sees, and over distinct nodes.

``run`` does one shard of the nodes: the questions that keep one of them, and
their support as candidates in every question. ``collect`` puts the shards
together beside the saved ranks of copying and RotatE.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy import sparse

from cleangat.graph_data import KnownTriples, RelationPools, Triples
from cleangat.graph_lookalikes import align_ranks, held_out_sample, similarity_ranks
from cleangat.no_twins import load_ranks
from cleangat.similarity import DEFAULT_NUM_CANDIDATES, SCORE_DECIMALS, columns_of, grouped, incidence, load_edges, look_up, overlaps, pack, shard_queries, support

NEAR = 0.5  # the similarity of a near-copy, as in docs/findings.md
SCORERS = ("copying", "near", "popular", "shared", "shared_rare")
ENDS = ("answer", "answer_near", "both", "both_near")  # scored when the shards are collected


def undirected_neighbours(train: Triples, num_nodes: int) -> sparse.csr_matrix:
    """Nodes by nodes, 1 where any training edge joins the two, whatever its relation or direction."""
    row, col = np.concatenate([train.src, train.dst]), np.concatenate([train.dst, train.src])
    matrix = sparse.csr_matrix((np.ones(len(row)), (row, col)), shape=(num_nodes, num_nodes))
    matrix.data[:] = 1.0
    return matrix


def first_drawn(nodes: np.ndarray) -> np.ndarray:
    """Marks, in each row, the first time each node appears."""
    order = np.argsort(nodes, axis=1, kind="stable")
    ordered = np.take_along_axis(nodes, order, axis=1)
    new = np.concatenate([np.ones((len(nodes), 1), dtype=bool), ordered[:, 1:] != ordered[:, :-1]], axis=1)
    out = np.zeros(nodes.shape, dtype=bool)
    np.put_along_axis(out, order, new, axis=1)
    return out


def better_and_equal(score: np.ndarray, filtered: np.ndarray, first: np.ndarray) -> np.ndarray:
    """How many wrong answers score above column 0 and how many level with it.

    Returns (Q, 2, 2): better then equal, each over the candidates as drawn
    and over distinct nodes. ``filtered`` marks candidates that are out.
    """
    score = score.round(SCORE_DECIMALS)  # sums of the same numbers in another order differ in the last bits
    rivals, true = score[:, 1:], score[:, :1]
    out = ~filtered[:, 1:]
    counts = [[(hit & out).sum(axis=1), (hit & out & first[:, 1:]).sum(axis=1)] for hit in (rivals > true, rivals == true)]
    return np.array(counts).transpose(2, 0, 1)


def expected_reciprocal(better: np.ndarray, equal: np.ndarray) -> np.ndarray:
    """The mean of 1/rank when the right answer lands at random among the candidates it is level with."""
    harmonic = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, int((better + equal).max()) + 2))])
    return (harmonic[better + equal + 1] - harmonic[better]) / (equal + 1)


def run_shard(triples: dict[str, Triples], num_nodes: int, num_relations: int, sampled: np.ndarray, shard: int, num_shards: int, seed: int = 0,
              num_candidates: int = DEFAULT_NUM_CANDIDATES, filter_reversed: bool = False, drawn_from: Triples | None = None, budget: float = 3e7, query_batch: int = 500) -> dict:
    """The measures above for the questions of the ``sampled`` validation edges whose kept node falls in this shard.

    ``seed`` and ``num_candidates`` are those of the evaluation whose
    candidates are reproduced. ``filter_reversed`` is as in
    ``similarity.run_shard``. ``drawn_from`` is the training edges the
    candidates are drawn from, when that is not the graph itself, so that two
    thinned graphs can be asked the same questions. ``budget`` bounds memory,
    not results.
    """
    train = triples["train"]
    a, codes = incidence(train, num_nodes)
    a_t = a.T.tocsr()
    entries = a.shape[1]
    degree = np.diff(a.indptr)
    beside = undirected_neighbours(train, num_nodes)
    rare = sparse.diags(1.0 / np.maximum(np.diff(beside.indptr), 1)) @ beside
    holders = np.diff(a_t.indptr)  # the nodes that have each entry: a candidate's training edges of the relation, at that end
    known = KnownTriples.from_triples(list(triples.values()) + ([Triples(train.dst, train.rel, train.src)] if filter_reversed else []), num_nodes, num_relations)
    every = shard_queries(triples["valid"], RelationPools.from_train(train if drawn_from is None else drawn_from, num_relations), known, np.random.default_rng(seed), num_candidates, 0, 1,
                          only=np.isin(np.arange(len(triples["valid"])), sampled))
    queries = {key: value[every["node"] % num_shards == shard] for key, value in every.items()}
    nodes = np.unique(queries["node"])
    order, ptr = grouped(queries["node"], nodes)
    total = len(queries["edge"])
    out = {"edge": queries["edge"], "side": queries["side"], "node": queries["node"],
           "rivals": np.zeros((total, 2), dtype=np.int32),  # as drawn, distinct
           "counts": np.zeros((total, len(SCORERS), 2, 2), dtype=np.int32),
           "weight": np.zeros((total, 2)),  # the right answer's support, from every similar node and from near-copies
           "near_copies": np.zeros(total, dtype=np.int32), "near_holders": np.zeros(total, dtype=np.int32),  # of the kept node; and those with the right answer
           "near_supported": np.zeros((total, 2), dtype=np.int32),  # wrong answers that any near-copy supports, as drawn and distinct
           "degree": degree[queries["node"]].astype(np.int32),
           "filtered": queries["filtered"], "first": np.zeros(queries["nodes"].shape, dtype=bool),
           "kept_support": np.zeros((*queries["nodes"].shape, 2), dtype=np.float32)}  # of every candidate, from every similar node and from near-copies
    grid = np.array([0.0, NEAR])
    out |= answer_support(a, a_t, codes, every, num_nodes, shard, num_shards, grid, budget)
    del every
    work = np.asarray(a[nodes] @ holders.astype(np.float64)).ravel() + np.asarray(beside[nodes] @ np.diff(beside.indptr).astype(np.float64)).ravel()
    started = time.time()
    for start, stop in pack(work, budget):
        chunk = nodes[start:stop]
        row, lookalike, overlap = overlaps(a, a_t, degree, chunk, 0.0)
        near_copies = np.bincount(row[overlap >= NEAR], minlength=len(chunk))
        row_ptr = np.searchsorted(row, np.arange(len(chunk) + 1))
        for lo, hi in pack(np.bincount(row, weights=degree[lookalike].astype(np.float64), minlength=len(chunk)), budget):
            block = slice(row_ptr[lo], row_ptr[hi])
            keys, number, _, squared = support(a, row[block] - lo, lookalike[block], overlap[block], hi - lo, grid)
            paths = [(beside[chunk[lo:hi]] @ other).tocsr() for other in (beside, rare)]
            mine = order[ptr[start + lo] : ptr[start + hi]]
            for at in range(0, len(mine), query_batch):
                q = mine[at : at + query_batch]
                holder = np.searchsorted(chunk[lo:hi], queries["node"][q])
                candidates, filtered = queries["nodes"][q], queries["filtered"][q]
                column = columns_of(codes, (2 * queries["rel"][q] + queries["side"][q])[:, None] * num_nodes + candidates)
                present = column >= 0
                far, near = (np.where(present, look_up(keys, squared, (holder[:, None] * 2 + k) * entries + column), 0.0) for k in (0, 1))
                near_number = np.where(present, look_up(keys, number, (holder[:, None] * 2 + 1) * entries + column), 0)
                flat = (np.repeat(holder, candidates.shape[1]), candidates.ravel())
                shared, shared_rare = (np.asarray(p[flat]).reshape(candidates.shape) for p in paths)
                first = first_drawn(np.where(filtered, -1, candidates))
                scores = (far + near, near, np.where(present, holders[column], 0).astype(np.float64), shared, shared_rare)
                out["counts"][q] = np.stack([better_and_equal(score, filtered, first) for score in scores], axis=1)
                usable = ~filtered[:, 1:]
                out["rivals"][q] = np.stack([usable.sum(axis=1), (usable & first[:, 1:]).sum(axis=1)], axis=1)
                out["first"][q] = first
                out["kept_support"][q] = np.stack([far + near, near], axis=2)
                out["weight"][q] = np.stack([(far + near)[:, 0], near[:, 0]], axis=1)
                out["near_copies"][q], out["near_holders"][q] = near_copies[lo + holder], near_number[:, 0]
                backed = (near_number[:, 1:] > 0) & usable
                out["near_supported"][q] = np.stack([backed.sum(axis=1), (backed & first[:, 1:]).sum(axis=1)], axis=1)
        print(f"shard {shard}: {stop:,} of {len(nodes):,} nodes, {time.time() - started:.0f}s", flush=True)
    return out


def answer_support(a: sparse.csr_matrix, a_t: sparse.csr_matrix, codes: np.ndarray, every: dict, num_nodes: int, shard: int, num_shards: int, grid: np.ndarray, budget: float) -> dict:
    """Support read from the answer's end, for the candidates of this shard in all questions.

    A candidate ``c`` for ``(k, r, ?)`` is supported by each node similar to
    ``c`` that has the edge to ``k``, weighted by similarity squared. Returns
    where the candidate stands, ``question * candidates + column`` with
    questions ordered by edge and side, and its support from every similar
    node and from near-copies.
    """
    entries, width = a.shape[1], every["nodes"].shape[1]
    question = np.argsort(np.lexsort((every["side"], every["edge"])))  # the place of each question in that order
    at = np.flatnonzero((every["nodes"] % num_shards == shard).ravel())
    row = at // width
    node = every["nodes"].ravel()[at].astype(np.int64)
    # the edge seen from the candidate: the other direction, towards the kept node
    column = columns_of(codes, (2 * every["rel"][row] + 1 - every["side"][row]) * num_nodes + every["node"][row])
    place, column, node = (value[column >= 0] for value in (question[row] * width + at % width, column, node))
    nodes = np.unique(node)
    order, ptr = grouped(node, nodes)
    degree = np.diff(a.indptr)
    value = np.zeros((len(place), 2), dtype=np.float32)
    for start, stop in pack(np.asarray(a[nodes] @ np.diff(a_t.indptr).astype(np.float64)).ravel(), budget):
        chunk = nodes[start:stop]
        row, lookalike, overlap = overlaps(a, a_t, degree, chunk, 0.0)
        row_ptr = np.searchsorted(row, np.arange(len(chunk) + 1))
        for lo, hi in pack(np.bincount(row, weights=degree[lookalike].astype(np.float64), minlength=len(chunk)), budget):
            block = slice(row_ptr[lo], row_ptr[hi])
            keys, _, _, squared = support(a, row[block] - lo, lookalike[block], overlap[block], hi - lo, grid)
            mine = order[ptr[start + lo] : ptr[start + hi]]
            holder = np.searchsorted(chunk[lo:hi], node[mine])
            far, near = (look_up(keys, squared, (holder * 2 + k) * entries + column[mine]) for k in (0, 1))
            value[mine] = np.stack([far + near, near], axis=1)
    return {"answer_place": place, "answer_support": value}


def sample_edges(valid: Triples, num_relations: int, seed: int = 0, sample: int = 30_000, per_relation: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """The edges ``cleangat.graph_lookalikes`` compares with the same arguments, and which of them are its uniform sample."""
    return held_out_sample(valid, num_relations, np.random.default_rng(seed), sample, per_relation)


def count_ends(shards: list[dict], order: np.ndarray, block: int = 2000) -> np.ndarray:
    """``better_and_equal`` for each of ``ENDS``, the questions in ``order``: (Q, len(ENDS), 2, 2)."""
    filtered, first, kept = (np.concatenate([s[key] for s in shards])[order] for key in ("filtered", "first", "kept_support"))
    answer = np.zeros(kept.shape, dtype=np.float32)
    for s in shards:
        answer.reshape(-1, 2)[s["answer_place"]] = s["answer_support"]
    out = np.zeros((len(kept), len(ENDS), 2, 2), dtype=np.int32)
    for at in range(0, len(kept), block):
        part = slice(at, at + block)
        scores = (answer[part, :, 0], answer[part, :, 1], kept[part, :, 0] + answer[part, :, 0], kept[part, :, 1] + answer[part, :, 1])
        # single precision holds about seven digits: compare to five decimals, so that equal support stays equal
        out[part] = np.stack([better_and_equal(score.astype(np.float64).round(5), filtered[part], first[part]) for score in scores], axis=1)
    return out


def assemble(shards: list[dict], sampled: np.ndarray, valid: Triples) -> dict:
    """The shards in edge order, every measure (edges, 2 sides, ...). ``counts`` follows ``SCORERS + ENDS``."""
    edge, side = (np.concatenate([s[key] for s in shards]) for key in ("edge", "side"))
    order = np.lexsort((side, edge))
    if not np.array_equal(edge[order], np.repeat(sampled, 2)) or not np.array_equal(side[order], np.tile([0, 1], len(sampled))):
        raise ValueError("The shards do not hold each sampled edge once from each end")
    edges = valid.take(sampled)
    out = {"src": edges.src, "rel": edges.rel, "dst": edges.dst}
    for key in shards[0]:
        if key not in ("edge", "side", "filtered", "first", "kept_support", "answer_place", "answer_support"):
            value = np.concatenate([s[key] for s in shards])[order]
            out[key] = value.reshape(len(sampled), 2, *value.shape[1:])
    out["counts"] = np.concatenate([out["counts"], count_ends(shards, order).reshape(len(sampled), 2, len(ENDS), 2, 2)], axis=2)
    return out


def collect(shards: list[dict], sampled: np.ndarray, valid: Triples, copying: dict, closest: np.ndarray, models: dict[str, dict], num_nodes: int, num_relations: int) -> dict:
    """``assemble``, with the saved ranks of each method beside it.

    ``closest`` is the (T, 2) similarity of the closest node that has the edge,
    in the order of ``copying``. Fails if the copying scores recomputed here
    could not have given the ranks that were saved.
    """
    out, edges = assemble(shards, sampled, valid), valid.take(sampled)
    rows = align_ranks(copying, edges, num_nodes, num_relations)
    saved = copying["ranks"][rows]
    better, equal = (out["counts"][:, :, SCORERS.index("copying"), k, 0] for k in (0, 1))
    wrong = (saved < better + 1) | (saved > better + equal + 1)
    if wrong.any() or not np.array_equal(copying["rivals"][rows], out["rivals"][:, :, 0]):
        raise ValueError(f"{int(wrong.sum())} of the saved copying ranks do not match the scores computed here")
    out |= {"rank_copying": saved, "closest": closest[rows]}
    for name, ranks in models.items():
        out[f"rank_{name}"] = ranks["ranks"][align_ranks(ranks, edges, num_nodes, num_relations)]
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="What the wrong answers have going for them, question by question")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "collect"):
        sub = commands.add_parser(name)
        sub.add_argument("--inputs-dir", type=Path, required=True)
        sub.add_argument("--shards-dir", type=Path, required=True)
        sub.add_argument("--num-shards", type=int, required=True)
        sub.add_argument("--sample", type=int, default=30_000, help="validation edges in the uniform sample, as cleangat.graph_lookalikes draws it")
        sub.add_argument("--per-relation", type=int, default=300, help="further validation edges per relation")
    commands.choices["run"].add_argument("--shard", type=int, required=True)
    commands.choices["run"].add_argument("--filter-reversed", action="store_true", help="as cleangat.similarity")
    commands.choices["collect"].add_argument("--copying", type=Path, required=True, help="the rank file of cleangat.similarity merge")
    commands.choices["collect"].add_argument("--ranks", nargs="+", required=True, metavar="NAME=PATH", help="rank files of cleangat.evaluate --ranks-output")
    commands.choices["collect"].add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    triples, num_nodes, num_relations = load_edges(args.inputs_dir)
    sampled, uniform = sample_edges(triples["valid"], num_relations, sample=args.sample, per_relation=args.per_relation)
    path = lambda shard: args.shards_dir / f"shard_{shard:04d}_of_{args.num_shards:04d}.npz"
    if args.command == "run":
        args.shards_dir.mkdir(parents=True, exist_ok=True)
        np.savez(path(args.shard), **run_shard(triples, num_nodes, num_relations, sampled, args.shard, args.num_shards, filter_reversed=args.filter_reversed))
        return
    shards = [dict(np.load(path(shard))) for shard in range(args.num_shards)]
    with np.load(args.copying) as saved:
        closest = saved["best_overlap"]
    models = {name: load_ranks(Path(file)) for name, _, file in (item.partition("=") for item in args.ranks)}
    out = collect(shards, sampled, triples["valid"], similarity_ranks(args.copying), closest, models, num_nodes, num_relations)
    np.savez_compressed(args.output, uniform=uniform, **out)
    print(f"{len(sampled):,} edges, {int(uniform.sum()):,} of them the uniform sample; wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
