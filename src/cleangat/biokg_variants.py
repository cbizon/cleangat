"""Altered copies of ogbl-biokg, each changing one thing that might make it hard to predict.

Two blocks of its relations are taken out and looked at by themselves.

**Side effects.** 37 relations join two drugs that, taken together, cause a
kind of side effect. ``drug_variants`` writes:

  - ``drugs``           those relations only, with the hidden edges of the full graph. Every relation of a drug pair is hidden together.
  - ``drugs_by_edge``   the same edges, but each relation of a pair is hidden or not by itself.
  - ``drugs_merged``    one relation in place of the 37, with the hidden pairs of ``drugs``.
  - ``drugs_shuffled``  partners exchanged at random: every drug keeps its number of partners, and nothing else about who its partners are
                        survives. A pair's relations and its being hidden move with it.
  - ``drugs_merged_shuffled``  both.

**Function to function.** ``function_variants`` writes the hierarchy alone,
and two thinned copies. For a set of hidden edges, the *targets*, one copy
loses every two-step path between the two ends. It loses them by the steps at
the better connected end, so the less connected end keeps all its edges, and
the nodes it could be copied from keep theirs. The other copy loses as many
edges of the same nodes that are on no such path, to nodes about as well
connected. An edge that is cut is stored with the test edges, so that it still
counts as true.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from cleangat.graph_data import SPLIT_IDS, Triples, pair_keys
from cleangat.similarity import load_edges

FUNCTION = "function-function"


def side_effect_relations(names: list[str]) -> np.ndarray:
    """The drug to drug relations named for a kind of disease; the other one is structural similarity."""
    return np.array([i for i, name in enumerate(names) if name.startswith("drug-drug_") and name != "drug-drug_struct_sim"])


def only_relations(triples: dict[str, Triples], relations: np.ndarray) -> dict[str, Triples]:
    """The edges of ``relations``, renumbered from 0 in the order given."""
    place = np.full(max(int(t.rel.max()) for t in triples.values() if len(t)) + 1, -1)
    place[relations] = np.arange(len(relations))
    kept = {name: t.take(np.flatnonzero(place[t.rel] >= 0)) for name, t in triples.items()}
    return {name: Triples(t.src, place[t.rel], t.dst) for name, t in kept.items()}


def merged(triples: dict[str, Triples], num_nodes: int) -> dict[str, Triples]:
    """One relation in place of all, each ordered pair once."""
    out = {}
    for name, t in triples.items():
        key = np.unique(t.src * num_nodes + t.dst)
        out[name] = Triples(key // num_nodes, np.zeros(len(key), dtype=np.int64), key % num_nodes)
    return out


def hidden_by_edge(triples: dict[str, Triples], num_nodes: int, rng: np.random.Generator) -> dict[str, Triples]:
    """The same edges with as large a share hidden, drawn for each pair and relation by itself; an edge and its reverse stay together."""
    src, rel, dst = (np.concatenate([getattr(t, f) for t in triples.values()]) for f in ("src", "rel", "dst"))
    units, unit = np.unique(pair_keys(src, dst, num_nodes) * (int(rel.max()) + 1) + rel, return_inverse=True)
    shares = np.array([len(triples[name]) for name in triples]) / len(src)
    side = np.searchsorted(np.cumsum(shares)[:-1], rng.random(len(units)), side="right")[unit]
    return {name: Triples(src[side == i], rel[side == i], dst[side == i]) for i, name in enumerate(triples)}


def exchange_partners(a: np.ndarray, b: np.ndarray, num_nodes: int, rng: np.random.Generator, rounds: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """The pairs (a, b) with partners swapped between random pairs, ``rounds`` tries a pair.

    Each node is in as many pairs as before, no pair joins a node to itself
    and no pair appears twice.
    """
    a, b = a.copy(), b.copy()
    present = set(pair_keys(a, b, num_nodes).tolist())
    if len(present) != len(a):
        raise ValueError("The pairs must be distinct")
    for i, j, flip in zip(rng.integers(len(a), size=rounds * len(a)), rng.integers(len(a), size=rounds * len(a)), rng.random(rounds * len(a)) < 0.5):
        p, q, r, s = int(a[i]), int(b[i]), int(a[j]), int(b[j])
        if flip:
            r, s = s, r
        new = [min(x, y) * num_nodes + max(x, y) for x, y in ((p, s), (r, q))]
        if i == j or p == s or r == q or new[0] == new[1] or new[0] in present or new[1] in present:
            continue
        present -= {min(p, q) * num_nodes + max(p, q), min(r, s) * num_nodes + max(r, s)}
        present |= set(new)
        a[i], b[i], a[j], b[j] = p, s, r, q
    return a, b


def shuffled(triples: dict[str, Triples], num_nodes: int, rng: np.random.Generator) -> dict[str, Triples]:
    """Partners exchanged within each split, so that the hidden edges too say nothing but how many partners a drug has.

    The edges of a split must be listed both ways. Exchanging within a split
    could put a hidden pair where a training pair is, so the exchange runs over
    all pairs at once and each pair keeps its split and its relations.
    """
    src, rel, dst = (np.concatenate([getattr(t, f) for t in triples.values()]) for f in ("src", "rel", "dst"))
    split = np.repeat(np.arange(len(triples)), [len(t) for t in triples.values()])
    keys, pair = np.unique(pair_keys(src, dst, num_nodes), return_inverse=True)
    a, b = exchange_partners(keys // num_nodes, keys % num_nodes, num_nodes, rng)
    forward = src < dst
    new_src, new_dst = np.where(forward, a[pair], b[pair]), np.where(forward, b[pair], a[pair])
    return {name: Triples(new_src[split == i], rel[split == i], new_dst[split == i]) for i, name in enumerate(triples)}


def neighbour_matrix(t: Triples, num_nodes: int) -> sparse.csr_matrix:
    matrix = sparse.csr_matrix((np.ones(len(t), dtype=np.int64), (t.src, t.dst)), shape=(num_nodes, num_nodes))
    matrix.data[:] = 1
    matrix.sort_indices()
    return matrix


def choose_cuts(triples: dict[str, Triples], num_nodes: int, rng: np.random.Generator, most: int) -> dict[str, np.ndarray]:
    """Target hidden edges, and for each the steps to cut and as many others to cut instead.

    The graph has one relation, listed both ways. For a hidden edge between
    ``low`` (fewer training edges) and ``high``, the steps are the edges from
    ``high`` to the nodes that both ends are joined to. The replacements are
    edges of ``high`` to nodes that ``low`` is not joined to, each as close as
    can be had in number of edges to the one it stands in for. A node is an
    end of one target at most. Returns ``edge`` (positions in the validation
    edges) and, for each cut, ``target``, ``high``, ``on_path`` and ``off_path``.
    """
    beside, valid = neighbour_matrix(triples["train"], num_nodes), triples["valid"]
    degree = np.diff(beside.indptr)
    of = lambda node: beside.indices[beside.indptr[node] : beside.indptr[node + 1]]
    used = np.zeros(num_nodes, dtype=bool)
    edges, cuts, looked_at, no_path, no_match = [], [], 0, 0, 0
    for edge in rng.permutation(len(valid)):
        if len(edges) == most:
            break
        low, high = int(valid.src[edge]), int(valid.dst[edge])
        if degree[low] > degree[high]:
            low, high = high, low
        if used[low] or used[high]:
            continue
        looked_at += 1
        between = np.intersect1d(of(low), of(high))
        others = np.setdiff1d(of(high), np.append(of(low), low))
        if not len(between):
            no_path += 1
            continue
        if len(others) < len(between):
            no_match += 1
            continue
        others = others[np.argsort(degree[others], kind="stable")]
        free = np.ones(len(others), dtype=bool)
        chosen = []
        for node in between[np.argsort(-degree[between], kind="stable")]:
            left = np.flatnonzero(free)
            pick = left[np.argmin(np.abs(np.log(degree[others[left]] / degree[node])))]
            free[pick] = False
            chosen.append((len(edges), high, node, others[pick]))
        cuts += chosen
        edges.append(edge)
        used[[low, high]] = True
    target, high, on_path, off_path = np.array(cuts).T
    return {"edge": np.array(edges), "target": target, "high": high, "on_path": on_path, "off_path": off_path,
            "looked_at": np.int64(looked_at), "no_path": np.int64(no_path), "no_match": np.int64(no_match)}


def without_pairs(triples: dict[str, Triples], a: np.ndarray, b: np.ndarray, num_nodes: int) -> dict[str, Triples]:
    """Training edges between ``a`` and ``b``, both ways, moved to the end of the test edges."""
    train, test = triples["train"], triples["test"]
    cut = np.isin(pair_keys(train.src, train.dst, num_nodes), pair_keys(a, b, num_nodes))
    moved = train.take(np.flatnonzero(cut))
    return {**triples, "train": train.take(np.flatnonzero(~cut)), "test": Triples(*(np.concatenate([getattr(test, f), getattr(moved, f)]) for f in ("src", "rel", "dst")))}


def write_variant(triples: dict[str, Triples], names: list[str], num_nodes: int, output_dir: Path) -> None:
    """An inputs directory that ``cleangat.kge``, ``evaluate`` and ``similarity`` read. Its node features are one column of zeros, which none of the three use."""
    output_dir.mkdir(parents=True)
    fields = {f: np.concatenate([getattr(t, f) for t in triples.values()]) for f in ("src", "rel", "dst")}
    split = np.repeat([SPLIT_IDS[name] for name in triples], [len(t) for t in triples.values()])
    np.savez(output_dir / "edges.npz", src=fields["src"].astype(np.int32), dst=fields["dst"].astype(np.int32), edge_type=fields["rel"].astype(np.int32), split=split.astype(np.uint8))
    np.save(output_dir / "node_categories.npy", np.ones((num_nodes, 1), dtype=np.uint8))
    np.save(output_dir / "text_embeddings.npy", np.zeros((num_nodes, 1), dtype=np.float16))
    counts = np.bincount(fields["rel"], minlength=len(names))
    (output_dir / "edge_types.json").write_text(json.dumps([{"name": name, "count": int(count)} for name, count in zip(names, counts)]) + "\n")


def drug_variants(triples: dict[str, Triples], names: list[str], num_nodes: int, seed: int = 0) -> dict[str, tuple[dict[str, Triples], list[str]]]:
    relations = side_effect_relations(names)
    own = [names[r] for r in relations]
    drugs = only_relations(triples, relations)
    mixed = shuffled(drugs, num_nodes, np.random.default_rng(seed))
    return {"drugs": (drugs, own), "drugs_by_edge": (hidden_by_edge(drugs, num_nodes, np.random.default_rng(seed)), own), "drugs_shuffled": (mixed, own),
            "drugs_merged": (merged(drugs, num_nodes), ["any side effect"]), "drugs_merged_shuffled": (merged(mixed, num_nodes), ["any side effect"])}


def function_variants(triples: dict[str, Triples], names: list[str], num_nodes: int, targets: int, seed: int = 0) -> tuple[dict[str, tuple[dict[str, Triples], list[str]]], dict]:
    alone = only_relations(triples, np.array([names.index(FUNCTION)]))
    cuts = choose_cuts(alone, num_nodes, np.random.default_rng(seed), targets)
    return {"functions": (alone, [FUNCTION]), "functions_paths_cut": (without_pairs(alone, cuts["high"], cuts["on_path"], num_nodes), [FUNCTION]),
            "functions_others_cut": (without_pairs(alone, cuts["high"], cuts["off_path"], num_nodes), [FUNCTION])}, cuts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write altered copies of ogbl-biokg")
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--targets", type=int, default=2000, help="hidden function-function edges whose paths are cut")
    args = parser.parse_args(argv)
    triples, num_nodes, _ = load_edges(args.inputs_dir)
    names = [entry["name"] for entry in json.loads((args.inputs_dir / "edge_types.json").read_text())]
    functions, cuts = function_variants(triples, names, num_nodes, args.targets)
    for name, (variant, own) in (drug_variants(triples, names, num_nodes) | functions).items():
        write_variant(variant, own, num_nodes, args.output_dir / name)
        print(name, {split: len(t) for split, t in variant.items()}, flush=True)
    np.savez(args.output_dir / "cuts.npz", **cuts)
    print({key: int(cuts[key]) for key in ("looked_at", "no_path", "no_match")}, len(cuts["edge"]), "targets,", len(cuts["high"]), "cuts", flush=True)


if __name__ == "__main__":
    main()
