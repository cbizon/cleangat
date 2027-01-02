"""What makes ogbl-biokg different: the numbers behind docs/pilot/ogbl-biokg.md.

  - ``summary``  from the per-question files of ``cleangat.candidate_support``, one a graph: how each way of copying and RotatE do on edges
                 with and without a near-copy, by relation, and with each block of ogbl-biokg's relations left out.
  - ``linked``   side effects: how wrong answers that are linked to the kept drug by another side effect are ranked.
  - ``cuts``     function to function: RotatE and copying on the hidden edges whose two-step paths were cut (``cleangat.biokg_variants``).
  - ``variants`` side effects: the scores of the altered graphs.

  - ``composition``  how each graph is made up: edges listed both ways, edges that share their pair with another relation, and so on.
  - ``hierarchy``    function to function: how many of its links join a Gene Ontology term to one above it, and how many of those
                     follow from other links. The ontology is read from a ROBOKOP dump.

Each writes one small JSON file.
"""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from cleangat.biokg_variants import FUNCTION, side_effect_relations
from cleangat.candidate_support import ENDS, NEAR, SCORERS, assemble, better_and_equal, expected_reciprocal, first_drawn, run_shard
from cleangat.features import load_node_table, load_relation_names
from cleangat.graph_data import KnownTriples, RelationPools, Triples, pair_keys
from cleangat.graph_lookalikes import by_degree
from cleangat.relation_scores import rank_correlation
from cleangat.similarity import DEFAULT_NUM_CANDIDATES, load_edges, shard_queries

MIN_SAMPLED = 200  # a relation is reported when at least this many of its hidden edges were looked at
WRONG_BANDS = (0, 1, 5, 20)  # wrong answers backed at least as strongly as the right one: none, 1 to 4, 5 to 19, 20 or more
METHODS = ("rotate", *SCORERS, *ENDS)


def blocks(names: list[str]) -> dict[str, np.ndarray]:
    """The relations of ogbl-biokg in five groups."""
    of = lambda keep: np.array([i for i, name in enumerate(names) if keep(name)], dtype=np.int64)
    out = {"function-function": of(lambda n: n == FUNCTION), "protein-function": of(lambda n: n == "protein-function"),
           "protein-protein": of(lambda n: n.startswith("protein-protein_")), "side effects": side_effect_relations(names)}
    grouped = np.concatenate(list(out.values()))
    return out | {"the rest": np.setdiff1d(np.arange(len(names)), grouped)}


def reciprocals(asked: dict) -> dict[str, np.ndarray]:
    """1/rank of each question, (edges, 2), for RotatE and each way of scoring. Ties are averaged over, except in the saved ranks."""
    out = {"rotate": 1.0 / asked["rank_rotate"]} if "rank_rotate" in asked else {}
    for i, name in enumerate(SCORERS + ENDS):
        out[name] = expected_reciprocal(asked["counts"][:, :, i, 0, 0], asked["counts"][:, :, i, 1, 0])
    return out


def means(values: dict[str, np.ndarray], where: np.ndarray) -> dict[str, float] | None:
    """The mean of each method over the marked edges or questions."""
    return {name: float(value[where].mean()) for name, value in values.items()} if where.any() else None


def backed_as_strongly(asked: dict) -> np.ndarray:
    """For each question, the wrong answers that near-copies at the kept end back at least as strongly as the right one."""
    return asked["counts"][:, :, SCORERS.index("near"), :, 0].sum(axis=2)


def describe(asked: dict, values: dict[str, np.ndarray], edges: np.ndarray) -> dict:
    """One set of edges: its size, its near-copies, what they back, and every method's MRR."""
    if not edges.any():
        return {"edges": 0}
    near = asked["closest"] >= NEAR
    some = near.any(axis=1)
    question = edges[:, None]
    at_kept, at_answer = near & question, ~near & some[:, None] & question
    out = {"edges": int(edges.sum()), "near_copy_share": float(some[edges].mean()),
           "mrr": means(values, edges), "mrr_near": means(values, edges & some), "mrr_far": means(values, edges & ~some),
           "near_at_kept_end": means(values, at_kept), "near_only_at_answers_end": means(values, at_answer)}
    if at_kept.any():
        wrong = backed_as_strongly(asked)[at_kept]
        weight = asked["weight"][at_kept]
        out |= {"questions_near": int(at_kept.sum()), "wrong_backed_as_strongly": {"median": float(np.median(wrong)),
                "bands": [float(((wrong >= low) & (wrong < high)).mean()) for low, high in zip(WRONG_BANDS, (*WRONG_BANDS[1:], np.inf))]},
                "near_supported": float(np.median(asked["near_supported"][at_kept][:, 0])),
                "near_copies": float(np.median(asked["near_copies"][at_kept])),
                "near_copies_with_the_answer": float((asked["near_holders"][at_kept] / asked["near_copies"][at_kept]).mean()),
                "answers_support_from_near_copies": float(np.median(weight[:, 1] / weight[:, 0]))}
    return out


def by_closeness(asked: dict) -> list[dict]:
    """How often near-copies at the kept end single out the right answer, by the similarity of the closest one that has it."""
    closest, wrong, uniform = asked["closest"], backed_as_strongly(asked), asked["uniform"][:, None]
    rows = []
    for low in (0.5, 0.6, 0.7, 0.8, 0.9):
        where = uniform & (closest >= low) & (closest < (low + 0.1 if low < 0.9 else np.inf))
        rows.append({"low": low, "questions": int(where.sum()), "singled_out": float((wrong[where] == 0).mean()) if where.any() else None})
    return rows


def degree_pattern(asked: dict, values: dict[str, np.ndarray], edges: np.ndarray) -> dict:
    """RotatE and copying by the degree of the less connected node, and how well that and similarity order the edges."""
    degree, closest = asked["degree"].min(axis=1)[edges], asked["closest"].max(axis=1)[edges]
    out = {"similarity_with_degree": rank_correlation(closest, degree.astype(float))}
    for name in ("rotate", "copying"):
        score = values[name].mean(axis=1)[edges]
        out[name] = {"by_degree": by_degree(degree, closest, score), "with_degree": rank_correlation(degree.astype(float), score), "with_similarity": rank_correlation(closest, score)}
    return out


def summarise_graph(asked: dict, names: list[str]) -> dict:
    values, uniform = reciprocals(asked), asked["uniform"]
    sampled = np.bincount(asked["rel"], minlength=len(names))
    share = np.bincount(asked["rel"][uniform], minlength=len(names)) / uniform.sum()
    return {"all": describe(asked, values, uniform), "degree": degree_pattern(asked, values, uniform), "by_closeness": by_closeness(asked),
            "relations": [{"name": names[r], "share": float(share[r])} | describe(asked, values, asked["rel"] == r) for r in np.flatnonzero(sampled >= MIN_SAMPLED)]}


def leave_out(asked: dict, names: list[str]) -> dict:
    """ogbl-biokg again with each block left out, and each block alone. The models are not retrained: only the questions change."""
    values, uniform = reciprocals(asked), asked["uniform"]
    out = {}
    for name, relations in blocks(names).items():
        inside = np.isin(asked["rel"], relations)
        out[name] = {"share": float(inside[uniform].mean()), "alone": describe(asked, values, uniform & inside),
                     "without": describe(asked, values, uniform & ~inside), "degree_without": degree_pattern(asked, values, uniform & ~inside)}
    asks = asked["rel"] == names.index(FUNCTION)
    less = asked["degree"] <= asked["degree"][:, ::-1]
    out["function-function"]["by_kept_end"] = {"less connected": means(values, asks[:, None] & less), "more connected": means(values, asks[:, None] & ~less)}
    return out


def model_scores(checkpoint_dir: Path, queries: dict, batch: int = 400) -> np.ndarray:
    """A trained model's score for every candidate of every question, (Q, candidates)."""
    import torch

    from cleangat.kge import load_kge

    (path,) = checkpoint_dir.glob("checkpoint_epoch_*.pt")
    model = load_kge(torch.load(path, map_location="cpu", weights_only=False), torch.device("cpu"))
    kept = np.broadcast_to(queries["node"][:, None], queries["nodes"].shape)
    keeps_subject = (queries["side"] == 0)[:, None]
    parts = (np.where(keeps_subject, kept, queries["nodes"]), np.broadcast_to(queries["rel"][:, None], kept.shape), np.where(keeps_subject, queries["nodes"], kept))
    with torch.no_grad():
        scored = [model(*(torch.as_tensor(p[i : i + batch].reshape(-1).astype(np.int64)) for p in parts)).numpy() for i in range(0, len(kept), batch)]
    return np.concatenate(scored).reshape(kept.shape).astype(np.float64)


def questions(triples: dict[str, Triples], edges: np.ndarray, num_nodes: int, num_relations: int, num_candidates: int = DEFAULT_NUM_CANDIDATES) -> dict:
    """The questions of the given validation edges, with the candidates every evaluation ranks."""
    known = KnownTriples.from_triples(list(triples.values()), num_nodes, num_relations)
    return shard_queries(triples["valid"], RelationPools.from_train(triples["train"], num_relations), known, np.random.default_rng(0), num_candidates, 0, 1,
                         only=np.isin(np.arange(len(triples["valid"])), edges))


def ranked_among(score: np.ndarray, filtered: np.ndarray) -> dict:
    """MRR, and the mean share of the wrong answers that are ranked above the right one (a tie counts half)."""
    counts = better_and_equal(score, filtered, np.ones(filtered.shape, dtype=bool))[:, :, 0]
    usable = (~filtered[:, 1:]).sum(axis=1)
    asked = usable > 0
    return {"mrr": float(expected_reciprocal(counts[:, 0], counts[:, 1]).mean()), "wrong_above": float(((counts[:, 0] + counts[:, 1] / 2)[asked] / usable[asked]).mean())}


def linked_by_another(triples: dict[str, Triples], names: list[str], num_nodes: int, runs: dict[str, Path], sample: int = 8000, num_candidates: int = DEFAULT_NUM_CANDIDATES) -> dict:
    """Side effects: each method against all wrong answers, those linked to the kept drug by another side effect in training, and the others."""
    relations = side_effect_relations(names)
    train, valid = triples["train"], triples["valid"]
    of_block = np.flatnonzero(np.isin(valid.rel, relations))
    chosen = np.random.default_rng(0).choice(of_block, size=min(sample, len(of_block)), replace=False)
    asked = questions(triples, chosen, num_nodes, len(names), num_candidates)
    inside = np.isin(train.rel, relations)
    joined = np.unique(pair_keys(train.src[inside], train.dst[inside], num_nodes))
    linked = np.isin(pair_keys(np.broadcast_to(asked["node"][:, None], asked["nodes"].shape), asked["nodes"], num_nodes), joined)
    popular = np.bincount(np.concatenate([train.rel * 2 * num_nodes + train.dst, (train.rel * 2 + 1) * num_nodes + train.src]), minlength=2 * len(names) * num_nodes)
    scores = {"guessing": np.zeros(asked["nodes"].shape), "popular": popular[(asked["rel"] * 2 + asked["side"])[:, None] * num_nodes + asked["nodes"]].astype(float)}
    scores |= {name: model_scores(path, asked) for name, path in runs.items()}
    everything = np.concatenate([np.concatenate([getattr(t, f)[np.isin(t.rel, relations)] for t in triples.values()])[None] for f in ("src", "rel", "dst")])
    of_pair = np.bincount(np.unique(pair_keys(everything[0], everything[2], num_nodes), return_inverse=True)[1]) / 2  # each is listed both ways
    only = lambda keep: asked["filtered"] | np.concatenate([np.zeros((len(linked), 1), dtype=bool), ~keep[:, 1:]], axis=1)
    return {"questions": len(linked), "relations": len(relations), "pairs": len(of_pair), "relations_per_pair": float(np.median(of_pair)),
            "answer_linked": float(linked[:, 0].mean()), "wrong_linked": float(linked[:, 1:][~asked["filtered"][:, 1:]].mean()),
            "scores": {name: {"all": ranked_among(score, asked["filtered"]), "linked": ranked_among(score, only(linked)), "not_linked": ranked_among(score, only(~linked))}
                       for name, score in scores.items()}}


def cut_effect(variants_dir: Path, runs_dir: Path, seeds: tuple[int, ...], workers: int, num_candidates: int = DEFAULT_NUM_CANDIDATES) -> dict:
    """The target edges under each of the three hierarchies: the same questions and candidates, asked of each graph's copying and of each graph's RotatE."""
    full, num_nodes, num_relations = load_edges(variants_dir / "functions")
    with np.load(variants_dir / "cuts.npz") as saved:
        cuts = {key: saved[key] for key in saved.files}
    targets = np.sort(cuts["edge"])
    asked = questions(full, targets, num_nodes, num_relations, num_candidates)
    place = np.lexsort((asked["side"], asked["edge"]))
    low_kept = None
    out = {"targets": len(targets), "cuts": len(cuts["high"]), "looked_at": int(cuts["looked_at"]), "no_path": int(cuts["no_path"]), "no_match": int(cuts["no_match"]), "graphs": {}}
    for graph in ("functions", "functions_others_cut", "functions_paths_cut"):
        triples, *_ = load_edges(variants_dir / graph)
        work = partial(run_shard, triples, num_nodes, num_relations, targets, num_shards=4 * workers, num_candidates=num_candidates, drawn_from=full["train"])
        with ProcessPoolExecutor(workers) as pool:
            counted = assemble(list(pool.map(work, range(4 * workers))), targets, full["valid"])
        if low_kept is None:
            low_kept = counted["degree"] <= counted["degree"][:, ::-1]  # which end is less connected, before anything is cut
        values = reciprocals(counted)
        for seed in seeds:
            score = model_scores(runs_dir / graph / f"rotate-seed{seed}", asked)
            counts = better_and_equal(score, asked["filtered"], np.ones(asked["filtered"].shape, dtype=bool))[place, :, 0]
            values[f"rotate_seed{seed}"] = expected_reciprocal(counts[:, 0], counts[:, 1]).reshape(len(targets), 2)
        out["graphs"][graph] = {"mrr": means(values, np.ones(len(targets), dtype=bool)), "less_connected_kept": means(values, low_kept), "more_connected_kept": means(values, ~low_kept),
                                "standard_error": {name: float(value.mean(axis=1).std() / np.sqrt(len(targets))) for name, value in values.items()}}
        print(graph, {name: round(v, 3) for name, v in out["graphs"][graph]["mrr"].items()}, flush=True)
    return out


def variant_scores(variants_dir: Path, runs_dir: Path) -> dict:
    """The side-effect graphs: MRR of copying, RotatE, DistMult, popularity and guessing, each on that graph's own hidden edges."""
    out = {}
    for graph in ("drugs", "drugs_shuffled", "drugs_by_edge", "drugs_merged", "drugs_merged_shuffled"):
        triples, num_nodes, num_relations = load_edges(variants_dir / graph)
        row = {}
        for model in ("rotate", "distmult"):
            with np.load(runs_dir / graph / f"{model}-seed0" / "valid_ranks.npz") as saved:
                row[model] = float((1.0 / saved["ranks"]).mean())
        with np.load(runs_dir / graph / "copying" / "ranks.npz") as saved:
            row["copying"] = float((1.0 / saved["rank"][:, :, 3, 0]).mean())
            rivals, closest = saved["rivals"], saved["best_overlap"]
        row["guessing"] = float(expected_reciprocal(np.zeros(rivals.size, dtype=np.int64), rivals.ravel().astype(np.int64)).mean())
        valid = triples["valid"]
        chosen = np.random.default_rng(0).choice(len(valid), size=min(6000, len(valid)), replace=False)
        asked = questions(triples, chosen, num_nodes, num_relations)
        popular = np.bincount(triples["train"].rel * num_nodes + triples["train"].dst, minlength=num_relations * num_nodes)  # every edge is listed both ways
        row["popular"] = ranked_among(popular[asked["rel"][:, None] * num_nodes + asked["nodes"]].astype(float), asked["filtered"])["mrr"]
        out[graph] = {"valid_edges": len(valid), "relations": num_relations, "near_copy_share": float((closest.max(axis=1) >= NEAR).mean()),
                      "median_similarity": float(np.median(closest.max(axis=1))), "wrong_answers": float(rivals.mean()), "mrr": row}
    return out


def composition(triples: dict[str, Triples], node_type: np.ndarray, num_nodes: int, num_relations: int) -> dict:
    """The make-up of a whole graph, hidden edges included. Shares are of its edges as stored."""
    src, rel, dst = (np.concatenate([getattr(t, f) for t in triples.values()]) for f in ("src", "rel", "dst"))
    key = (src * num_relations + rel) * num_nodes + dst
    pair = pair_keys(src, dst, num_nodes)
    links = np.unique(np.stack([pair, rel]), axis=1)[0]  # each relation of each pair once, whichever way it is listed
    relations = np.unique(links, return_counts=True)[1]
    degree = np.bincount(np.concatenate([src, dst]), minlength=num_nodes)
    counts = np.sort(np.bincount(rel))[::-1]
    return {"nodes": int((degree > 0).sum()), "edges": len(src), "relations": len(np.unique(rel)), "pairs": len(relations),
            "both_ways": float(np.isin((dst * num_relations + rel) * num_nodes + src, key).mean()),
            "pair_has_other_relation": float(relations[relations > 1].sum() / relations.sum()),
            "within_type": float((node_type[src] == node_type[dst]).mean()), "node_types": len(np.unique(node_type)),
            "largest_two_relations": float(counts[:2].sum() / counts.sum()), "median_degree": float(np.median(degree[degree > 0]))}


def read_parents(edges_file: Path) -> dict[str, set[str]]:
    """Gene Ontology term -> terms it is a subclass of, from a gzipped KGX edge file."""
    parents: dict[str, set[str]] = {}
    with gzip.open(edges_file, "rt") as handle:
        for line in handle:
            if "subclass_of" in line and '"GO:' in line:
                edge = json.loads(line)
                if edge["predicate"] == "biolink:subclass_of" and edge["subject"].startswith("GO:") and edge["object"].startswith("GO:"):
                    parents.setdefault(edge["subject"], set()).add(edge["object"])
                    parents.setdefault(edge["object"], set())
    return parents


def ancestors(parents: dict[str, set[str]]) -> dict[str, set[str]]:
    """Every term above each term, however far up. A term is never above itself."""
    out = {}
    for term in parents:
        seen, waiting = set(), [term]
        while waiting:
            new = parents.get(waiting.pop(), set()) - seen
            seen |= new
            waiting.extend(new)
        out[term] = seen - {term}
    return out


def hierarchy(pairs: set[tuple[str, str]], parents: dict[str, set[str]], seed: int = 0) -> dict:
    """How much of a set of undirected links between terms is a hierarchy, and how much of that the other links imply.

    A link from a term to one above it is implied when some term between the two is linked to both. Only links whose terms are both in
    ``parents`` can be judged. ``one_above_other_shuffled`` is the same share after the second terms are dealt out again at random.
    """
    above = ancestors(parents)
    known = sorted(pair for pair in pairs if pair[0] in above and pair[1] in above)
    upward = lambda a, b: (a, b) if b in above[a] else (b, a) if a in above[b] else None
    links = [link for link in (upward(a, b) for a, b in known) if link]
    linked_up: dict[str, set[str]] = {}
    for low, high in links:
        linked_up.setdefault(low, set()).add(high)
    implied = sum(any(high in linked_up.get(middle, ()) for middle in linked_up[low]) for low, high in links)
    dealt = np.random.default_rng(seed).permutation(len(known))
    return {"links": len(pairs), "both_terms_known": len(known), "one_above_other": len(links) / len(known),
            "one_above_other_shuffled": sum(upward(known[i][0], known[j][1]) is not None for i, j in enumerate(dealt)) / len(known),
            "implied_by_other_links": implied / len(links)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="What makes ogbl-biokg different")
    commands = parser.add_subparsers(dest="command", required=True)
    summary = commands.add_parser("summary")
    summary.add_argument("--graph", nargs="+", required=True, metavar="NAME=INPUTS_DIR=QUESTIONS", help="a graph's inputs directory and its file from cleangat.candidate_support collect")
    linked = commands.add_parser("linked")
    linked.add_argument("--inputs-dir", type=Path, required=True)
    linked.add_argument("--runs", nargs="+", required=True, metavar="NAME=DIR", help="run directories of cleangat.kge")
    made_of = commands.add_parser("composition")
    made_of.add_argument("--graph", nargs="+", required=True, metavar="NAME=INPUTS_DIR", help="inputs directories that have a nodes.tsv")
    tree = commands.add_parser("hierarchy")
    tree.add_argument("--inputs-dir", type=Path, required=True)
    tree.add_argument("--ontology-edges", type=Path, required=True, help="edges.jsonl.gz of a ROBOKOP dump, before any filtering")
    for name in ("cuts", "variants"):
        sub = commands.add_parser(name)
        sub.add_argument("--variants-dir", type=Path, required=True)
        sub.add_argument("--runs-dir", type=Path, required=True)
    commands.choices["cuts"].add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    commands.choices["cuts"].add_argument("--workers", type=int, default=1)
    for sub in commands.choices.values():
        sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "summary":
        out = {}
        for item in args.graph:
            name, inputs_dir, path = item.split("=")
            names = load_relation_names(Path(inputs_dir))
            with np.load(path) as saved:
                asked = {key: saved[key] for key in saved.files}
            out[name] = summarise_graph(asked, names)
            if name == "ogbl_biokg":
                out[name]["blocks"] = leave_out(asked, names)
    elif args.command == "linked":
        triples, num_nodes, _ = load_edges(args.inputs_dir)
        out = linked_by_another(triples, load_relation_names(args.inputs_dir), num_nodes, {name: Path(path) for name, _, path in (item.partition("=") for item in args.runs)})
    elif args.command == "composition":
        out = {}
        for name, _, inputs_dir in (item.partition("=") for item in args.graph):
            triples, num_nodes, num_relations = load_edges(Path(inputs_dir))
            out[name] = composition(triples, load_node_table(Path(inputs_dir)).primary_type, num_nodes, num_relations)
    elif args.command == "hierarchy":
        triples, _, _ = load_edges(args.inputs_dir)
        name, relation = load_node_table(args.inputs_dir).names, load_relation_names(args.inputs_dir).index(FUNCTION)
        pairs = {tuple(sorted((name[s], name[d]))) for part in triples.values() for s, d in zip(part.src[part.rel == relation], part.dst[part.rel == relation]) if s != d}
        out = hierarchy(pairs, read_parents(args.ontology_edges))
    elif args.command == "cuts":
        out = cut_effect(args.variants_dir, args.runs_dir, tuple(args.seeds), args.workers)
    else:
        out = variant_scores(args.variants_dir, args.runs_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out) + "\n")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
