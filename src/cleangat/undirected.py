"""What ranking costs a model when a graph's undirected edges are stored one way.

An undirected edge between A and B kept only as ``A r B`` leaves A among the
wrong answers for ``B r ?``, although the two are linked in training. DistMult
gives both directions one score, so it must rank such a candidate high.
``cleangat.evaluate --filter-reversed`` and ``cleangat.similarity run
--filter-reversed`` rank again without these candidates, in every relation.

In a relation that has a direction, the reversed edge is not known to be true,
so there the candidate was a fair wrong answer and removing it is not a
correction. This module takes both sets of ranks and applies the change to the
undirected relations only. Which those are:

  - ROBOKOP: the predicates Biolink 4.4.6 marks as symmetric.
  - Hetionet: the edge types whose name carries no direction and that join two nodes of one kind.
  - PrimeKG: every relation between two nodes of one type; the source lists all its edges both ways.
  - ogbl-biokg and FB15k-237: the relations that list at least half of their
    edges both ways. In both graphs the shares fall into two clear groups.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.features import load_relation_names
from cleangat.graph_data import Triples
from cleangat.graph_lookalikes import load_triples, similarity_ranks
from cleangat.no_twins import load_ranks

UNDIRECTED = {
    "robokop": ["physically_interacts_with", "overlaps", "directly_physically_interacts_with", "related_to", "genetically_associated_with", "genetically_interacts_with",
                "temporally_related_to", "correlated_with", "coexpressed_with", "colocalizes_with", "chemically_similar_to", "coexists_with", "similar_to", "interacts_with",
                "negatively_correlated_with", "positively_correlated_with", "homologous_to", "in_complex_with"],
    "hetionet": ["GiG (Gene - interacts - Gene)", "GcG (Gene - covaries - Gene)", "CrC (Compound - resembles - Compound)", "DrD (Disease - resembles - Disease)"],
    "primekg": ["drug_drug", "protein_protein", "bioprocess_bioprocess", "disease_disease", "phenotype_phenotype", "anatomy_anatomy", "molfunc_molfunc", "cellcomp_cellcomp",
                "pathway_pathway", "exposure_exposure"],
}
BOTH_WAYS = 0.5


def listed_both_ways(edges: Triples, num_nodes: int, num_relations: int) -> np.ndarray:
    """For each relation, the share of its edges whose reverse is an edge of the same relation (0 for a relation with no edges)."""
    key = lambda s, r, o: (r * num_nodes + s) * num_nodes + o
    reverse = np.isin(key(edges.dst, edges.rel, edges.src), key(edges.src, edges.rel, edges.dst))
    count = np.bincount(edges.rel, minlength=num_relations)
    return np.bincount(edges.rel, weights=reverse, minlength=num_relations) / np.maximum(count, 1)


def undirected_relations(graph: str, edges: Triples, num_nodes: int, names: list[str]) -> np.ndarray:
    """The ids of ``graph``'s undirected relations, by name where the source says and otherwise from how its edges are listed."""
    if graph in UNDIRECTED:
        unknown = sorted(set(UNDIRECTED[graph]) - set(names))
        if unknown:
            raise ValueError(f"Not relations of {graph}: {unknown}")
        return np.array([names.index(name) for name in UNDIRECTED[graph]])
    return np.flatnonzero(listed_both_ways(edges, num_nodes, len(names)) >= BOTH_WAYS)


def compare(usual: dict, filtered: dict, undirected: np.ndarray, names: list[str]) -> dict:
    """One predictor's MRR as usually ranked, filtered in every relation, and filtered in the undirected relations only."""
    if not all(np.array_equal(usual[key], filtered[key]) for key in ("src", "rel", "dst")):
        raise ValueError("The two rank files do not rank the same edges in the same order")
    rel = usual["rel"]
    before, after = ((1.0 / ranks["ranks"]).mean(axis=1) for ranks in (usual, filtered))
    removed = (usual["rivals"] - filtered["rivals"]).astype(np.int64)
    if (removed < 0).any():
        raise ValueError("Filtering added rivals, so the two files do not rank against the same candidates")
    acts = np.isin(rel, undirected)
    per_relation = [
        {"name": names[r], "edges": int((rel == r).sum()), "undirected": bool(r in undirected), "removed_per_query": float(removed[rel == r].mean()),
         "mrr": float(before[rel == r].mean()), "mrr_filtered": float(after[rel == r].mean())}
        for r in np.unique(rel[removed.any(axis=1)])
    ]
    return {
        "mrr": float(before.mean()), "mrr_filtered_everywhere": float(after.mean()), "mrr_corrected": float(np.where(acts, after, before).mean()),
        "queries_affected": float((removed[acts] > 0).sum() / removed.size), "relations": sorted(per_relation, key=lambda row: -row["edges"] * row["removed_per_query"]),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MRR with true edges stored the other way removed from the wrong answers of undirected relations")
    parser.add_argument("--graph", required=True)
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--ranks", nargs="+", required=True, metavar="NAME=USUAL,FILTERED", help="two rank files per predictor; similarity=... is read as cleangat.similarity writes it")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    names = load_relation_names(args.inputs_dir)
    splits = load_triples(args.inputs_dir)
    edges = Triples(*(np.concatenate([getattr(part, end) for part in splits.values()]) for end in ("src", "rel", "dst")))
    num_nodes = int(max(edges.src.max(), edges.dst.max())) + 1
    undirected = undirected_relations(args.graph, edges, num_nodes, names)
    both_ways = listed_both_ways(edges, num_nodes, len(names))
    of_undirected = np.isin(edges.rel, undirected)
    out = {"graph": args.graph, "undirected": [{"name": names[r], "edges": int((edges.rel == r).sum()), "listed_both_ways": float(both_ways[r])} for r in undirected],
           "undirected_share_of_edges": float(of_undirected.mean()), "scores": {}}
    for item in args.ranks:
        name, _, paths = item.partition("=")
        usual, _, filtered = paths.partition(",")
        if not (name and usual and filtered):
            raise ValueError(f"--ranks takes NAME=USUAL,FILTERED, got {item!r}")
        read = similarity_ranks if name == "similarity" else load_ranks
        out["scores"][name] = compare(read(Path(usual)), read(Path(filtered)), undirected, names)
    args.output.write_text(json.dumps(out) + "\n")
    for name, row in out["scores"].items():
        print(f"{args.graph} {name}: {row['mrr']:.4f} usual, {row['mrr_corrected']:.4f} corrected, {row['mrr_filtered_everywhere']:.4f} filtered in every relation", flush=True)


if __name__ == "__main__":
    main()
