"""Does a model do better on edges without twins once it is trained without twins?

Reads the per-edge ranks that ``cleangat.evaluate --ranks-output`` saves and
splits them by whether the edge has a twin in the full training graph
(``relation_scores.twin_overlaps``): another node that has the same edge in
training and at least half the same training neighbourhood.

Three rank files:
  - ``baseline``: the first run on every validation edge, with candidates from
    all of training. This is the per-edge version of what
    ``relation_scores`` could only show per relation.
  - ``first`` and ``no_twins``: the first run and the run trained with one
    node per twin family, on the same edges (those touching no left-out
    node) against the same candidates (drawn from the training edges that
    touch none). Only these two are comparable with each other.

An edge between kept nodes can still have had a twin: the kept member of a
family is ranked here, and what it lost is its look-alikes.

It also turns the layer readout the cluster wrote (``cleangat.readout``) into
a table: effective directions, and what sits at the ends of each layer's
largest directions, including how many of those nodes are the kept member of
a twin family.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.evaluate import MIN_RELATION_TRIPLES
from cleangat.graph_data import Triples, load_inputs
from cleangat.relation_scores import LIPID_RELATIONS, TWIN_OVERLAP, twin_overlaps
from cleangat.twins import twin_families

GROUPS = {"all": "All edges", "twin": "Edges with a twin", "no_twin": "Edges without a twin"}


def load_ranks(path: Path) -> dict:
    with np.load(path) as saved:
        return {key: saved[key] for key in ("src", "rel", "dst", "ranks", "rivals")}


def averages(reciprocal: np.ndarray, rel: np.ndarray, min_triples: int = MIN_RELATION_TRIPLES) -> dict:
    """Edge-averaged and relation-averaged MRR of a set of edges; ``reciprocal`` is (T, 2)."""
    if not len(rel):
        return {"edges": 0, "edge": None, "relation": None, "relations": 0, "per_relation": {}}
    relations, counts = np.unique(rel, return_counts=True)
    per_relation = {str(r): float(reciprocal[rel == r].mean()) for r, n in zip(relations, counts) if n >= min_triples}
    return {
        "edges": int(len(rel)),
        "edge": float(reciprocal.mean()),
        "relation": float(np.mean(list(per_relation.values()))) if per_relation else None,
        "relations": len(per_relation),
        "per_relation": per_relation,
    }


def by_group(ranks: dict, has_twin: np.ndarray, sampled: np.ndarray) -> dict:
    """The averages over all edges, and over the sampled edges with and without a twin."""
    reciprocal = 1.0 / ranks["ranks"]
    twin, no_twin = sampled[has_twin], sampled[~has_twin]
    return {
        "all": averages(reciprocal, ranks["rel"]),
        "twin": averages(reciprocal[twin], ranks["rel"][twin]),
        "no_twin": averages(reciprocal[no_twin], ranks["rel"][no_twin]),
    }


def twin_flags(train: Triples, ranks: dict, num_nodes: int, rng: np.random.Generator, sample: int) -> tuple[np.ndarray, np.ndarray]:
    """A random ``sample`` of the ranked edges, and whether each has a twin in ``train``."""
    sampled = np.sort(rng.choice(len(ranks["rel"]), size=min(sample, len(ranks["rel"])), replace=False))
    edges = Triples(ranks["src"][sampled], ranks["rel"][sampled], ranks["dst"][sampled])
    return sampled, twin_overlaps(train, edges, num_nodes, rng) >= TWIN_OVERLAP


def describe_layers(readout: dict, inputs_dir: Path, in_family: np.ndarray) -> dict:
    """Each run's layers from the cluster's readout, with the end nodes of each direction summarised."""
    from cleangat.directions import end_summary
    from cleangat.features import build_graph_facts

    facts = build_graph_facts(inputs_dir)
    out = {}
    for directory, layers in readout.items():
        run = Path(directory).parent.name
        out[run] = {}
        for layer, d in layers.items():
            leading = []
            for direction in d["leading"]:
                ends = {}
                for end in ("high", "low"):
                    nodes = np.array(direction[end])
                    ends[end] = end_summary(nodes, facts) | {"family_share": float(in_family[nodes].mean())}
                leading.append({"share": direction["share"], **ends})
            out[run][layer] = {"effective_directions": d["effective_directions"], "top_share": d["top_share"], "leading": leading}
    return out


def compute(inputs_dir: Path, baseline: Path, first: Path, no_twins: Path, readout: Path, log: Path, seed: int = 0, sample: int = 60_000) -> dict:
    inputs = load_inputs(inputs_dir)
    names = [entry["name"] for entry in json.loads((inputs_dir / "edge_types.json").read_text())]
    train = inputs.triples["train"]
    rng = np.random.default_rng(seed)
    files = {"baseline": load_ranks(baseline), "first": load_ranks(first), "no_twins": load_ranks(no_twins)}
    for key in ("src", "rel", "dst", "rivals"):
        if not np.array_equal(files["first"][key], files["no_twins"][key]):
            raise ValueError(f"The two runs were not ranked on the same edges against the same candidates: {key} differs")
    out = {"names": names, "lipid": [names.index(n) for n in LIPID_RELATIONS], "valid_edges": len(inputs.triples["valid"])}
    sampled, has_twin = twin_flags(train, files["baseline"], inputs.num_nodes, rng, sample)
    out["baseline"] = by_group(files["baseline"], has_twin, sampled) | {"twin_share": float(has_twin.mean())}
    sampled, has_twin = twin_flags(train, files["first"], inputs.num_nodes, rng, sample)
    out["shared_twin_share"] = float(has_twin.mean())
    for run in ("first", "no_twins"):
        out[run] = by_group(files[run], has_twin, sampled)
    families = twin_families(train, inputs.num_nodes)
    in_family = np.bincount(families)[families] > 1
    out["kept_nodes_in_a_family"] = int(len(np.unique(families[in_family])))
    out["layers"] = describe_layers(json.loads(readout.read_text()), inputs_dir, in_family)
    out["log"] = [{"epoch": row["epoch"], "loss": row["loss"], "edge": row["valid"]["mrr"], "relation": row["valid"]["relation_mean_mrr"],
                   "relations": row["valid"]["relations_averaged"], "edges": row["valid"]["num_triples"]}
                  for row in map(json.loads, log.read_text().splitlines())]
    return out


def page(result: dict) -> str:
    names = result["names"]

    def number(value) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    base, first, thinned = result["baseline"], result["first"], result["no_twins"]
    lines = [
        "# Training without twins",
        "",
        "*Generated by `python -m cleangat.no_twins`. Follows [what the validation MRR averages over](relation-scores.md).*",
        "",
        "## What was changed",
        "",
        "- One training run of the residual + LayerNorm model, identical to the first run (same seed and settings) except that 63,308 nodes",
        "  were left out: every member but the best-connected one of each twin family. A family is a connected group of nodes whose",
        "  training neighbourhoods overlap by at least 80%, each with at least 5 neighbours (`python -m cleangat.twins`).",
        "- That is 20% of nodes and 21% of training edges, including 84 to 97% of the three lipid relations. The two large lipid pathway",
        "  series go from 28,500 nodes to 5,300; they are thinned, not reduced to one each, because many differ by more than 20%.",
        "- Both runs are compared at epoch 12, on the same validation edges against the same candidates.",
        "",
        "## What changed and what did not",
        "",
        f"- **Twins are where the score is, edge by edge.** In the first run, edges with a twin score {number(base['twin']['edge'])} and edges without",
        f"  score {number(base['no_twin']['edge'])}. This is the per-edge version of the per-relation result.",
        f"- **Removing twins did not help the other edges.** On edges without a twin: {number(first['no_twin']['edge'])} before, {number(thinned['no_twin']['edge'])} after",
        f"  (relation-averaged {number(first['no_twin']['relation'])} and {number(thinned['no_twin']['relation'])}). Over all shared edges: {number(first['all']['edge'])} and {number(thinned['all']['edge'])}.",
        "  The twins were not holding the rest back.",
        "- **Relations near chance stay near chance.** `regulates`, `correlated_with`, `has_phenotype` and",
        "  `directly_physically_interacts_with` move by 0.005 or less. Per-relation changes of a few hundredths in either direction are",
        "  mostly small relations and are not a pattern.",
        "- **The layers are no longer led by the lipid series.** In the first run a lipid pathway end appears among the three largest",
        "  directions of every layer, even read over the kept nodes only. In the no-twins run it appears once, in third place in layer 2.",
        "  The largest directions are now anatomy, genes and broad classes of small molecule.",
        "- **The number of effective directions did not change** (33 to 37, against 36 to 43 for the first run over the same nodes).",
        "  The lipid families were occupying the largest directions, not using up the layer.",
        "",
        "So thinning the data fixes the two things it is aimed at, what the layers are led by and what the headline number measures,",
        "and it does not make the model better at anything else. The weak relations are weak for another reason. The likeliest is the",
        "scorer: it sees two node embeddings computed separately and nothing about the pair, so it can match a node to nodes like the",
        "ones the other end is already linked to, and cannot do more. Not tested here.",
        "",
        "Limits: one run, one seed, one epoch per run, one definition of a twin. The second-seed runs differ from the first by about",
        "0.01 in MRR, which is more than the differences in section 2.",
        "",
        "## 1. The first run, edge by edge",
        "",
        f"Every validation edge ({result['baseline']['all']['edges']:,}), candidates drawn from all of training. A sample of the edges is split by whether",
        f"the edge has a twin in training; {result['baseline']['twin_share']:.0%} do. The numbers of edges with and without a twin are those in the sample.",
        "",
        "| Edges | Number | Edge-averaged MRR | Relation-averaged MRR | Relations averaged |",
        "|---|---|---|---|---|",
    ]
    for group, title in GROUPS.items():
        g = result["baseline"][group]
        lines.append(f"| {title} | {g['edges']:,} | {number(g['edge'])} | {number(g['relation'])} | {g['relations']} |")
    lines += [
        "",
        "## 2. The two runs on the same edges and candidates",
        "",
        f"Validation edges that touch no left-out node ({result['first']['all']['edges']:,} of {result['valid_edges']:,}), candidates drawn from the training edges",
        f"that touch none. Of these edges, {result['shared_twin_share']:.0%} still have a twin in the full training graph.",
        "",
        "| Edges | Number | Run | Edge-averaged MRR | Relation-averaged MRR | Relations averaged |",
        "|---|---|---|---|---|---|",
    ]
    for group, title in GROUPS.items():
        for run, run_title in (("first", "First run"), ("no_twins", "Trained without twins")):
            g = result[run][group]
            lines.append(f"| {title} | {g['edges']:,} | {run_title} | {number(g['edge'])} | {number(g['relation'])} | {g['relations']} |")
    lines += [
        "",
        "## 3. By relation, edges without a twin",
        "",
        "Relations with at least 20 such edges in the sample, largest change first.",
        "",
        "| Relation | First run | Trained without twins | Change |",
        "|---|---|---|---|",
    ]
    a, b = result["first"]["no_twin"]["per_relation"], result["no_twins"]["no_twin"]["per_relation"]
    for r in sorted(a, key=lambda r: a[r] - b[r]):
        lipid = " (lipid)" if int(r) in result["lipid"] else ""
        lines.append(f"| {names[int(r)]}{lipid} | {a[r]:.3f} | {b[r]:.3f} | {b[r] - a[r]:+.3f} |")
    titles = {"residual_layernorm": "First run", "residual_layernorm_no_twins": "Trained without twins"}
    lines += [
        "",
        "## 4. The layers, without labels",
        "",
        "Both runs read over the nodes the no-twins run kept, so the two are comparable and the left-out nodes do not enter.",
        "",
        "| Run | Layer | Effective directions | In the 16 largest |",
        "|---|---|---|---|",
    ]
    for run, layers in result["layers"].items():
        for layer, d in layers.items():
            lines.append(f"| {titles[run]} | {layer} | {d['effective_directions']:.0f} | {d['top_share']:.0%} |")
    lines += [
        "",
        "The ends of each layer's three largest directions: the 2,000 nodes furthest out. **Family members** is the share of them that",
        "are the kept member of a twin family, that is, nodes that had look-alikes in the full graph.",
        "",
        "| Run | Layer | Direction | Share of variation | End | Mostly | Family members | Examples |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for run, layers in result["layers"].items():
        for layer, d in layers.items():
            for k, direction in enumerate(d["leading"], 1):
                for end in ("high", "low"):
                    e = direction[end]
                    lines.append(f"| {titles[run]} | {layer} | {k} | {direction['share']:.0%} | {end} | {e['type']} {e['type_share']:.0%}; {e['source']} {e['source_share']:.0%} | "
                                 f"{e['family_share']:.0%} | " + "; ".join(x.replace("|", "/") for x in e["examples"]) + " |")
    lines += [
        "",
        "## 5. The no-twins run's own validation log",
        "",
        f"On {result['log'][0]['edges']:,} sampled validation edges that touch no left-out node, candidates from its own training edges. Not comparable",
        "with the first run's log, which is on other edges and candidates; sections 2 and 3 are the comparison.",
        "",
        "| Epoch | Training loss | Edge-averaged MRR | Relation-averaged MRR |",
        "|---|---|---|---|",
    ]
    for row in result["log"]:
        lines.append(f"| {row['epoch']} | {row['loss']:.3f} | {row['edge']:.3f} | {row['relation']:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare the first run with the run trained without twins, edge by edge")
    parser.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--no-twins", type=Path, required=True)
    parser.add_argument("--readout", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/no_twins.json"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs/pilot"))
    args = parser.parse_args(argv)
    if args.output.exists():
        result = json.loads(args.output.read_text())
    else:
        result = compute(args.inputs_dir, args.baseline, args.first, args.no_twins, args.readout, args.log)
        args.output.write_text(json.dumps(result) + "\n")
    (args.docs_dir / "no-twins.md").write_text(page(result))
    print(f"wrote {args.docs_dir / 'no-twins.md'}", flush=True)


if __name__ == "__main__":
    main()
