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
from cleangat.graph_data import Triples, load_inputs, without_nodes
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


def twins_kept_and_lost(inputs, excluded: Path, first: dict, no_twins: dict, rng: np.random.Generator, sample: int) -> list[dict]:
    """Both runs on a sample of the shared edges, split by whether an edge's twin survives in the thinned training graph.

    Nodes are left out at a higher overlap than the one an edge's twin is
    judged at, so most edges that have a twin in the full graph still have
    one in the graph the no-twins run was trained on. Only the edges that
    lost theirs say what removing a twin does.
    """
    sampled = np.sort(rng.choice(len(first["rel"]), size=min(sample, len(first["rel"])), replace=False))
    edges = Triples(first["src"][sampled], first["rel"][sampled], first["dst"][sampled])
    thinned = without_nodes(inputs, excluded).triples["train"]
    full = twin_overlaps(inputs.triples["train"], edges, inputs.num_nodes, rng)
    left = twin_overlaps(thinned, edges, inputs.num_nodes, rng)
    before, after = full >= TWIN_OVERLAP, left >= TWIN_OVERLAP
    reciprocal = {"first": (1 / first["ranks"][sampled]).mean(axis=1), "no_twins": (1 / no_twins["ranks"][sampled]).mean(axis=1)}
    groups = {"Had a twin, and still has one in the thinned graph": before & after, "Had a twin, and lost it": before & ~after,
              "Never had a twin": ~before}
    table = [{"edges": title, "number": int(mask.sum()), "first": float(reciprocal["first"][mask].mean()),
              "no_twins": float(reciprocal["no_twins"][mask].mean())} for title, mask in groups.items()]
    # Each run against the overlap of the closest look-alike in the graph that run was trained on.
    curve = {run: by_overlap(overlap, reciprocal[run]) for run, overlap in (("first", full), ("no_twins", left))}
    return table, curve


OVERLAP_BINS = np.linspace(0, 1, 11)


def by_overlap(overlap: np.ndarray, reciprocal: np.ndarray) -> list[dict]:
    """Mean reciprocal rank of the edges in each tenth of overlap; an overlap of exactly 1 goes in the last."""
    which = np.minimum((overlap * 10).astype(int), 9)
    return [{"low": float(OVERLAP_BINS[b]), "high": float(OVERLAP_BINS[b + 1]), "edges": int((which == b).sum()),
             "mrr": float(reciprocal[which == b].mean()) if (which == b).any() else None} for b in range(10)]


RUN_TITLES = {"first": "Original model", "no_twins": "Thinned at 80% overlap", "no_twins_050": "Thinned at 50% overlap"}
RUN_COLOURS = {"first": "#257de0", "no_twins": "#f47230", "no_twins_050": "#00b894"}


def figure_overlap(curves: dict, out: Path) -> None:
    """``curves`` maps a run to its ``by_overlap`` bins."""
    import matplotlib.pyplot as plt

    from cleangat.pilot_report import INK, MUTED, _style

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    width = 0.07 / len(curves)
    for i, (run, bins) in enumerate(curves.items()):
        bins = [b for b in bins if b["mrr"] is not None]
        middle = np.array([(b["low"] + b["high"]) / 2 for b in bins])
        top.plot(middle, [b["mrr"] for b in bins], "o-", color=RUN_COLOURS[run], linewidth=2, label=RUN_TITLES[run])
        bottom.bar(middle + (i - (len(curves) - 1) / 2) * width, [b["edges"] for b in bins], width=width, color=RUN_COLOURS[run])
    top.set_ylabel("MRR of the edges in the bin", fontsize=9, color=MUTED)
    top.legend(frameon=False, fontsize=9, loc="upper left")
    top.set_title("How well an edge is predicted, by how close its best look-alike in training is", fontsize=11, color=INK, loc="left")
    bottom.set_yscale("log")
    bottom.set_ylabel("edges (log)", fontsize=9, color=MUTED)
    bottom.set_xlabel("overlap of the edge's closest look-alike, in the graph the model was trained on", fontsize=9, color=MUTED)
    bottom.set_xticks(OVERLAP_BINS)
    for ax in (top, bottom):
        _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def compare_thinnings(inputs_dir: Path, ranks: dict[str, Path], excluded: dict[str, Path | None], seed: int = 0, sample: int = 30_000) -> dict:
    """Several runs ranked on the same edges and candidates, each against look-alike overlap in its own training graph.

    ``ranks`` and ``excluded`` are keyed by run; ``excluded`` is the file of
    nodes that run was trained without, or None. Also gives every run's MRR
    on the same groups of edges, grouped by overlap in the full graph.
    """
    inputs = load_inputs(inputs_dir)
    files = {run: load_ranks(path) for run, path in ranks.items()}
    reference = next(iter(files.values()))
    for run, saved in files.items():
        for key in ("src", "rel", "dst", "rivals"):
            if not np.array_equal(saved[key], reference[key]):
                raise ValueError(f"{run} was not ranked on the same edges against the same candidates as the others: {key} differs")
    rng = np.random.default_rng(seed)
    sampled = np.sort(rng.choice(len(reference["rel"]), size=min(sample, len(reference["rel"])), replace=False))
    edges = Triples(reference["src"][sampled], reference["rel"][sampled], reference["dst"][sampled])
    full = twin_overlaps(inputs.triples["train"], edges, inputs.num_nodes, rng)
    out = {"edges": int(len(reference["rel"])), "sampled": int(len(sampled)), "all": {}, "curve": {}, "by_full_overlap": {}, "own_twin_share": {}}
    for run, saved in files.items():
        reciprocal = (1 / saved["ranks"]).mean(axis=1)
        own = full if excluded[run] is None else twin_overlaps(without_nodes(inputs, excluded[run]).triples["train"], edges, inputs.num_nodes, rng)
        out["all"][run] = float(reciprocal.mean())
        out["curve"][run] = by_overlap(own, reciprocal[sampled])
        out["by_full_overlap"][run] = by_overlap(full, reciprocal[sampled])
        out["own_twin_share"][run] = float((own >= TWIN_OVERLAP).mean())
    return out


def compute(inputs_dir: Path, baseline: Path, first: Path, no_twins: Path, readout: Path, log: Path, excluded: Path, seed: int = 0,
            sample: int = 60_000) -> dict:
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
    out["kept_and_lost"], out["overlap_curve"] = twins_kept_and_lost(inputs, excluded, files["first"], files["no_twins"], rng, sample // 2)
    families = twin_families(train, inputs.num_nodes)
    in_family = np.bincount(families)[families] > 1
    out["kept_nodes_in_a_family"] = int(len(np.unique(families[in_family])))
    out["layers"] = describe_layers(json.loads(readout.read_text()), inputs_dir, in_family)
    out["log"] = [{"epoch": row["epoch"], "loss": row["loss"], "edge": row["valid"]["mrr"], "relation": row["valid"]["relation_mean_mrr"],
                   "relations": row["valid"]["relations_averaged"], "edges": row["valid"]["num_triples"]}
                  for row in map(json.loads, log.read_text().splitlines())]
    return out


def page(result: dict, thinnings: dict | None = None) -> str:
    names = result["names"]

    def number(value) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    base, first, thinned = result["baseline"], result["first"], result["no_twins"]
    kept, lost, never = result["kept_and_lost"]
    lines = [
        "# Training without the near-identical families",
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
        f"- **Removing the near-identical families did not help the other edges.** On edges without a twin: {number(first['no_twin']['edge'])} before,",
        f"  {number(thinned['no_twin']['edge'])} after (relation-averaged {number(first['no_twin']['relation'])} and {number(thinned['no_twin']['relation'])}). Over all shared edges: {number(first['all']['edge'])} and {number(thinned['all']['edge'])}.",
        "  Those families were not holding the rest back.",
        f"- **This run did not take the twins away from the edges it is tested on.** Nodes were left out at 80% overlap; an edge's twin is judged at {TWIN_OVERLAP:.0%}.",
        f"  Of the sampled shared edges that have a twin in the full graph, {kept['number']:,} still have one in the thinned graph and {lost['number']:,} lost it.",
        f"  The ones that lost it go from {number(lost['first'])} to {number(lost['no_twins'])}; the ones that kept it, {number(kept['first'])} to {number(kept['no_twins'])}.",
        "  So this is a test of removing the extreme redundancy, not of a model with no look-alikes to copy from.",
        "- **Relations near chance stay near chance.** `regulates`, `correlated_with`, `has_phenotype` and",
        "  `directly_physically_interacts_with` move by 0.005 or less. Per-relation changes of a few hundredths in either direction are",
        "  mostly small relations and are not a pattern.",
        "- **The layers are no longer led by the lipid series.** In the first run a lipid pathway end appears among the three largest",
        "  directions of every layer, even read over the kept nodes only. In the run without the families it appears once, in third place in layer 2.",
        "  The largest directions are now anatomy, genes and broad classes of small molecule.",
        "- **The number of effective directions did not change** (33 to 37, against 36 to 43 for the first run over the same nodes).",
        "  The lipid families were occupying the largest directions, not using up the layer.",
        "",
        "So thinning the data fixes the two things it is aimed at, what the layers are led by and what the headline number measures,",
        "and it does not make the model better at anything else. The weak relations are not weak because of the lipid block. A likely reason is the",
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
        for run, run_title in (("first", "First run"), ("no_twins", "Trained without the families")):
            g = result[run][group]
            lines.append(f"| {title} | {g['edges']:,} | {run_title} | {number(g['edge'])} | {number(g['relation'])} | {g['relations']} |")
    lines += [
        "",
        "The same two runs on a smaller sample, with the edges that have a twin in the full graph split by whether the twin is still",
        "there in the thinned training graph. Edge-averaged MRR.",
        "",
        "| Edges | Number | First run | Trained without the families |",
        "|---|---|---|---|",
        *[f"| {g['edges']} | {g['number']:,} | {number(g['first'])} | {number(g['no_twins'])} |" for g in result["kept_and_lost"]],
        "",
        "The same sample by how close each edge's best look-alike is. For each model the overlap is measured in the graph that model",
        "was trained on, so an edge whose look-alikes were left out sits further left for the second model.",
        "",
        "![MRR by overlap of the closest look-alike](figures/no-twins-overlap.png)",
        "",
        "## 3. By relation, edges without a twin",
        "",
        "Relations with at least 20 such edges in the sample, largest change first.",
        "",
        "| Relation | First run | Trained without the families | Change |",
        "|---|---|---|---|",
    ]
    a, b = result["first"]["no_twin"]["per_relation"], result["no_twins"]["no_twin"]["per_relation"]
    for r in sorted(a, key=lambda r: a[r] - b[r]):
        lipid = " (lipid)" if int(r) in result["lipid"] else ""
        lines.append(f"| {names[int(r)]}{lipid} | {a[r]:.3f} | {b[r]:.3f} | {b[r] - a[r]:+.3f} |")
    titles = {"residual_layernorm": "First run", "residual_layernorm_no_twins": "Trained without the families"}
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
    if thinnings is not None:
        runs = list(thinnings["curve"])
        lines += [
            "",
            "## 6. Thinning at 50%",
            "",
            "The run above left look-alikes of 50 to 80% overlap in place. A third run forms families at 50%, the level an edge's twin is",
            f"judged at. All three runs are ranked here on the same {thinnings['edges']:,} validation edges, those touching no node left out at 50%,",
            "against the same candidates. The curves and the table are from a sample of " + f"{thinnings['sampled']:,}.",
            "",
            "![MRR by overlap of the closest look-alike, three runs](figures/no-twins-overlap-three.png)",
            "",
            "| Run | MRR, all shared edges | Sampled edges that still have a twin in the run's own training graph |",
            "|---|---|---|",
            *[f"| {RUN_TITLES[run]} | {thinnings['all'][run]:.3f} | {thinnings['own_twin_share'][run]:.0%} |" for run in runs],
            "",
            "The same edges in every row: grouped by the overlap of the closest look-alike in the full training graph. MRR of each run.",
            "",
            "| Overlap in the full graph | Edges | " + " | ".join(RUN_TITLES[run] for run in runs) + " |",
            "|---|---|" + "---|" * len(runs),
        ]
        for i, bin_ in enumerate(thinnings["by_full_overlap"][runs[0]]):
            if bin_["edges"]:
                lines.append(f"| {bin_['low']:.1f} to {bin_['high']:.1f} | {bin_['edges']:,} | "
                             + " | ".join(f"{thinnings['by_full_overlap'][run][i]['mrr']:.3f}" for run in runs) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare the first run with the run trained without twins, edge by edge")
    parser.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--no-twins", type=Path, required=True)
    parser.add_argument("--readout", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--excluded-nodes", type=Path, default=Path("data/twins/excluded_nodes.npy"))
    parser.add_argument("--thinnings", type=Path, nargs=3, default=None, metavar=("FIRST", "AT_80", "AT_50"),
                        help="rank files of the first run and the runs thinned at 80% and 50%, all on the 50% run's edges and candidates")
    parser.add_argument("--excluded-nodes-050", type=Path, default=Path("data/twins/excluded_nodes_050.npy"))
    parser.add_argument("--thinnings-output", type=Path, default=Path("data/no_twins_thinnings.json"))
    parser.add_argument("--output", type=Path, default=Path("data/no_twins.json"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs/pilot"))
    args = parser.parse_args(argv)
    if args.output.exists():
        result = json.loads(args.output.read_text())
    else:
        result = compute(args.inputs_dir, args.baseline, args.first, args.no_twins, args.readout, args.log, args.excluded_nodes)
        args.output.write_text(json.dumps(result) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    figure_overlap(result["overlap_curve"], args.docs_dir / "figures" / "no-twins-overlap.png")
    thinnings = None
    if args.thinnings is not None:
        if args.thinnings_output.exists():
            thinnings = json.loads(args.thinnings_output.read_text())
        else:
            runs = dict(zip(RUN_TITLES, args.thinnings))
            thinnings = compare_thinnings(args.inputs_dir, runs, dict(zip(RUN_TITLES, [None, args.excluded_nodes, args.excluded_nodes_050])))
            args.thinnings_output.write_text(json.dumps(thinnings) + "\n")
        figure_overlap(thinnings["curve"], args.docs_dir / "figures" / "no-twins-overlap-three.png")
    (args.docs_dir / "no-twins.md").write_text(page(result, thinnings))
    print(f"wrote {args.docs_dir / 'no-twins.md'}", flush=True)


if __name__ == "__main__":
    main()
