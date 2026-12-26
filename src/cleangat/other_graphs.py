"""Is it a ROBOKOP problem? The look-alike analysis on graphs built by other people, side by side.

Reads what ``graph_lookalikes``, ``train``, ``full_ranking`` and
``similarity`` wrote for each graph and writes ``docs/pilot/other-graphs.md``
with its figures. One directory per graph under ``--results-dir``:

  - ``lookalikes.json``: structure and scores (``graph_lookalikes``); required.
  - ``provenance.json``: from ``external_graphs`` (ROBOKOP's own for ROBOKOP).
  - ``metrics_<run>.jsonl``: training logs of the GAT runs.
  - ``similarity_summary.json``: the similarity baseline's sweep.
  - ``full_ranking_test_<run>_<all|relation>.json``: test triples ranked against every entity, and against the
    relation's own nodes only (FB15k-237 only).

A graph with no ``lookalikes.json`` is reported as not finished, with the
reason given in ``NOT_FINISHED``. The findings in prose are in ``FINDINGS``,
written by hand from the tables this module prints; the numbers quoted there
are checked against the results when the page is built.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.external_graphs import SOURCES

GRAPHS = {"robokop": "ROBOKOP", "hetionet": "Hetionet", "primekg": "PrimeKG", "fb15k237": "FB15k-237"}
COLOURS = {"robokop": "#191919", "hetionet": "#257de0", "primekg": "#00b894", "fb15k237": "#f47230"}
MODELS = {"gat_residual": "GAT, residual + LayerNorm", "gat_plain": "GAT, plain", "similarity": "Similarity baseline"}
RUNS = {
    "residual_layernorm": "GAT, residual + LayerNorm",
    "plain": "GAT, plain",
    "residual_layernorm_uniform050": "GAT, residual + LayerNorm, half the negatives uniform",
    "residual_layernorm_uniform100": "GAT, residual + LayerNorm, all negatives uniform",
}
MAIN_MODEL = "gat_residual"
CHANCE = 0.0075  # mean reciprocal rank of a random order among 1,000
NOT_FINISHED: dict[str, str] = {}
# Published filtered test results on FB15k-237 for encoders of this kind, for the check in the page.
PUBLISHED_FB15K237 = [
    ("R-GCN (Schlichtkrull et al. 2018)", 0.248, 0.417),
    ("DistMult, as re-tuned by Ruffinelli et al. 2020", 0.343, 0.531),
    ("CompGCN (Vashishth et al. 2020)", 0.355, 0.535),
]


def load(results_dir: Path) -> dict[str, dict]:
    """Everything on disk for each graph that has results."""
    out = {}
    for graph in GRAPHS:
        directory = results_dir / graph
        if not (directory / "lookalikes.json").exists():
            continue
        entry = {"lookalikes": json.loads((directory / "lookalikes.json").read_text()), "logs": {}, "full_ranking": {}}
        for name in ("provenance", "similarity_summary"):
            if (directory / f"{name}.json").exists():
                entry[name] = json.loads((directory / f"{name}.json").read_text())
        for path in sorted(directory.glob("metrics_*.jsonl")):
            entry["logs"][path.stem.removeprefix("metrics_")] = [json.loads(line) for line in path.read_text().splitlines()]
        for path in sorted(directory.glob("full_ranking_test_*.json")):
            run, _, candidates = path.stem.removeprefix("full_ranking_test_").rpartition("_")
            entry["full_ranking"].setdefault(run, {})[candidates] = json.loads(path.read_text())
        out[graph] = entry
    return out


def headline_row(graph: str, entry: dict) -> dict:
    """The comparable measures for one graph; a score that was not run is None."""
    look = entry["lookalikes"]
    nodes, held = look["node_structure"], look["held_out"]
    main = look["scores"].get(MAIN_MODEL)
    row = {
        "graph": graph,
        "nodes": look["nodes"],
        "train_edges": look["edges"]["train"],
        "relations": look["relations"],
        "relations_reported": len(look["relations_reported"]),
        "nodes_with_twin": nodes["with_twin"],
        "p99_twins": nodes["twin_counts"]["p99"],
        "max_twins": nodes["twin_counts"]["max"],
        "edges_with_twin": held["with_twin"],
        "median_overlap": held["median_overlap"],
    }
    keys = ("mrr", "mrr_with_twin", "mrr_without_twin", "correlation_with_twin_share", "correlation_with_train_edges", "correlation_per_edge", "relation_mean_mrr")
    row |= {key: (main[key] if main else None) for key in keys}
    row["left_without_twin"] = main["mrr_without_twin"] / main["mrr"] if main and main["mrr_without_twin"] is not None else None
    for model in MODELS:
        row[f"mrr_{model}"] = look["scores"][model]["mrr"] if model in look["scores"] else None
    return row


def best_epoch(log: list[dict]) -> dict | None:
    """The logged epoch with the highest validation MRR."""
    scored = [row for row in log if "valid" in row]
    return max(scored, key=lambda row: row["valid"]["mrr"]) if scored else None


def number(value, form: str = ".3f") -> str:
    return "not run" if value is None else format(value, form)


# --------------------------------------------------------------------------- figures


def figure_overlap(data: dict[str, dict], out: Path, model: str = MAIN_MODEL) -> None:
    """MRR by overlap of the closest look-alike, one line per graph, and where each graph's held-out edges sit."""
    import matplotlib.pyplot as plt

    from cleangat.pilot_report import INK, MUTED, _style

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1.4]})
    shown = [g for g in data if model in data[g]["lookalikes"]["scores"]]
    for graph in shown:
        bins = [b for b in data[graph]["lookalikes"]["scores"][model]["by_overlap"] if b["mrr"] is not None and b["edges"] >= 20]
        middle = [(b["low"] + b["high"]) / 2 for b in bins]
        top.plot(middle, [b["mrr"] for b in bins], "o-", color=COLOURS[graph], linewidth=2, label=GRAPHS[graph])
    for graph in data:
        bins = data[graph]["lookalikes"]["held_out"]["by_overlap"]
        total = sum(b["edges"] for b in bins)
        bottom.plot([(b["low"] + b["high"]) / 2 for b in bins], [b["edges"] / total for b in bins], "o-", color=COLOURS[graph], linewidth=1.5, markersize=4)
    top.axhline(CHANCE, color=MUTED, linewidth=0.8, linestyle=":")
    top.set_ylim(0, 1)
    top.set_ylabel("MRR of the edges in the bin", fontsize=9, color=MUTED)
    top.legend(frameon=False, fontsize=9, loc="upper left")
    top.set_title(f"How well a held-out edge is predicted, by how close its best look-alike in training is ({MODELS[model]})", fontsize=10.5, color=INK, loc="left")
    bottom.set_ylabel("share of held-out edges", fontsize=9, color=MUTED)
    bottom.set_xlabel("overlap of the edge's closest look-alike (bins of 0.1; bins with under 20 edges not drawn above)", fontsize=9, color=MUTED)
    bottom.set_xticks(np.linspace(0, 1, 11))
    for ax in (top, bottom):
        _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def figure_relations(data: dict[str, dict], out: Path, model: str = MAIN_MODEL) -> None:
    """Per-relation MRR against the relation's look-alike share and against its size, one colour per graph."""
    import matplotlib.pyplot as plt

    from cleangat.pilot_report import INK, MUTED, _style

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for graph, entry in data.items():
        look = entry["lookalikes"]
        if model not in look["scores"]:
            continue
        mrr = [look["scores"][model]["per_relation_mrr"][str(r["id"])] for r in look["relations_reported"]]
        axes[0].scatter([r["train_edges"] for r in look["relations_reported"]], mrr, s=22, color=COLOURS[graph], alpha=0.75, label=GRAPHS[graph])
        axes[1].scatter([r["twin_share"] for r in look["relations_reported"]], mrr, s=22, color=COLOURS[graph], alpha=0.75)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("training edges in the relation (log scale)", fontsize=9, color=MUTED)
    axes[1].set_xlabel("share of the relation's held-out edges with a look-alike in training", fontsize=9, color=MUTED)
    axes[0].set_ylabel("validation MRR of the relation", fontsize=9, color=MUTED)
    axes[0].set_title("Relation size", fontsize=10, color=INK, loc="left")
    axes[1].set_title("Look-alike share", fontsize=10, color=INK, loc="left")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    for ax in axes:
        _style(ax, "both")
    fig.suptitle(f"One point per relation with at least 50 validation edges. {MODELS[model]}.", fontsize=11, color=MUTED, x=0.03, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- page


def source_table(data: dict[str, dict]) -> list[str]:
    lines = ["| Graph | Source and version | Licence | Nodes | Edges | Relations | Node types | Split | Node features |", "|---|---|---|---|---|---|---|---|---|"]
    for graph, title in GRAPHS.items():
        if graph == "robokop":
            if graph in data:
                look = data[graph]["lookalikes"]
                lines.append(f"| {title} | ROBOKOP baseline 1.0.5, filtered as in [results.md](../results.md) | see ROBOKOP | {look['nodes']:,} | {sum(look['edges'].values()):,} | "
                             f"{look['relations']} | biolink categories | by node pair, 5% / 5% | SapBERT text embeddings and category flags |")
            continue
        source = SOURCES[graph]
        if graph not in data:
            lines.append(f"| {title} | {source['version']} | {source['licence']} | | | | | | not finished: {NOT_FINISHED.get(graph, 'no results')} |")
            continue
        look, provenance = data[graph]["lookalikes"], data[graph].get("provenance", {})
        split = "as published" if provenance.get("split", {}).get("unit") == "as published" else "by node pair, 5% / 5%"
        types = len(provenance.get("node_types", {}))
        lines.append(f"| {title} | {source['version']}; {source['citation']} | {source['licence']} | {look['nodes']:,} | {sum(look['edges'].values()):,} | {look['relations']} | "
                     f"{types if types > 1 else 'none'} | {split} | fixed random vectors{' and type flags' if types > 1 else ''} |")
    return lines


def headline_table(rows: list[dict]) -> list[str]:
    lines = [
        "| Graph | Nodes with a look-alike | Held-out edges with a look-alike | MRR, all edges | MRR, edges with a look-alike | MRR, edges without | "
        "Share of the score left without | Per relation: MRR against look-alike share | Per relation: MRR against size | Per edge: reciprocal rank against overlap |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {GRAPHS[row['graph']]} | {row['nodes_with_twin']:.0%} | {row['edges_with_twin']:.0%} | {number(row['mrr'])} | {number(row['mrr_with_twin'])} | "
            f"{number(row['mrr_without_twin'])} | {number(row['left_without_twin'], '.0%')} | {number(row['correlation_with_twin_share'], '.2f')} | "
            f"{number(row['correlation_with_train_edges'], '.2f')} | {number(row['correlation_per_edge'], '.2f')} |"
        )
    return lines


def structure_tables(data: dict[str, dict]) -> list[str]:
    bands = [band["label"] for band in next(iter(data.values()))["lookalikes"]["node_structure"]["twin_counts"]["bands"]]
    lines = ["| Graph | Nodes | Exact duplicate of another node | " + " | ".join(label.capitalize() for label in bands) + " | 99th percentile | Most look-alikes of any node |",
             "|---|---|---|" + "---|" * (len(bands) + 2)]
    for graph, entry in data.items():
        nodes = entry["lookalikes"]["node_structure"]
        counts = nodes["twin_counts"]
        lines.append(f"| {GRAPHS[graph]} | {nodes['nodes']:,} | {nodes['with_exact_duplicate']:.0%} | " + " | ".join(f"{band['share']:.1%}" for band in counts["bands"])
                     + f" | {counts['p99']:,.0f} | {counts['max']:,} |")
    lines += ["", "The largest families in each graph: connected groups of nodes that overlap by at least 50%, each with at least 5 neighbours.", "",
              "| Graph | Family size | Mostly | Examples | Edges most members share |", "|---|---|---|---|---|"]
    for graph, entry in data.items():
        for family in entry["lookalikes"]["node_structure"]["families"]["largest"][:3]:
            shared = "; ".join(f"{edge['edge']} ({edge['share']:.0%})" for edge in family["shared"][:2])
            lines.append(f"| {GRAPHS[graph]} | {family['size']:,} | {family['type']} {family['type_share']:.0%} | {'; '.join(family['examples'])} | {shared} |")
    lines += ["", "Look-alikes by node type, the five largest types of each graph.", "", "| Graph | Node type | Nodes | With a look-alike | Median look-alikes | Most |", "|---|---|---|---|---|---|"]
    for graph, entry in data.items():
        for row in entry["lookalikes"]["node_structure"]["by_type"][:5]:
            lines.append(f"| {GRAPHS[graph]} | {row['type']} | {row['nodes']:,} | {row['with_twin']:.0%} | {row['median_twins']:.0f} | {row['max_twins']:,} |")
    return lines


def relation_table(look: dict, listed: int = 25) -> list[str]:
    models = [m for m in MODELS if m in look["scores"]]
    lines = ["| Relation | Training edges | Validation edges | Look-alike share | Rivals left | " + " | ".join(f"MRR, {MODELS[m]}" for m in models) + " |", "|---|---|---|---|---|" + "---|" * len(models)]
    relations = sorted(look["relations_reported"], key=lambda r: -r["valid_edges"])[:listed]
    order = sorted(relations, key=lambda r: -(look["scores"][models[0]]["per_relation_mrr"][str(r["id"])] if models else r["twin_share"]))
    for r in order:
        rivals = f"{look['scores'][models[0]]['per_relation_rivals'][str(r['id'])]:.0f}" if models else ""
        lines.append(f"| {r['name'][:70]} | {r['train_edges']:,} | {r['valid_edges']:,} | {r['twin_share']:.0%} | {rivals} | "
                     + " | ".join(f"{look['scores'][m]['per_relation_mrr'][str(r['id'])]:.2f}" for m in models) + " |")
    return lines


def model_table(data: dict[str, dict], rows: list[dict]) -> list[str]:
    lines = ["| Graph | " + " | ".join(f"MRR, {title}" for title in MODELS.values()) + " | Similarity baseline at its best threshold | Per relation: baseline MRR against look-alike share |", "|---|---|---|---|---|---|"]
    for row in rows:
        entry = data[row["graph"]]
        sweep = entry.get("similarity_summary")
        best = max((t[variant]["mrr"]["edge"], t["threshold"], variant) for t in sweep["thresholds"] for variant in sweep["variants"]) if sweep else None
        baseline = entry["lookalikes"]["scores"].get("similarity")
        lines.append(f"| {GRAPHS[row['graph']]} | " + " | ".join(number(row[f"mrr_{m}"]) for m in MODELS) + " | "
                     + (f"{best[0]:.3f} ({best[2].replace('_', ' ')}, overlap at least {best[1]:g})" if best else "not run") + " | "
                     + (number(baseline["correlation_with_twin_share"], ".2f") if baseline else "not run") + " |")
    return lines


def training_table(data: dict[str, dict]) -> list[str]:
    lines = ["| Graph | Model | Epochs run | Batches per epoch | Best epoch | Validation MRR at the best epoch | At the last epoch | Seconds per epoch |", "|---|---|---|---|---|---|---|---|"]
    for graph, entry in data.items():
        for run in [r for r in RUNS if r in entry["logs"]]:
            log = entry["logs"][run]
            top = best_epoch(log)
            if top is None:
                continue
            last = [row for row in log if "valid" in row][-1]
            batches = int(np.ceil(entry["lookalikes"]["edges"]["train"] / 4096))
            lines.append(f"| {GRAPHS[graph]} | {RUNS[run]} | {log[-1]['epoch']} | {batches:,} | {top['epoch']} | {top['valid']['mrr']:.3f} | "
                         f"{last['valid']['mrr']:.3f} | {np.median([row['seconds'] for row in log]):,.0f} |")
    return lines


def published_table(entry: dict) -> list[str]:
    """This project's FB15k-237 runs under three ways of choosing candidates, with published all-entity results below."""
    lines = ["| Model | Epoch | Test MRR, every entity | Test Hits@10, every entity | Test MRR, the relation's own nodes | Validation MRR, 999 sampled candidates |", "|---|---|---|---|---|---|"]
    for run in [r for r in RUNS if r in entry["full_ranking"]]:
        result = entry["full_ranking"][run]
        everyone, own = result.get("all"), result.get("relation")
        epoch = (everyone or own)["epoch"]
        sampled = next((row["valid"]["mrr"] for row in entry["logs"].get(run, []) if row["epoch"] == epoch and "valid" in row), None)
        lines.append(f"| {RUNS[run]} | {epoch} | {number(everyone and everyone['mrr'])} | {number(everyone and everyone['hits_at_10'])} | {number(own and own['mrr'])} | {number(sampled)} |")
    for name, mrr, hits in PUBLISHED_FB15K237:
        lines.append(f"| {name}, as published | | {mrr:.3f} | {hits:.3f} | | |")
    return lines


FINDINGS: list[str] = []
HOW_IT_WAS_RUN: list[str] = []


def page(data: dict[str, dict]) -> str:
    rows = [headline_row(graph, entry) for graph, entry in data.items()]
    lines = [
        "# Is it a ROBOKOP problem? The same analysis on three other graphs",
        "",
        "*Generated by `python -m cleangat.other_graphs`. Follows [what the validation MRR averages over](relation-scores.md) and "
        "[training without the near-identical families](no-twins.md).*",
        "",
        *FINDINGS,
        "## 1. The four graphs side by side",
        "",
        "One row per graph. Every MRR is this project's residual + LayerNorm GAT on the graph's validation edges, each true node ranked among "
        "999 candidates drawn from the relation's own training nodes with true edges removed, as for ROBOKOP.",
        "",
        "- **Look-alike**: two nodes whose training neighbourhoods, as sets of (relation, direction, neighbour), overlap by at least 50%.",
        "- **A held-out edge has a look-alike** when another node has the same edge in training and is a look-alike of the node it stands in for.",
        "- **Share of the score left without**: MRR on edges without a look-alike, divided by MRR on all edges.",
        "- The last three columns are rank correlations. The first two are across relations with at least 50 validation edges; the third is across",
        "  sampled edges, between the overlap of an edge's closest look-alike and its reciprocal rank.",
        "",
        *headline_table(rows),
        "",
        "![MRR by overlap of the closest look-alike, every graph](figures/other-graphs-overlap.png)",
        "",
        "![Per-relation MRR against size and against look-alike share, every graph](figures/other-graphs-relations.png)",
        "",
        "## 2. The graphs and what was chosen",
        "",
        *source_table(data),
        "",
        "## 3. Look-alike structure",
        "",
        "How many look-alikes a node has. Every node is compared with every other; a node with no training edge has none.",
        "",
        *structure_tables(data),
        "",
        "## 4. The models",
        "",
        *training_table(data),
        "",
        "The GAT against the similarity baseline, which ranks a candidate by the summed squared overlap of every look-alike that already has the edge "
        "(`cleangat.similarity`, from the similarity-baseline session). Same validation edges and candidates as the GAT.",
        "",
        *model_table(data, rows),
        "",
    ]
    if "fb15k237" in data and data["fb15k237"]["full_ranking"]:
        lines += [
            "## 5. FB15k-237 against published numbers",
            "",
            "Test triples ranked against all 14,541 entities with every other known true triple removed (`cleangat.full_ranking`), ties broken at random;",
            "then against only the nodes seen in the same role of the relation in training; then the validation number this project logs.",
            "",
            *published_table(data["fb15k237"]),
            "",
        ]
    lines += ["## 6. By relation", ""]
    for graph, entry in data.items():
        look = entry["lookalikes"]
        lines += [f"**{GRAPHS[graph]}**: the {min(25, len(look['relations_reported']))} relations with the most validation edges, of {len(look['relations_reported'])} with at least 50, "
                  f"which hold {look['reported_share_of_valid']:.0%} of validation edges.", "", *relation_table(look), ""]
    lines += HOW_IT_WAS_RUN
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare the look-alike analysis across ROBOKOP, Hetionet, PrimeKG and FB15k-237")
    parser.add_argument("--results-dir", type=Path, default=Path("data/other_graphs"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs/pilot"))
    args = parser.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    data = load(args.results_dir)
    if not data:
        raise FileNotFoundError(f"No lookalikes.json under {args.results_dir}")
    figure_overlap(data, args.docs_dir / "figures" / "other-graphs-overlap.png")
    figure_relations(data, args.docs_dir / "figures" / "other-graphs-relations.png")
    (args.docs_dir / "other-graphs.md").write_text(page(data))
    print(f"wrote {args.docs_dir / 'other-graphs.md'}", flush=True)


if __name__ == "__main__":
    main()
