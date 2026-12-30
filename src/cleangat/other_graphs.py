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
reason given in ``NOT_FINISHED``. The findings in prose
are written in ``findings``, which takes its numbers from the results.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.external_graphs import SOURCES

GRAPHS = {"robokop": "ROBOKOP", "hetionet": "Hetionet", "ogbl_biokg": "ogbl-biokg", "optimuskg": "OptimusKG", "primekg": "PrimeKG", "fb15k237": "FB15k-237"}
COLOURS = {"robokop": "#191919", "hetionet": "#257de0", "ogbl_biokg": "#c0392b", "optimuskg": "#00b894", "primekg": "#9b59b6", "fb15k237": "#f47230"}
MODELS = {"gat_residual": "GAT, residual + LayerNorm", "gat_plain": "GAT, plain", "similarity": "Similarity baseline"}
RUNS = {
    "residual_layernorm": "GAT, residual + LayerNorm",
    "plain": "GAT, plain",
    "residual_layernorm_uniform050": "GAT, residual + LayerNorm, half the negatives uniform",
    "residual_layernorm_uniform100": "GAT, residual + LayerNorm, all negatives uniform",
}
MAIN_MODEL = "gat_residual"
CHANCE = 0.0075  # mean reciprocal rank of a random order among 1,000
NOT_FINISHED: dict[str, str] = {
    "optimuskg": "it could not be downloaded yet. OptimusKG is PrimeKG's successor; its client (`pip install optimuskg`) fetches from the same Harvard Dataverse "
                 "server that refused PrimeKG on 26 December 2026, and answered it with the same 403. Harvard expects Dataverse back by 4 January 2027. The loader and its tests are in place",
}
# Scores of the main model by the node features it was trained on. Only ROBOKOP has a run with text.
FEATURE_RUNS = {"gat_residual": None, "gat_residual_random": "random vectors"}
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
        for name in ("provenance", "similarity_summary", f"direction_{graph}", f"reversed_{graph}"):
            if (directory / f"{name}.json").exists():
                entry[name] = json.loads((directory / f"{name}.json").read_text())
        for path in sorted(directory.glob("metrics_*.jsonl")):
            entry["logs"][path.stem.removeprefix("metrics_")] = [json.loads(line) for line in path.read_text().splitlines()]
        if (results_dir / "corrected" / f"{graph}.json").exists():
            entry["corrected"] = json.loads((results_dir / "corrected" / f"{graph}.json").read_text())
        if (directory / "every_entity.json").exists():
            entry["every_entity"] = json.loads((directory / "every_entity.json").read_text())["scores"]
        for path in sorted(directory.glob("full_ranking_test_*.json")):
            run, _, candidates = path.stem.removeprefix("full_ranking_test_").rpartition("_")
            entry["full_ranking"].setdefault(run, {})[candidates] = json.loads(path.read_text())
        out[graph] = entry
    return out


def headline_row(graph: str, entry: dict, model: str = MAIN_MODEL) -> dict:
    """The comparable measures for one graph and one model's ranks; a score that was not run is None."""
    look = entry["lookalikes"]
    nodes, held = look["node_structure"], look["held_out"]
    main = look["scores"].get(model)
    by_overlap = held["by_overlap"]
    row = {
        "graph": graph,
        "features": FEATURE_RUNS.get(model) or ("text embeddings" if graph == "robokop" else "random vectors"),
        "edges_overlap_080": sum(b["edges"] for b in by_overlap[8:]) / sum(b["edges"] for b in by_overlap),
        "nodes_with_1000_twins": nodes["twin_counts"]["bands"][-1]["share"],
        "exact_duplicates": nodes["with_exact_duplicate"],
        "largest_family": nodes["families"]["largest"][0]["size"] if nodes["families"]["largest"] else 0,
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
    if main and len(look["relations_reported"]) >= 3:
        from cleangat.relation_scores import rank_correlation

        ids = [str(r["id"]) for r in look["relations_reported"]]
        row["correlation_with_rivals"] = rank_correlation(np.array([main["per_relation_rivals"][i] for i in ids]), np.array([main["per_relation_mrr"][i] for i in ids]))
    else:
        row["correlation_with_rivals"] = None
    row["left_without_twin"] = main["mrr_without_twin"] / main["mrr"] if main and main["mrr_without_twin"] is not None else None
    for other in MODELS:
        row[f"mrr_{other}"] = look["scores"][other]["mrr"] if other in look["scores"] else None
    return row


def headline_rows(data: dict[str, dict]) -> list[dict]:
    """One row per graph, and a second for a graph whose main model was also trained on random vectors."""
    rows = []
    for graph, entry in data.items():
        rows.append(headline_row(graph, entry))
        if "gat_residual_random" in entry["lookalikes"]["scores"]:
            rows.append(headline_row(graph, entry, "gat_residual_random"))
    return rows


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
        label = GRAPHS[graph] + (", model with text" if graph == "robokop" else "")
        top.plot(middle, [b["mrr"] for b in bins], "o-", color=COLOURS[graph], linewidth=2, label=label)
        extra = data[graph]["lookalikes"]["scores"].get("gat_residual_random") if model == MAIN_MODEL else None
        if extra:
            bins = [b for b in extra["by_overlap"] if b["mrr"] is not None and b["edges"] >= 20]
            top.plot([(b["low"] + b["high"]) / 2 for b in bins], [b["mrr"] for b in bins], "o--", color=COLOURS[graph], linewidth=1.5, markersize=4, label=GRAPHS[graph] + ", model with random vectors")
    for graph in data:
        bins = data[graph]["lookalikes"]["held_out"]["by_overlap"]
        total = sum(b["edges"] for b in bins)
        bottom.plot([(b["low"] + b["high"]) / 2 for b in bins], [b["edges"] / total for b in bins], "o-", color=COLOURS[graph], linewidth=1.5, markersize=4)
    top.axhline(CHANCE, color=MUTED, linewidth=0.8, linestyle=":")
    top.set_ylim(0, 1)
    top.set_ylabel("MRR of the edges in the bin", fontsize=9, color=MUTED)
    top.legend(frameon=False, fontsize=9, loc="upper left")
    top.set_title("How well a held-out edge is predicted, by how close its best look-alike in training is", fontsize=11, color=INK, loc="left")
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
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.03, 0.95), ncol=len(data))
    for ax in axes:
        _style(ax, "both")
    fig.suptitle(f"One point per relation with at least 50 validation edges. {MODELS[model]}.", fontsize=11, color=MUTED, x=0.03, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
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
            lines.append(f"| {title} | {source['version']} | {source['licence']} | | | | | | not finished: {NOT_FINISHED.get(graph, 'no results').split('. ')[0]} |")
            continue
        look, provenance = data[graph]["lookalikes"], data[graph].get("provenance", {})
        split = "as published" if provenance.get("split", {}).get("unit") == "as published" else "by node pair, 5% / 5%"
        types = len(provenance.get("node_types", {}))
        lines.append(f"| {title} | {source['version']}; {source['citation']} | {source['licence']} | {look['nodes']:,} | {sum(look['edges'].values()):,} | {look['relations']} | "
                     f"{types if types > 1 else 'none'} | {split} | fixed random vectors{' and type flags' if types > 1 else ''} |")
    return lines


def headline_table(rows: list[dict]) -> list[str]:
    lines = [
        "| Graph | Node features | Nodes with a look-alike | Held-out edges with a look-alike | MRR, all edges | MRR, edges with a look-alike | MRR, edges without | "
        "Share of the score left without | Per relation: MRR against look-alike share | Per relation: MRR against size | Per relation: MRR against rivals left | "
        "Per edge: reciprocal rank against overlap |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {GRAPHS[row['graph']]} | {row['features']} | {row['nodes_with_twin']:.0%} | {row['edges_with_twin']:.0%} | {number(row['mrr'])} | {number(row['mrr_with_twin'])} | "
            f"{number(row['mrr_without_twin'])} | {number(row['left_without_twin'], '.0%')} | {number(row['correlation_with_twin_share'], '.2f')} | "
            f"{number(row['correlation_with_train_edges'], '.2f')} | {number(row['correlation_with_rivals'], '.2f')} | {number(row['correlation_per_edge'], '.2f')} |"
        )
    return lines


def structure_tables(data: dict[str, dict]) -> list[str]:
    bands = [band["label"] for band in next(iter(data.values()))["lookalikes"]["node_structure"]["twin_counts"]["bands"]]
    lines = ["| Graph | Nodes | Exact duplicate of another node | " + " | ".join(label.replace("twin", "look-alike").capitalize() for label in bands) + " | 99th percentile | Most look-alikes of any node |",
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
        if row["features"] == FEATURE_RUNS["gat_residual_random"] and row["graph"] == "robokop":
            continue  # the second ROBOKOP row repeats the first here
        entry = data[row["graph"]]
        sweep = entry.get("similarity_summary")
        best = max((t[variant]["mrr"]["edge"], t["threshold"], variant) for t in sweep["thresholds"] for variant in sweep["variants"]) if sweep else None
        baseline = entry["lookalikes"]["scores"].get("similarity")
        lines.append(f"| {GRAPHS[row['graph']]} | " + " | ".join(number(row[f"mrr_{m}"]) for m in MODELS) + " | "
                     + (f"{best[0]:.3f} ({best[2].replace('_', ' ')}, overlap at least {best[1]:g})" if best else "not run") + " | "
                     + (number(baseline["correlation_with_twin_share"], ".2f") if baseline else "not run") + " |")
    return lines


def corrected_section(data: dict[str, dict]) -> list[str]:
    """Every predictor's MRR as first ranked and corrected for undirected edges stored one way, and the relations that moves."""
    shown = {graph: entry["corrected"] for graph, entry in data.items() if "corrected" in entry}
    if not shown:
        return []
    titles = {"similarity": "Similarity baseline", "gat_residual": "GAT, residual + LayerNorm", "rotate": "RotatE", "distmult": "DistMult"}
    lines = [
        "**A correction for undirected edges.** An undirected edge between A and B that is stored only as A to B leaves A among the wrong answers for B, although the two are linked in training. "
        "Every predictor was ranked again without such candidates (`--filter-reversed`), and the change applied to undirected relations only (`cleangat.undirected`): "
        "where a relation has a direction, the reversed edge is not known to be true. DistMult and RotatE, which are described in [what we learned](../what-we-learned.md), are included because the correction matters most to DistMult.",
        "",
        "| Graph | Edges in undirected relations | Validation queries that lose a wrong answer | " + " | ".join(f"MRR, {title}, first ranked | corrected" for title in titles.values()) + " |",
        "|---|---|---|" + "---|" * (2 * len(titles)),
    ]
    for graph, result in shown.items():
        scores = result["scores"]
        lines.append(f"| {GRAPHS[graph]} | {result['undirected_share_of_edges']:.0%} | {scores['distmult']['queries_affected']:.1%} | "
                     + " | ".join(f"{scores[m]['mrr']:.3f} | {scores[m]['mrr_corrected']:.3f}" for m in titles) + " |")
    lines += ["", "The relations the filter acts on, up to five per graph, by how many wrong answers it removes. Those marked as directed were left as first ranked.", "",
              "| Graph | Relation | Undirected | Validation edges | Wrong answers removed per query | DistMult MRR, first ranked | DistMult MRR, filtered |", "|---|---|---|---|---|---|---|"]
    for graph, result in shown.items():
        relations = result["scores"]["distmult"]["relations"]
        lines += [f"| {GRAPHS[graph]} | {r['name'][:70]} | {'yes' if r['undirected'] else 'no'} | {r['edges']:,} | {r['removed_per_query']:.1f} | {r['mrr']:.3f} | {r['mrr_filtered']:.3f} |" for r in relations[:5]]
        if not relations:
            lines.append(f"| {GRAPHS[graph]} | none | | | | | |")
    return [*lines, ""]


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


def biokg_finding(data: dict[str, dict]) -> list[str]:
    """What ogbl-biokg adds: a second very redundant graph, where relation size and look-alike share are tangled."""
    if "ogbl_biokg" not in data or MAIN_MODEL not in data["ogbl_biokg"]["lookalikes"]["scores"]:
        return []
    from cleangat.relation_scores import rank_correlation

    look = data["ogbl_biokg"]["lookalikes"]
    scored, relations = look["scores"][MAIN_MODEL], look["relations_reported"]
    interactions = [r for r in relations if r["name"].startswith("drug-drug")]
    rest = [r for r in relations if not r["name"].startswith("drug-drug")]
    mrr = lambda group: np.array([scored["per_relation_mrr"][str(r["id"])] for r in group])
    family = look["node_structure"]["families"]["largest"][0]
    return [
        f"- **ogbl-biokg is as redundant as ROBOKOP, from a different source.** Its look-alikes are mostly Gene Ontology terms: the largest family is {family['size']:,} function nodes, most of which link to the same "
        f"root term. Its relations fall into two groups. {len(interactions)} of the {len(relations)} are drug-drug interaction types whose held-out edges almost never have a look-alike "
        f"(median share {np.median([r['twin_share'] for r in interactions]):.0%}) and score a median MRR of {np.median(mrr(interactions)):.2f}. Among the other {len(rest)}, MRR follows look-alike share closely "
        f"(rank correlation {rank_correlation(np.array([r['twin_share'] for r in rest]), mrr(rest)):.2f}). Relation size also correlates with MRR in this graph, "
        "because its large relations are the redundant ones and the small ones are the interaction types; size and look-alike share cannot be told apart here.",
    ]


def primekg_finding(data: dict[str, dict]) -> list[str]:
    """What PrimeKG adds: most held-out edges have a look-alike, two relations hold most edges, and the GAT leaves the rest unused."""
    if "primekg" not in data or MAIN_MODEL not in data["primekg"]["lookalikes"]["scores"]:
        return []
    look = data["primekg"]["lookalikes"]
    relations, scored, baseline = look["relations_reported"], look["scores"][MAIN_MODEL], look["scores"]["similarity"]
    by_name = {r["name"]: r for r in relations}
    two = [by_name["anatomy_protein_present"], by_name["drug_drug"]]
    rest = [r for r in relations if r not in two]
    mrr = lambda group, model: sum(model["per_relation_mrr"][str(r["id"])] * r["valid_edges"] for r in group) / sum(r["valid_edges"] for r in group)
    unused = [r for r in rest if r["twin_share"] >= 0.5]
    scores = [scored["per_relation_mrr"][str(r["id"])] for r in unused]
    return [
        f"- **PrimeKG is mostly two relations.** `anatomy_protein_present` and `drug_drug` hold {sum(r['valid_edges'] for r in two) / look['edges']['valid']:.0%} of its validation edges, and "
        f"nearly all of those have a look-alike ({two[0]['twin_share']:.0%} and {two[1]['twin_share']:.0%}). The GAT scores {mrr(two[:1], scored):.2f} and {mrr(two[1:], scored):.2f} on them, "
        f"and {mrr(rest, scored):.2f} on the edges of the other {len(rest)} relations taken together, where the baseline scores {mrr(rest, baseline):.2f}. "
        f"In {len(unused)} of those {len(rest)}, at least half of the held-out edges have a look-alike, and the GAT still scores only {min(scores):.2f} to {max(scores):.2f}. "
        "So its relation scores do not follow look-alike share here.",
    ]


def primekg_handling(data: dict[str, dict]) -> list[str]:
    """How PrimeKG's undirected edges were handled, what that costs, and how its GAT trained."""
    entry = data.get("primekg", {})
    if not {"direction_primekg", "reversed_primekg", "provenance"} <= set(entry):
        return []
    look, ignoring, log = entry["lookalikes"], entry["direction_primekg"]["held_out"]["ignoring_direction"], entry["logs"]["residual_layernorm"]
    drug = str(next(r["id"] for r in look["relations_reported"] if r["name"] == "drug_drug"))
    top, last = best_epoch(log), log[-1]
    pair = lambda model: f"{look['scores'][model]['mrr']:.3f} to {entry['reversed_primekg']['scores'][model]['mrr']:.3f}"
    return [
        "",
        "**PrimeKG.** `kg.csv` is a copy supplied by the project's owner, since Harvard Dataverse refused the download. It matches the paper's tables exactly: "
        f"{entry['provenance']['notes']['edge_rows']:,} rows, {look['nodes']:,} nodes, and the same count for each of the 10 node types and {look['relations']} relations. No published checksum was found to compare it with; its SHA-256 is in `provenance.json`.",
        "",
        f"- Its edges have no direction, and each is listed both ways. The two rows were folded into one edge, which gives {sum(look['edges'].values()):,}. That is 185 fewer than half the rows, because a drug and a protein "
        "linked in two ways (target and enzyme, say) are listed once for each under one relation.",
        "- An edge between two types always points the same way. One between two nodes of one type points from the lower node number to the higher, which means nothing. "
        f"Those are {ignoring['share_of_train']:.0%} of training edges. Hetionet lists its undirected edges once too, but they are 10% of its edges; ogbl-biokg lists all of its edges within a type both ways.",
        f"- **This hardly affects which edges have a look-alike**: {look['held_out']['with_twin']:.0%} as pointed, {ignoring['with_twin']:.0%} with the direction of those relations ignored.",
        "- **It also leaves true neighbours among the wrong answers.** When A and B are linked and stored as A to B, A can still be drawn as a wrong answer for B. "
        f"Ranking again without such candidates moves the GAT from {pair('gat_residual')} and the similarity baseline from {pair('similarity')}. It matters more to DistMult: see the end of section 4.",
        f"- **The GAT was at its best after its first epoch** ({top['valid']['mrr']:.3f} on the 20,000 edges checked after each epoch) and stood at {last['valid']['mrr']:.3f} after {last['epoch']}. The fall is in `drug_drug`, "
        f"from {top['valid']['per_relation_mrr'][drug]:.2f} to {last['valid']['per_relation_mrr'][drug]:.2f}. A second seed did the same (0.356 after one epoch, 0.293 after four). We have not looked into why.",
    ]


def findings(data: dict[str, dict], rows: list[dict]) -> list[str]:
    """The answer, in prose, with its numbers taken from the results."""
    by_graph = {}
    for row in rows:
        by_graph.setdefault(row["graph"], row)  # a graph's first row is its main one
    listed = [by_graph[g] for g in data]
    others = [row for row in listed if row["graph"] != "robokop"]
    say = lambda key, form: ", ".join(f"{GRAPHS[row['graph']]} {number(row[key], form)}" for row in listed)
    lines = [
        "## The answer",
        "",
        "**No and yes. Answering by likeness is not a ROBOKOP problem: every graph shows it. How much of the score it accounts for is a property of "
        "the graph. ROBOKOP has the largest families of near-copies and PrimeKG the most held-out edges with a look-alike; FB15k-237, the only graph here "
        "that is not biomedical, has very few.**",
        "",
        "What is the same in every graph:",
        "",
        f"- **A held-out edge is predicted better the closer its best look-alike in training.** MRR rises with overlap in every graph (first figure), though in PrimeKG it drops back above 80%. "
        f"Edges with a look-alike against edges without: " + "; ".join(f"{GRAPHS[r['graph']]} {number(r['mrr_with_twin'])} against {number(r['mrr_without_twin'])}" for r in listed) + ".",
        f"- **A relation's MRR follows its share of held-out edges with a look-alike, not its size, in every graph but PrimeKG.** Rank correlation with look-alike share: {say('correlation_with_twin_share', '.2f')}. "
        f"With training edges: {say('correlation_with_train_edges', '.2f')}. "
        "ogbl-biokg is the exception on size, because there the two are tangled, and PrimeKG on look-alike share (both below).",
        f"- **The per-relation pattern is weaker in FB15k-237**, and something else orders its relations better: how few rivals are left to rank against "
        f"(rank correlation {say('correlation_with_rivals', '.2f')}). Many FB15k-237 relations have a handful of possible answers (a gender, a currency, a type of union) and score near 1 with no look-alikes. "
        "Among its relations with at least 200 rivals the correlation with look-alike share is 0.52.",
        "",
        "What differs:",
        "",
        f"- **How many held-out edges have a look-alike.** {say('edges_with_twin', '.0%')}. So the score left on edges without one, as a share of the headline: "
        f"{say('left_without_twin', '.0%')}.",
        f"- **How extreme the redundancy is.** Nodes with 1,000 or more look-alikes: {say('nodes_with_1000_twins', '.0%')}. Nodes that are an exact duplicate of another: "
        f"{say('exact_duplicates', '.0%')}. Largest family: {say('largest_family', ',')} nodes. Held-out edges whose best look-alike overlaps by 80% or more, "
        f"where ROBOKOP's MRR is above 0.8: {say('edges_overlap_080', '.1%')}.",
        "- **Hetionet behaves like ROBOKOP without the lipid block**: about as many held-out edges have a look-alike, the per-relation pattern is the same, and edges without one "
        "score low. Its look-alikes are ordinary (genes annotated to the same processes or expressed in the same tissues), in families of hundreds, not tens of thousands.",
        *biokg_finding(data),
        *primekg_finding(data),
        "- **FB15k-237 is the other end.** Few held-out edges have a look-alike, so the headline is almost all earned without one. The mechanism is still there: the few edges "
        "with a look-alike score twice as high, and MRR climbs steadily with overlap below 50% too, where most of its edges sit. FB15k-237 was built to remove edges that can be read "
        "off a near-copy (inverse relations taken out, held-out pairs not linked in training), and it shows.",
        "",
        "Other things that showed up:",
        "",
    ]
    hetionet, fb = by_graph.get("hetionet"), by_graph.get("fb15k237")
    if hetionet:
        lines.append(f"- **On Hetionet the similarity baseline beats the GAT**, {number(hetionet['mrr_similarity'])} against {number(hetionet['mrr_gat_residual'])}"
                     + (f", and on PrimeKG, {number(by_graph['primekg']['mrr_similarity'])} against {number(by_graph['primekg']['mrr_gat_residual'])}" if "primekg" in by_graph else "")
                     + ". On Hetionet the GAT's curve goes flat above 50% overlap "
                     "where the baseline's keeps rising (section 4). On FB15k-237 the GAT is well ahead of the baseline" + (f", {number(fb['mrr_gat_residual'])} against {number(fb['mrr_similarity'])}" if fb else "")
                     + (f", and on ogbl-biokg somewhat ahead, {number(by_graph['ogbl_biokg']['mrr_gat_residual'])} against {number(by_graph['ogbl_biokg']['mrr_similarity'])}." if "ogbl_biokg" in by_graph else "."))
    random_row = next((r for r in rows if r["graph"] == "robokop" and r["features"] == "random vectors"), None)
    if random_row:
        text_row = by_graph["robokop"]
        lines.append(f"- **Without text, ROBOKOP looks like Hetionet.** The ROBOKOP model trained on random vectors scores {number(random_row['mrr'])} against {number(text_row['mrr'])} with text, and on edges without a "
                     f"look-alike {number(random_row['mrr_without_twin'])} against {number(text_row['mrr_without_twin'])}, close to Hetionet's {number(hetionet['mrr_without_twin']) if hetionet else 'not run'}. "
                     f"Proportionally, text helps most where there is no look-alike to copy from (the score there falls by two fifths without it, against a sixth on edges with one), and the per-relation pattern is, if anything, stronger without it ({number(random_row['correlation_with_twin_share'], '.2f')}). "
                     f"Without text the similarity baseline is ahead of the GAT on ROBOKOP too, {number(text_row['mrr_similarity'])} against {number(random_row['mrr'])}.")
    if fb and data["fb15k237"]["full_ranking"]:
        full = data["fb15k237"]["full_ranking"]
        default, uniform = full.get("residual_layernorm", {}), full.get("residual_layernorm_uniform100", {})
        if "all" in default and "all" in uniform and "relation" in default:
            lines.append(f"- **The FB15k-237 check against published numbers passes, with a catch.** Trained as for ROBOKOP, the model scores {default['all']['mrr']:.3f} against every entity, far below "
                         f"published results, and {default['relation']['mrr']:.3f} against the relation's own nodes. Training here only ever uses negatives from the relation's own nodes, so nothing teaches the "
                         f"model to rank a film below a person as someone's spouse. With negatives drawn from all entities it scores {uniform['all']['mrr']:.3f} (Hits@10 {uniform['all']['hits_at_10']:.3f}), "
                         "beside R-GCN's published 0.248 (0.417). The encoder is sound; this project's MRRs are not comparable with all-entity ones (section 5).")
    lines += [
        "- **The residual + LayerNorm model is ahead of the plain one on every graph where both were run**, which leaves out PrimeKG. The plain model peaks early and declines on Hetionet and ogbl-biokg, as on ROBOKOP; on FB15k-237 it does not (section 4).",
        "",
        "Limits:",
        "",
        *[f"- **{GRAPHS[graph]} is not done:** {reason}." for graph, reason in NOT_FINISHED.items() if graph not in data],
        "- PrimeKG's edges have no direction, and its file lists each one both ways. They were folded into one edge each, as Hetionet lists its own undirected edges; ogbl-biokg keeps both "
        "directions of its edges between nodes of one type (section 2).",
        "- One training run and one seed per graph and model. ROBOKOP's seeds differ by about 0.01 in MRR.",
        "- The other graphs have random vectors where ROBOKOP's main model had text embeddings"
        + (". The ROBOKOP model trained on random vectors is the second ROBOKOP row of the table." if any(r["features"] == "random vectors" and r["graph"] == "robokop" for r in rows)
           else "; the ROBOKOP model trained on random vectors scored 0.297 at its best epoch against 0.389, and has no per-edge ranks yet."),
        "- Scores are on validation edges at the epoch with the best validation MRR, as for ROBOKOP, so they are slightly flattering in the same way for every graph.",
        "- 50% overlap is a cut on a continuum. FB15k-237 scores about 0.4 to 0.6 on edges whose best look-alike overlaps by 20 to 50%; ROBOKOP and Hetionet score under 0.3 there. "
        "Why a weak look-alike is worth more in FB15k-237 is not answered here.",
        "- The look-alike numbers for ROBOKOP differ a little from the earlier pages (45% of held-out edges against 37%, 0.63 and 0.19 against 0.70 and 0.20, rank correlation "
        "0.81 over 66 relations against 0.86 over 40) because every stand-in is compared here, not 20 sampled ones, and relations are taken from all validation edges.",
        "",
    ]
    return lines


HOW_IT_WAS_RUN = [
    "## 7. How it was run",
    "",
    "Everything ran on Hatteras (Slurm, CPUs only) except the ROBOKOP models, which were trained earlier on ASHE. The ROBOKOP model trained on random vectors",
    "was ranked on Hatteras from its ASHE checkpoint, because the ASHE queue was taken for the whole day.",
    "",
    "- Sources were downloaded on the login node with `curl` into `~/cleangat/other-graphs/sources/<graph>/` (file list in `cleangat.external_graphs.SOURCES`).",
    "- PrimeKG was run later, from `~/cleangat/primekg`, with `slurm/hatteras/primekg.sh`; `kg.csv` was copied there from the laptop.",
    "- The branch was pushed over SSH to a bare repository on the cluster, cloned into a run folder, and its environment built on the login node with `uv sync --python 3.12`.",
    "- Every step is one module run through `hatteras/run.sbatch`: `external_graphs` (inputs), `train` (32 cores), `similarity run` and `merge`, `evaluate`, `full_ranking`, `graph_lookalikes`.",
    "  `hatteras/finish.sh` submits the evaluations of a graph's runs and the analysis after them; `hatteras/collect.sh` copies the JSON results back.",
    "- Same settings as ROBOKOP: 3 layers, 256 channels, 4 heads, fan-outs 15/10/5, batch 4,096, 4 negatives, learning rate 0.001, 999 candidates. What graph size forced: the number of",
    "  epochs. An epoch is 67 batches on FB15k-237, 495 on Hetionet, 890 on PrimeKG and 1,047 on ogbl-biokg against 1,625 on ROBOKOP, so runs went on until validation MRR had stopped rising for many epochs, and were then stopped.",
    "  FB15k-237 was validated and checkpointed every 5 epochs.",
    "",
]


def page(data: dict[str, dict]) -> str:
    rows = headline_rows(data)
    lines = [
        "# Is it a ROBOKOP problem? The same analysis on four other graphs",
        "",
        "*Generated by `python -m cleangat.other_graphs`. Follows [what the validation MRR averages over](relation-scores.md) and "
        "[training without the near-identical families](no-twins.md).*",
        "",
        *findings(data, rows),
        "## 1. The five graphs side by side",
        "",
        "One row per graph. Every MRR is this project's residual + LayerNorm GAT on the graph's validation edges, each true node ranked among "
        "999 candidates drawn from the relation's own training nodes with true edges removed, as for ROBOKOP.",
        "",
        "- **Look-alike**: two nodes whose training neighbourhoods, as sets of (relation, direction, neighbour), overlap by at least 50%.",
        "- **A held-out edge has a look-alike** when another node has the same edge in training and is a look-alike of the node it stands in for.",
        "- **Share of the score left without**: MRR on edges without a look-alike, divided by MRR on all edges.",
        "- The last four columns are rank correlations. The first three are across relations with at least 50 validation edges; the last is across",
        "  sampled edges, between the overlap of an edge's closest look-alike and its reciprocal rank.",
        "- **Rivals left**: of the 999 candidates, how many remain once true edges are removed. A relation with few possible answers has few.",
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
        *primekg_handling(data),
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
        *corrected_section(data),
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
        for name, scored in data["fb15k237"].get("every_entity", {}).items():
            bins = [b for b in scored["by_overlap"] if b["mrr"] is not None and b["edges"] >= 20]
            lines += [
                "The look-alike pattern does not depend on how candidates are chosen. The model trained with all negatives uniform, with validation edges ranked against every entity: "
                f"MRR {scored['mrr']:.3f}; {number(scored['mrr_with_twin'])} on edges with a look-alike and {number(scored['mrr_without_twin'])} without; from {bins[0]['mrr']:.2f} in the lowest overlap bin to "
                f"{bins[-1]['mrr']:.2f} in the highest with 20 edges; rank correlation of relation MRR with look-alike share {number(scored['correlation_with_twin_share'], '.2f')}, with size "
                f"{number(scored['correlation_with_train_edges'], '.2f')}.",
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
