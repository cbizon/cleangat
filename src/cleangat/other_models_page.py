"""The page and figures for ``cleangat.other_models``, from the JSON its ``compute`` writes.

Tables and figures are filled from the results. The sentences that draw
conclusions quote numbers from the results too, but the conclusions were
written for the runs that were made: ``answer`` holds them, with the checks
that say when a sentence no longer describes the numbers.
"""

import json
from pathlib import Path

import numpy as np

from cleangat.other_models import MEASURES, MODELS, REFERENCE
from cleangat.relation_scores import LOW_MRR, TWIN_OVERLAP

COLOURS = {"plain": "#7fb2ec", "residual_layernorm": "#257de0", "rgcn": "#00b894", "features_mlp": "#9b8bb4",
           "node2vec_mlp": "#f4b030", "rotate": "#e0452f", "distmult": "#f47230"}
DASHES = {"plain": "--", "features_mlp": ":"}
GROUPS = {"twin": "With a twin", "no_twin": "Without a twin", "no_twin_without_lipid": "Without a twin, lipid relations set aside",
          "no_stand_in": "No other node has the edge at all"}
# A relation is said to be got by one model and not another when their MRRs differ by this much.
CLEAR_GAP = 0.1


def number(value, digits: int = 3) -> str:
    return "n/a" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value:.{digits}f}"


def figure_overlap(result: dict, out: Path) -> None:
    """Every model's MRR against the overlap of the closest look-alike, on shared axes."""
    import matplotlib.pyplot as plt

    from cleangat.pilot_report import INK, MUTED, _style

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 7), sharex=True, gridspec_kw={"height_ratios": [3.4, 1]})
    for key, model in result["models"].items():
        bins = [b for b in model["curve"] if b["mrr"] is not None and b["edges"] >= 20]
        middle = [(b["low"] + b["high"]) / 2 for b in bins]
        top.plot(middle, [b["mrr"] for b in bins], "o", linestyle=DASHES.get(key, "-"), color=COLOURS[key], linewidth=2, markersize=4, label=MODELS[key]["title"])
    edges = [b for b in result["models"][REFERENCE]["curve"]]
    bottom.bar([(b["low"] + b["high"]) / 2 for b in edges], [max(b["edges"], 1) for b in edges], width=0.07, color=MUTED)
    top.set_ylabel("MRR of the edges in the bin", fontsize=9, color=MUTED)
    top.set_ylim(0, 1)
    top.legend(frameon=False, fontsize=8.5, loc="upper left")
    top.set_title(f"How well an edge is predicted, by how close its best look-alike in training is ({result['split']} edges)", fontsize=11, color=INK, loc="left")
    bottom.set_yscale("log")
    bottom.set_ylabel("edges (log)", fontsize=9, color=MUTED)
    bottom.set_xlabel("overlap of the edge's closest look-alike in training; bins of fewer than 20 edges are not drawn", fontsize=9, color=MUTED)
    bottom.set_xticks(np.linspace(0, 1, 11))
    for ax in (top, bottom):
        _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def figure_relations(result: dict, out: Path) -> None:
    """Per-relation MRR against twin share, one panel per model, shared axes."""
    import matplotlib.pyplot as plt

    from cleangat.pilot_report import INK, MUTED, _style

    keys = list(result["models"])
    columns = 4
    rows = -(-len(keys) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.1 * columns, 3.0 * rows), sharex=True, sharey=True, squeeze=False)
    share = np.array([r["twin_share"] for r in result["relations"]])
    lipid = np.array([r["lipid"] for r in result["relations"]])
    for ax, key in zip(axes.ravel(), keys):
        mrr = np.array([r["mrr"][key] for r in result["relations"]])
        ax.scatter(share[~lipid], mrr[~lipid], s=16, color=COLOURS[key])
        ax.scatter(share[lipid], mrr[lipid], s=26, facecolors="none", edgecolors=COLOURS[key])
        ax.set_title(f"{MODELS[key]['title']}  ({result['models'][key]['correlation']['twins']:.2f})", fontsize=9, color=INK, loc="left")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        _style(ax)
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("share of held-out edges with a twin", fontsize=8.5, color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("relation's MRR", fontsize=8.5, color=MUTED)
    fig.suptitle("Each relation's MRR against its share of held-out edges with a twin in training (rank correlation in brackets; open circles are the lipid relations)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def headline_table(result: dict) -> list[str]:
    lines = [
        "| Model | Node inputs | Reads neighbours | MRR, edges | MRR, relations | MRR, edges, lipid set aside | MRR, relations, lipid set aside | MRR, edges without a twin | Follows twin share | Follows size |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, m in result["models"].items():
        lines.append(f"| {MODELS[key]['title']} | {MODELS[key]['inputs']} | {MODELS[key]['neighbours']} | {number(m['all']['edge']['mrr'])} | {number(m['all']['relation']['mrr'])} | "
                     f"{number(m['without_lipid']['edge']['mrr'])} | {number(m['without_lipid']['relation']['mrr'])} | {number(m['groups']['no_twin']['edge']['mrr'])} | "
                     f"{number(m['correlation']['twins'], 2)} | {number(m['correlation']['size'], 2)} |")
    return lines


def hits_table(result: dict) -> list[str]:
    lines = [
        "| Model | Lipid relations | " + " | ".join(f"{title}, {average}" for title in MEASURES.values() for average in ("edges", "relations")) + " |",
        "|---|---|" + "---|" * (2 * len(MEASURES)),
    ]
    for part, title in (("all", "included"), ("without_lipid", "set aside")):
        for key, m in result["models"].items():
            lines.append(f"| {MODELS[key]['title']} | {title} | " + " | ".join(number(m[part][average][name]) for name in MEASURES for average in ("edge", "relation")) + " |")
    return lines


def correlation_table(result: dict) -> list[str]:
    lines = ["| Model | Twin share | Training edges | Twin share, lipid set aside | Training edges, lipid set aside | Median relation's MRR | Relations below 0.1 |", "|---|---|---|---|---|---|---|"]
    for key, m in result["models"].items():
        c = m["correlation"]
        lines.append(f"| {MODELS[key]['title']} | {number(c['twins'], 2)} | {number(c['size'], 2)} | {number(c['twins_without_lipid'], 2)} | {number(c['size_without_lipid'], 2)} | "
                     f"{number(m['median_relation'], 2)} | {m['relations_below_low']} of {len(result['relations'])} |")
    return lines


def overlap_table(result: dict) -> list[str]:
    keys = list(result["models"])
    lines = ["| Overlap of the closest look-alike | Edges | " + " | ".join(MODELS[key]["title"] for key in keys) + " |", "|---|---|" + "---|" * len(keys)]
    for i, bin_ in enumerate(result["models"][REFERENCE]["curve"]):
        if bin_["edges"]:
            lines.append(f"| {bin_['low']:.1f} to {bin_['high']:.1f} | {bin_['edges']:,} | " + " | ".join(number(result["models"][key]["curve"][i]["mrr"]) for key in keys) + " |")
    return lines


def group_table(result: dict) -> list[str]:
    keys = list(result["models"])
    lines = ["| Edges | Average over | Number | " + " | ".join(MODELS[key]["title"] for key in keys) + " |", "|---|---|---|" + "---|" * len(keys)]
    for group, title in GROUPS.items():
        first = result["models"][REFERENCE]["groups"][group]
        lines.append(f"| {title} | edges | {first['edges']:,} | " + " | ".join(number(result["models"][key]["groups"][group]["edge"]["mrr"]) for key in keys) + " |")
        lines.append(f"| {title} | relations | {first['relations']} | " + " | ".join(number(result["models"][key]["groups"][group]["relation"]["mrr"]) for key in keys) + " |")
    return lines


def relation_table(result: dict) -> list[str]:
    keys = list(result["models"])
    lines = ["| Relation | Training edges | Rivals left | Twin share | " + " | ".join(MODELS[key]["title"] for key in keys) + " |", "|---|---|---|---|" + "---|" * len(keys)]
    for r in sorted(result["relations"], key=lambda r: -r["mrr"][REFERENCE]):
        best = max(r["mrr"].values())
        cells = [f"**{r['mrr'][key]:.2f}**" if r["mrr"][key] == best else f"{r['mrr'][key]:.2f}" for key in keys]
        lines.append(f"| {r['name']}{' (lipid)' if r['lipid'] else ''} | {r['train_edges']:,} | {r['rivals']:.0f} | {r['twin_share']:.0%} | " + " | ".join(cells) + " |")
    return lines


def gaps(result: dict, key: str) -> tuple[list[dict], list[dict]]:
    """Relations ``key`` gets clearly better than the reference, and clearly worse, largest gap first."""
    ahead = sorted((r for r in result["relations"] if r["mrr"][key] - r["mrr"][REFERENCE] >= CLEAR_GAP), key=lambda r: r["mrr"][REFERENCE] - r["mrr"][key])
    behind = sorted((r for r in result["relations"] if r["mrr"][REFERENCE] - r["mrr"][key] >= CLEAR_GAP), key=lambda r: r["mrr"][key] - r["mrr"][REFERENCE])
    return ahead, behind


def gap_table(result: dict) -> list[str]:
    def listed(relations, key):
        return "; ".join(f"{r['name']} ({r['mrr'][key]:.2f} against {r['mrr'][REFERENCE]:.2f})" for r in relations) or "none"

    lines = [f"| Model | Relations it gets and the {MODELS[REFERENCE]['title']} does not | Relations the {MODELS[REFERENCE]['title']} gets and it does not |", "|---|---|---|"]
    for key in result["models"]:
        if key != REFERENCE:
            ahead, behind = gaps(result, key)
            lines.append(f"| {MODELS[key]['title']} | {listed(ahead, key)} | {listed(behind, key)} |")
    return lines


def watched_table(result: dict, watched: list[str]) -> list[str]:
    keys = list(result["models"])
    by_name = {r["name"]: r for r in result["relations"]}
    lines = ["| Relation | Training edges | Twin share | " + " | ".join(MODELS[key]["title"] for key in keys) + " |", "|---|---|---|" + "---|" * len(keys)]
    for name in watched:
        r = by_name[name]
        lines.append(f"| {name} | {r['train_edges']:,} | {r['twin_share']:.0%} | " + " | ".join(f"{r['mrr'][key]:.3f}" for key in keys) + " |")
    return lines


def tuning_table(results: dict) -> list[str]:
    lines = ["| Model | Run | Epochs run | Best epoch | Best validation MRR (20,000 sampled edges) | Used |", "|---|---|---|---|---|---|"]
    for key, tried in results["tuning"].items():
        for run, t in tried.items():
            lines.append(f"| {MODELS[key]['title']} | {run} | {t['epochs']} | {t['epoch']} | {t['valid_mrr']:.3f} | {'yes' if run == results['models'][key]['run'] else 'no'} |")
    return lines


def write(results_dir: Path, docs_dir: Path) -> None:
    """The page and its two figures, from ``test.json`` and ``valid.json`` in ``results_dir``."""
    import matplotlib

    matplotlib.use("Agg")
    test, valid = (json.loads((results_dir / f"{split}.json").read_text()) for split in ("test", "valid"))
    figure_overlap(test, docs_dir / "figures" / "other-models-overlap.png")
    figure_relations(test, docs_dir / "figures" / "other-models-relations.png")
    (docs_dir / "other-models.md").write_text(page(test, valid))
    print(f"wrote {docs_dir / 'other-models.md'}", flush=True)
