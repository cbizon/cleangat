"""The figures for docs/findings.md, drawn from stored result files only.

  - ``clean_models/<graph>.json``         ``cleangat.graph_lookalikes`` over the validation ranks of the main models
  - ``clean_models/primekg_reversed.json``  the same for PrimeKG, without the candidates that its undirected edges, stored one
                                          way round, would wrongly leave in as false answers
  - ``distmult_rules_clean/robokop/scores_{valid,test}.json``  rules, DistMult and the two together (``cleangat.rules_predict``)

A model trained at two learning rates is shown at the one with the better
validation MRR.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.synthesis import BLUE, GREEN, INK, MUTED, ORANGE, PURPLE, _save, _style, _title, midpoints

GRAPHS = {"robokop": "ROBOKOP", "hetionet": "Hetionet", "ogbl_biokg": "ogbl-biokg", "primekg": "PrimeKG", "fb15k237": "FB15k-237"}
# name, colour, the runs it may be (the best by validation is taken)
MODELS = {
    "copying": ("Copying (no model)", INK, ("similarity",)),
    "rotate": ("RotatE", ORANGE, ("rotate_lr0.001", "rotate_lr0.01")),
    "distmult": ("DistMult", GREEN, ("distmult_lr0.001", "distmult_lr0.01")),
    "gat": ("GAT", BLUE, ("free_L3", "gat")),  # over learned vectors, or over fixed random ones
}
READS_TEXT = {("robokop", "gat")}  # fixed vectors are random numbers on every graph but this one, and nothing here may read text
LIGHT = "#a9c8f0"


def best(results: dict[str, dict], graph: str, runs: tuple[str, ...]) -> dict:
    """The scores of whichever of ``runs`` has the highest validation MRR on ``graph``, leaving out any that read text."""
    return max((results[graph]["scores"][run] for run in runs if (graph, run) not in READS_TEXT), key=lambda s: s["mrr"])


def _overlap_axis(ax) -> None:
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_xlim(0, 1)
    ax.set_xlabel("Closest node to copy from", fontsize=9, color=MUTED)


def figure_graphs(results: dict[str, dict], out: Path) -> None:
    """One panel per graph: how close the best node to copy from is, for the sampled hidden edges. Near-copies are darker."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(GRAPHS), figsize=(3.3 * len(GRAPHS), 3.6), sharey=True)
    for ax, (graph, title) in zip(axes, GRAPHS.items()):
        held_out = results[graph]["held_out"]
        bins = held_out["by_overlap"]
        ax.bar(midpoints(bins), [b["edges"] / held_out["sampled"] for b in bins], width=0.086, color=[BLUE if b["low"] >= 0.5 - 1e-9 else LIGHT for b in bins])
        ax.annotate(f"{held_out['with_twin']:.0%} have a\nnear-copy", (0.04, 0.96), xycoords="axes fraction", fontsize=9, color=INK, va="top")
        ax.set_ylim(0, 0.5)
        _overlap_axis(ax)
        _title(ax, title)
        _style(ax)
    axes[0].set_ylabel("Share of hidden edges", fontsize=9, color=MUTED)
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    _save(fig, out)


def figure_models(results: dict[str, dict], out: Path) -> None:
    """Every graph: each model's MRR over all hidden edges, over those with a near-copy and over those without."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    names = list(GRAPHS)
    for ax, (value, title) in zip(axes, (("mrr", "All hidden edges"), ("mrr_with_twin", "Edges with a near-copy"), ("mrr_without_twin", "Edges without one"))):
        for y, graph in enumerate(reversed(names)):
            found = {key: best(results, graph, runs)[value] for key, (_, _, runs) in MODELS.items()}
            ax.plot([min(found.values()), max(found.values())], [y, y], color="#e6e6e6", linewidth=3, zorder=1)
            for key, (name, colour, _) in MODELS.items():
                square = key == "copying"  # drawn on top and smaller, so that a model level with it shows around it
                ax.scatter([found[key]], [y], s=42 if square else 110, color=colour, edgecolor="white", linewidth=0.8, zorder=5 if square else 3, marker="s" if square else "o",
                           label=name if y == 0 else None)
        ax.set_xlim(0, 0.72)
        ax.set_xlabel("MRR", fontsize=9, color=MUTED)
        _title(ax, title)
        _style(ax, "x")
    axes[0].set_yticks(range(len(names)), [GRAPHS[g] for g in reversed(names)], fontsize=10, color=INK)
    axes[0].set_ylim(-0.6, len(names) - 0.4)
    axes[1].legend(frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(0.5, 1.1), ncol=4, columnspacing=1.4, handletextpad=0.3)
    _save(fig, out)


def figure_curves(results: dict[str, dict], out: Path, min_edges: int = 50) -> None:
    """One panel per graph: MRR against how close the best node to copy from is. Bins with few edges are left off."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(GRAPHS), figsize=(3.3 * len(GRAPHS), 3.9), sharey=True)
    for ax, (graph, title) in zip(axes, GRAPHS.items()):
        for name, colour, runs in MODELS.values():
            kept = [b for b in best(results, graph, runs)["by_overlap"] if b["edges"] >= min_edges]
            ax.plot(midpoints(kept), [b["mrr"] for b in kept], color=colour, linewidth=2, marker="o", markersize=3.5, label=name)
        ax.set_ylim(0, 1)
        _overlap_axis(ax)
        _title(ax, title)
        _style(ax)
    axes[0].set_ylabel("MRR", fontsize=9, color=MUTED)
    axes[2].legend(frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(0.5, 1.1), ncol=4, columnspacing=1.4)
    _save(fig, out)


def figure_degree(results: dict[str, dict], out: Path, min_edges: int = 50) -> None:
    """One panel per graph: copying and RotatE against the number of edges of the hidden edge's less connected node."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(GRAPHS), figsize=(3.3 * len(GRAPHS), 3.9), sharey=True)
    for ax, (graph, title) in zip(axes, GRAPHS.items()):
        for key in ("copying", "rotate"):
            name, colour, runs = MODELS[key]
            # a log axis has no zero, and a thin bin says little
            kept = [b for b in best(results, graph, runs)["by_degree"]["lower"] if b["edges"] >= min_edges and b["low"] > 0]
            ax.plot([np.sqrt(b["low"] * max(b["high"] - 1, b["low"])) for b in kept], [b["mrr"] for b in kept], color=colour, linewidth=2, marker="o", markersize=3.5, label=name)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 8, 64, 512, 4096], ["1", "8", "64", "512", "4k"])
        ax.set_xlim(0.9, 12000)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Edges of the less connected node", fontsize=9, color=MUTED)
        _title(ax, title)
        _style(ax)
    axes[0].set_ylabel("MRR", fontsize=9, color=MUTED)
    axes[2].legend(frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(0.5, 1.1), ncol=2, columnspacing=1.4)
    _save(fig, out)


def figure_layers(results: dict[str, dict], out: Path) -> None:
    """The same learned vectors with and without three layers of message passing, on every graph."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    names = list(GRAPHS)
    for y, graph in enumerate(reversed(names)):
        without, with_layers = (results[graph]["scores"][run]["mrr"] for run in ("free_L0", "free_L3"))
        ax.plot([without, with_layers], [y, y], color="#e6e6e6", linewidth=3, zorder=1)
        ax.scatter([without], [y], s=95, facecolor="white", edgecolor=BLUE, linewidth=2, zorder=3, label="No message passing" if y == 0 else None)
        ax.scatter([with_layers], [y], s=95, color=BLUE, zorder=4, label="Three layers" if y == 0 else None)
        ax.annotate(f"{with_layers - without:+.3f}".replace("-", "−"), (max(without, with_layers), y), xytext=(10, 0), textcoords="offset points", fontsize=9, color=INK, va="center")
    ax.set_yticks(range(len(names)), [GRAPHS[g] for g in reversed(names)], fontsize=10, color=INK)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlim(0.1, 0.36)
    ax.set_xlabel("MRR, all hidden edges", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    _style(ax, "x")
    _save(fig, out)


def figure_rules(valid: dict, test: dict, out: Path) -> None:
    """ROBOKOP test edges, all and those with no near-copy: copying, DistMult, counted rules, and DistMult with rules added.

    How rules are scored and how much weight they get beside DistMult is
    whatever did best on validation.
    """
    import matplotlib.pyplot as plt

    counted = [key for key in valid if key.startswith("counting/")]
    alone = max((key for key in counted if "+" not in key), key=lambda key: valid[key]["mrr"])
    added = max((key for key in counted if "+" in key), key=lambda key: valid[key]["mrr"])

    rows = [(name, colour, test[key]["mrr"], test[key]["no_twin"]) for name, colour, key in
            (("Copying (no model)", INK, "lookup"), ("DistMult", GREEN, "distmult"), ("Rules", PURPLE, alone), ("DistMult + rules", ORANGE, added))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 2.9), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, at, title in ((axes[0], 2, "All hidden edges"), (axes[1], 3, "Edges without a near-copy")):
        ax.barh(y, [row[at] for row in rows], height=0.6, color=[row[1] for row in rows])
        for where, row in zip(y, rows):
            ax.annotate(f"{row[at]:.2f}", (row[at], where), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
        ax.set_xlim(0, 0.45)
        ax.set_xlabel("MRR, ROBOKOP test edges", fontsize=9, color=MUTED)
        _title(ax, title)
        _style(ax, "x")
    axes[0].set_yticks(y, [row[0] for row in rows], fontsize=9.5, color=INK)
    _save(fig, out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Draw the figures for docs/findings.md from the stored results")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")  # files only; no window

    def read(*parts: str) -> dict:
        return json.loads(args.data_dir.joinpath(*parts).read_text())

    results = {graph: read("clean_models", "primekg_reversed.json" if graph == "primekg" else f"{graph}.json") for graph in GRAPHS}
    valid, test = (read("distmult_rules_clean", "robokop", f"scores_{split}.json")["scores"] for split in ("valid", "test"))
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    out = lambda name: args.figures_dir / f"findings-{name}.png"
    figure_graphs(results, out("graphs"))
    figure_models(results, out("models"))
    figure_curves(results, out("curves"))
    figure_degree(results, out("degree"))
    figure_layers(results, out("layers"))
    figure_rules(valid, test, out("rules"))
    print(f"wrote 6 figures to {args.figures_dir}", flush=True)


if __name__ == "__main__":
    main()
