"""The figures for docs/why-the-gat-falls-short.md, drawn from the result files of its two investigations.

Nothing is computed here beyond reading those files. All are under ``data/``:

  - ``graph_surgery/clones.json``          FB15k-237 with cloned nodes: the GAT and the lookup on the same edges, per variant
  - ``graph_surgery/fb15k237_*.json``, ``robokop_*.json``   ``cleangat.graph_lookalikes`` on each changed graph
  - ``distmult/lookalikes_<graph>.json``   ``cleangat.graph_lookalikes`` over every model's validation ranks
  - ``distmult/runs.json``                 each run's settings, training log and score on every validation edge
  - ``distmult/train_fit/train_ranks_<model>.json``   ``cleangat.evaluate`` on 100,000 edges each model was trained on
  - ``other_graphs/models/<graph>.json``   the unchanged graphs, for their overlap distributions

The two investigations live on their own branches, with the code that made these files.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.synthesis import BLUE, GREEN, INK, MUTED, ORANGE, PURPLE, _save, _style, _title, midpoints

PALE = {BLUE: "#a9c8f0", ORANGE: "#fac3a5"}
DOSES = (("fb15k237_seed0", 0), ("fb15k237_{kind}_010", 10), ("fb15k237_{kind}_025", 25), ("fb15k237_{kind}_050", 50), ("fb15k237_{kind}_100", 100))
KINDS = {"all": "Twins: clones also copy held-out edges", "train": "Bystanders: clones copy training edges only"}
THINNINGS = {"families_050": "One node per family at 0.5", "greedy_030": "No two nodes at 0.3 or more"}
# ROBOKOP models in the order the document builds them up: key in the scores, what it is, colour
LADDER = (
    ("similarity", "Similarity lookup (no model)", INK),
    ("gat", "GAT: text, MLP scorer", BLUE),
    ("gat_distmult", "GAT: text, product scorer", BLUE),
    ("gat_node_vectors_and_text", "GAT: text + free vectors (large start), MLP scorer", BLUE),
    ("gat_vectors_xavier_text_distmult", "GAT: text + free vectors (small start), product scorer", BLUE),
    ("vectors_xavier_text_L0_distmult", "The same with the GAT layers removed", ORANGE),
    ("distmult", "DistMult: free vectors only, no layers", ORANGE),
)
FITS = {"distmult": ("DistMult", ORANGE), "vectors_xavier_text_L0_distmult": ("Free vectors + text, no layers", ORANGE), "mlp": ("Free vectors, MLP scorer (rate 0.01)", ORANGE),
        "rotate": ("RotatE", ORANGE), "gat": ("GAT", BLUE)}


def variants(kind: str) -> list[tuple[str, int]]:
    """The cloned graphs of one kind in order of dose, starting with the unchanged graph: (name, percent of nodes cloned)."""
    return [(name.format(kind=kind), dose) for name, dose in DOSES]


def _bins(rows: list[dict], key: str, min_edges: int = 50) -> tuple[np.ndarray, list[float]]:
    kept = [row for row in rows if row["edges"] >= min_edges]
    return midpoints(kept), [row[key] for row in kept]


def _overlap_axis(ax, label: str = "Best stand-in overlap") -> None:
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_xlim(0, 1)
    ax.set_xlabel(label, fontsize=9, color=MUTED)


def figure_distributions(graphs: list[tuple[str, dict]], out: Path) -> None:
    """One panel per graph: the share of validation edges in each tenth of best stand-in overlap. ``graphs`` pairs a title with ``held_out``."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(graphs), figsize=(3.5 * len(graphs), 3.7), sharey=True)
    for ax, (title, held_out) in zip(axes, graphs):
        bins = held_out["by_overlap"]
        shares = np.array([b["edges"] for b in bins]) / held_out["sampled"]
        ax.bar(midpoints(bins), shares, width=0.086, color=[BLUE if b["low"] >= 0.5 - 1e-9 else PALE[BLUE] for b in bins])
        ax.annotate(f"median {held_out['median_overlap']:.2f}\ntwin {held_out['with_twin']:.1%}", (0.97, 0.96), xycoords="axes fraction", fontsize=8.5, color=INK, ha="right", va="top")
        _overlap_axis(ax)
        ax.set_ylim(0, 0.48)
        _title(ax, title)
        _style(ax)
    axes[0].set_ylabel("Share of validation edges", fontsize=9, color=MUTED)
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    _save(fig, out)


def figure_clones(clones: dict, out: Path) -> None:
    """GAT and lookup MRR against the share of nodes cloned, one panel per kind of clone, with the gap written above each pair."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    for ax, (kind, title) in zip(axes, KINDS.items()):
        names = variants(kind)
        rows = [clones["variants"][name] for name, _ in names]
        x = np.arange(len(rows))
        for key, label, colour in (("gat", "GAT", BLUE), ("lookup", "Similarity lookup", INK)):
            ax.plot(x, [row["groups"]["all"][key] for row in rows], color=colour, linewidth=2, marker="o", markersize=7, label=label)
        for i, row in enumerate(rows):
            top = max(row["groups"]["all"]["gat"], row["groups"]["all"]["lookup"])
            ax.annotate(f"{row['groups']['all']['gap']:+.2f}".replace("-", "−"), (i, top), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK)
        ax.set_xticks(x, [f"{dose}%\n{row['twin_share']:.0%}" for (_, dose), row in zip(names, rows)])
        ax.set_xlabel("Nodes cloned (top) and validation edges with a twin (bottom)", fontsize=9, color=MUTED)
        ax.set_ylim(0, 0.85)
        _title(ax, title)
        _style(ax)
    axes[0].set_ylabel("MRR, the original 17,535 validation edges", fontsize=9, color=MUTED)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    _save(fig, out)


def figure_bystanders(clones: dict, out: Path) -> None:
    """The GAT against overlap in the original graph, one line per dose of bystanders, with the lookup on the unchanged graph."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    shades = ["#0d3a75", "#257de0", "#5f9fe8", "#93bff0", "#c2dbf7"]
    for (name, dose), shade in zip(variants("train"), shades):
        x, y = _bins(clones["variants"][name]["not_gained_by_original_overlap"], "gat")
        ax.plot(x, y, color=shade, linewidth=2, marker="o", markersize=4, label="GAT, unchanged graph" if dose == 0 else f"GAT, {dose}% of nodes cloned")
    x, y = _bins(clones["variants"]["fb15k237_seed0"]["not_gained_by_original_overlap"], "lookup")
    ax.plot(x, y, color=INK, linewidth=2, linestyle="--", marker="o", markersize=4, label="Similarity lookup, unchanged graph")
    _overlap_axis(ax, "Best stand-in overlap in the original graph")
    ax.set_ylim(0, 1)
    ax.set_ylabel("MRR, the original 17,535 validation edges", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax)
    _save(fig, out)


def figure_thinned(thinned: dict[str, dict], out: Path) -> None:
    """The lookup and the two GATs before and after each thinning, on the thinned graph's edges."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(thinned), figsize=(12.5, 4.2), sharey=True)
    lines = (("lookup", "Similarity lookup", INK), ("gat_text", "GAT with text", BLUE), ("gat_random", "GAT with fixed random vectors", PURPLE))
    for ax, (name, result) in zip(axes, thinned.items()):
        placed = []
        for key, label, colour in lines:
            values = [result["scores"][f"{key}_{graph}"]["mrr"] for graph in ("full", "thinned")]
            ax.plot([0, 1], values, color=colour, linewidth=2, marker="o", markersize=7, label=label)
            placed.append(values)
        for side, ha, dx in ((0, "right", -9), (1, "left", 9)):
            for values in placed:
                ax.annotate(f"{values[side]:.3f}", (side, values[side]), xytext=(dx, 0), textcoords="offset points", ha=ha, va="center", fontsize=9, color=INK)
        ax.set_xticks([0, 1], ["Learned from the\nwhole graph", "Learned from the\nthinned graph"])
        ax.set_xlim(-0.35, 1.35)
        ax.set_ylim(0, 0.26)
        _title(ax, f"{THINNINGS[name]} ({result['edges']['valid']:,} edges)")
        _style(ax)
    axes[0].set_ylabel("MRR, the thinned graph's validation edges", fontsize=9, color=MUTED)
    axes[1].legend(frameon=False, fontsize=9, loc="upper right")
    _save(fig, out)


def figure_ladder(scores: dict, out: Path) -> None:
    """ROBOKOP models from the GAT to DistMult: every validation edge, and the edges with no stand-in."""
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True, width_ratios=(3, 2))
    y = np.arange(len(LADDER))[::-1]
    for ax, key, title in ((left, "mrr", "Every validation edge"), (right, "mrr_no_stand_in", "Edges with no stand-in")):
        values = [scores[model][key] for model, _, _ in LADDER]
        ax.barh(y, values, height=0.62, color=[colour for _, _, colour in LADDER])
        for at, value in zip(y, values):
            ax.annotate(f"{value:.3f}", (value, at), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
        ax.set_xlim(0, 0.75)
        ax.set_xlabel("Validation MRR, ROBOKOP", fontsize=9, color=MUTED)
        _title(ax, title)
        _style(ax, "x")
    left.set_yticks(y, [name for _, name, _ in LADDER], fontsize=9.5, color=INK)
    _save(fig, out)


def figure_start(runs: dict, out: Path) -> None:
    """Free vectors only, no layers, ROBOKOP: start by scorer, one panel per learning rate."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True)
    cells = {
        "0.001": {"Product (DistMult)": ("here/robokop/distmult_normal", "models/distmult_lr0.001"), "MLP": ("models/mlp_lr0.001", "here/robokop/mlp_xavier_lr0.001")},
        "0.01": {"Product (DistMult)": (None, "models/distmult_lr0.01"), "MLP": ("models/mlp_lr0.01", "here/robokop/mlp_xavier_lr0.01")},
    }
    for ax, (rate, lines) in zip(axes, cells.items()):
        for (scorer, names), colour in zip(lines.items(), (ORANGE, GREEN)):
            points = [(at, runs[name]["ranked"]["mrr"]) for at, name in enumerate(names) if name]
            ax.plot(*zip(*points), color=colour, linewidth=2, marker="o", markersize=7, label=scorer)
            for at, value in points:
                above = scorer.startswith("Product")
                ax.annotate(f"{value:.3f}", (at, value), xytext=(0, 9 if above else -15), textcoords="offset points", ha="center", fontsize=9, color=INK)
        ax.set_xticks([0, 1], ["Large start", "Small start"])
        ax.set_xlim(-0.35, 1.35)
        ax.set_ylim(0, 0.65)
        _title(ax, f"Learning rate {rate}")
        _style(ax)
    axes[0].set_ylabel("Validation MRR, ROBOKOP", fontsize=9, color=MUTED)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    axes[1].annotate("product, large start: not run", (0.03, 0.04), xycoords="axes fraction", fontsize=8.5, color=MUTED)
    _save(fig, out)


def figure_layers(by_graph: list[tuple[str, dict, str, str]], out: Path) -> None:
    """The same model with and without three GAT layers, against overlap. ``by_graph``: title, scores, key without layers, key with."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(by_graph), figsize=(12.5, 4.4), sharey=True)
    for ax, (title, scores, without, with_layers) in zip(axes, by_graph):
        for key, label, colour in ((without, "No layers", ORANGE), (with_layers, "Three GAT layers", BLUE)):
            x, y = _bins(scores[key]["by_overlap"], "mrr")
            ax.plot(x, y, color=colour, linewidth=2, marker="o", markersize=4, label=f"{label}: {scores[key]['mrr']:.3f} overall")
        _overlap_axis(ax)
        ax.set_ylim(0, 1.02)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        _title(ax, title)
        _style(ax)
    axes[0].set_ylabel("Validation MRR", fontsize=9, color=MUTED)
    _save(fig, out)


def figure_own_lookup(scores: dict, out: Path) -> None:
    """Each model beside a lookup that finds look-alikes with that model's vectors, against overlap."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
    for ax, (model, name, colour) in zip(axes, (("gat", "GAT", BLUE), ("distmult", "DistMult", ORANGE))):
        for key, label, shade, dash in ((model, f"{name} itself", colour, "-"), (f"lookup_{model}", f"Lookup using {name} vectors", PALE[colour], "-"),
                                        ("similarity", "Lookup using overlap", INK, "--")):
            x, y = _bins(scores[key]["by_overlap"], "mrr")
            ax.plot(x, y, color=shade, linestyle=dash, linewidth=2, marker="o", markersize=4, label=f"{label}: {scores[key]['mrr']:.3f} overall")
        _overlap_axis(ax)
        ax.set_ylim(0, 1.02)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        _title(ax, name)
        _style(ax)
    axes[0].set_ylabel("Validation MRR, ROBOKOP", fontsize=9, color=MUTED)
    _save(fig, out)


def figure_fit(train: dict[str, float], valid: dict[str, float], out: Path) -> None:
    """MRR on edges each ROBOKOP model was trained on, beside its MRR on validation edges."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 3.6))
    names = sorted(FITS, key=lambda key: train[key])
    for y, key in enumerate(names):
        colour = FITS[key][1]
        ax.plot([valid[key], train[key]], [y, y], color=PALE[colour], linewidth=3, zorder=1)
        ax.scatter([valid[key]], [y], s=80, color=colour, zorder=3, label="Validation edges" if y == 0 else None)
        ax.scatter([train[key]], [y], s=80, facecolor="white", edgecolor=colour, linewidth=2, zorder=3, label="Edges it was trained on" if y == 0 else None)
        ax.annotate(f"{valid[key]:.2f}", (valid[key], y), xytext=(-9, 0), textcoords="offset points", ha="right", va="center", fontsize=9, color=INK)
        ax.annotate(f"{train[key]:.2f}", (train[key], y), xytext=(9, 0), textcoords="offset points", ha="left", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(names)), [FITS[key][0] for key in names], fontsize=9.5, color=INK)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlim(0.25, 0.9)
    ax.set_xlabel("MRR, ROBOKOP", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax, "x")
    _save(fig, out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Draw the figures for docs/why-the-gat-falls-short.md from the stored results")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")  # files only; no window

    def read(*parts: str) -> dict:
        return json.loads(args.data_dir.joinpath(*parts).read_text())

    clones, runs = read("graph_surgery", "clones.json"), read("distmult", "runs.json")
    robokop, fb15k = (read("distmult", f"lookalikes_{graph}.json")["scores"] for graph in ("robokop", "fb15k237"))
    thinned = {name: read("graph_surgery", f"robokop_{name}.json") for name in THINNINGS}
    whole = {graph: read("other_graphs", "models", f"{graph}.json")["held_out"] for graph in ("fb15k237", "robokop")}
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    out = lambda name: args.figures_dir / f"followup-{name}.png"
    figure_distributions([("FB15k-237, unchanged", whole["fb15k237"]), ("FB15k-237, 25% cloned as twins", read("graph_surgery", "fb15k237_all_025.json")["held_out"]),
                          ("ROBOKOP, whole", whole["robokop"]), ("ROBOKOP, one per family at 0.5", thinned["families_050"]["held_out"]),
                          ("ROBOKOP, none at 0.3 or more", thinned["greedy_030"]["held_out"])], out("distributions"))
    figure_clones(clones, out("clones"))
    figure_bystanders(clones, out("bystanders"))
    figure_thinned(thinned, out("thinned"))
    figure_ladder(robokop, out("ladder"))
    figure_start(runs, out("start"))
    figure_layers([("ROBOKOP: free vectors + text", robokop, "vectors_xavier_text_L0_distmult", "gat_vectors_xavier_text_distmult"),
                   ("FB15k-237: free vectors", fb15k, "vectors_xavier_L0_distmult", "vectors_xavier_L3_distmult")], out("layers"))
    figure_own_lookup(robokop, out("own-lookup"))
    figure_fit({key: read("distmult", "train_fit", f"train_ranks_{key}.json")["mrr"] for key in FITS}, {key: robokop[key]["mrr"] for key in FITS}, out("fit"))
    print(f"wrote 9 figures to {args.figures_dir}", flush=True)


if __name__ == "__main__":
    main()
