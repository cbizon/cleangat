"""The figures of docs/pilot/ogbl-biokg.md, drawn from the files ``cleangat.biokg`` writes."""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.findings import GRAPHS
from cleangat.relation_scores import rank_correlation
from cleangat.synthesis import BLUE, GREY, INK, MUTED, ORANGE, PURPLE, _save, _style, _title

LIGHT = "#a9c8f0"
# wrong answers backed at least as strongly as the right one: none is what one hopes for, and the rest get darker with their number
BAND_COLOURS = (BLUE, "#d9d9d9", "#a6a6a6", "#6b6b6b")
BAND_NAMES = ("none", "1 to 4", "5 to 19", "20 or more")
FULL_OF_NEAR_COPIES = 0.9  # relations set beside function-function
BLOCK_NAMES = {"function-function": "function-function", "protein-function": "protein-function", "protein-protein": "protein-protein relations",
               "side effects": "side-effect relations", "the rest": "everything else"}


def singled_out(row: dict) -> float:
    """The share of questions with a near-copy at the kept end where no wrong answer is backed as strongly as the right one."""
    return row["wrong_backed_as_strongly"]["bands"][0]


def enough_near_copies(row: dict, least: int = 100) -> bool:
    return row["near_copy_share"] * row["edges"] >= least


def _dots(ax, rows: list[tuple[str, dict]], methods: tuple, limit: float) -> None:
    """One line a row, one mark a method: ``methods`` is (key, name, colour, marker, size)."""
    for y, (_, scores) in enumerate(reversed(rows)):
        values = [scores[m[0]] for m in methods]
        ax.plot([min(values), max(values)], [y, y], color="#e6e6e6", linewidth=3, zorder=1)
        for z, (key, name, colour, marker, size) in enumerate(methods):
            ax.scatter([scores[key]], [y], s=size, color=colour, marker=marker, edgecolor="white", linewidth=0.9, zorder=3 + z, label=name if y == 0 else None)
    ax.set_yticks(range(len(rows)), [name for name, _ in reversed(rows)], fontsize=9.5, color=INK)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    if max(scores[m[0]] for _, scores in rows for m in methods) > limit:
        raise ValueError(f"A score is beyond the end of the axis at {limit}")
    ax.set_xlim(0, limit)
    ax.set_xlabel("MRR", fontsize=9, color=MUTED)
    _style(ax, "x")


ROTATE = ("rotate", "RotatE", ORANGE, "o", 130)
COPYING = ("copying", "Copying", INK, "s", 48)
BOTH = ("both_near", "Copying from near-copies only, at both ends", BLUE, "D", 62)


def figure_ends(summary: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), sharey=True)
    for ax, key, title in zip(axes, ("mrr_near", "mrr"), ("Hidden edges with a near-copy", "All hidden edges")):
        _dots(ax, [(GRAPHS[g], summary[g]["all"][key]) for g in GRAPHS], (ROTATE, BOTH, COPYING), 0.85)
        _title(ax, title)
    _save(fig, out, legend_from=axes[0])


def figure_singled_out(summary: dict, out: Path) -> None:
    """How many wrong answers near-copies back as strongly as the right one: by graph, and by relation where nearly every edge has a near-copy."""
    import matplotlib.pyplot as plt

    graphs = sorted(((GRAPHS[g], summary[g]["all"]) for g in GRAPHS), key=lambda row: -singled_out(row[1]))
    relations = sorted(((f"{r['name']} ({GRAPHS[g]})", r) for g in GRAPHS for r in summary[g]["relations"] if r["near_copy_share"] >= FULL_OF_NEAR_COPIES and r["share"] >= 0.01),
                       key=lambda row: -singled_out(row[1]))
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.9), width_ratios=(1, 1.1))
    for ax, rows, title in ((axes[0], graphs, "Each graph"), (axes[1], relations, "Relations where at least 90% of edges have a near-copy")):
        y = np.arange(len(rows))[::-1]
        left = np.zeros(len(rows))
        for band, (colour, name) in enumerate(zip(BAND_COLOURS, BAND_NAMES)):
            width = np.array([row["wrong_backed_as_strongly"]["bands"][band] for _, row in rows])
            ax.barh(y, width, left=left, height=0.62, color=colour, edgecolor="white", linewidth=1.5, label=name)
            left += width
        for where, (_, row) in zip(y, rows):
            ax.annotate(f"{singled_out(row):.0%}", (0.01, where), va="center", fontsize=9, color="white", fontweight="bold")
        ax.set_yticks(y, [name for name, _ in rows], fontsize=9.5, color=INK)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_xlabel("Share of questions, by number of wrong answers backed as strongly", fontsize=9, color=MUTED)
        _title(ax, title)
        _style(ax, "x")
    _save(fig, out, legend_from=axes[0])


def figure_functions(summary: dict, cuts: dict, out: Path) -> None:
    """function-function: what each way of copying does for each kind of question, and what cutting the two-step paths does."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 3.9), width_ratios=(1.25, 1))
    by_end = summary["ogbl_biokg"]["blocks"]["function-function"]["by_kept_end"]
    ways = (("copying", "Copying", INK), ("near", "Near-copies only", GREY), ("answer", "Copying at the answer's end", LIGHT), ("both_near", "Near-copies only, both ends", BLUE), ("rotate", "RotatE", ORANGE))
    _bars(axes[0], [("Specific term kept,\ngeneral term asked for", by_end["less connected"]), ("General term kept,\nspecific term asked for", by_end["more connected"])], ways, 1.0)
    _title(axes[0], "All sampled function-function edges")
    graphs = (("functions", "Nothing cut", "#d9d9d9"), ("functions_others_cut", "Other edges cut", "#b39ddb"), ("functions_paths_cut", "Two-step paths cut", PURPLE))
    rotate = lambda graph: float(np.mean([v for key, v in cuts["graphs"][graph]["mrr"].items() if key.startswith("rotate_seed")]))
    groups = [("RotatE", {g: rotate(g) for g, *_ in graphs}), ("Near-copies only,\nboth ends", {g: cuts["graphs"][g]["mrr"]["both_near"] for g, *_ in graphs})]
    _bars(axes[1], groups, graphs, 1.0)
    _title(axes[1], f"{cuts['targets']:,} hidden edges, before and after cutting")
    for ax, columns in zip(axes, (3, 3)):
        ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=columns, columnspacing=1.2, handlelength=1.2)
        ax.set_ylabel("MRR", fontsize=9, color=MUTED)
    _save(fig, out)


def _bars(ax, groups: list[tuple[str, dict]], series: tuple, limit: float) -> None:
    """Grouped bars with their values on top: ``series`` is (key, name, colour)."""
    if max(scores[key] for _, scores in groups for key, *_ in series) > limit:
        raise ValueError(f"A score is beyond the end of the axis at {limit}")
    width = 0.82 / len(series)
    for i, (key, name, colour) in enumerate(series):
        x = np.arange(len(groups)) + (i - (len(series) - 1) / 2) * width
        heights = [scores[key] for _, scores in groups]
        ax.bar(x, heights, width=width * 0.94, color=colour, label=name)
        for where, height in zip(x, heights):
            ax.annotate(f"{height:.2f}", (where, height), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(groups)), [name for name, _ in groups], fontsize=9.5, color=INK)
    ax.set_ylim(0, limit)
    _style(ax)


def figure_linked(linked: dict, out: Path) -> None:
    """Side effects: the share of wrong answers ranked above the right one, by whether another side effect already links them to the kept drug."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    rows = [("RotatE", linked["scores"]["rotate"]), ("DistMult", linked["scores"]["distmult"]), ("Number of edges only", linked["scores"]["popular"])]
    for y, (_, scores) in enumerate(reversed(rows)):
        a, b = scores["not_linked"]["wrong_above"], scores["linked"]["wrong_above"]
        ax.plot([a, b], [y, y], color="#e6e6e6", linewidth=3, zorder=1)
        ax.scatter([a], [y], s=95, facecolor="white", edgecolor=ORANGE, linewidth=2, zorder=3, label="Not linked to the kept drug" if y == 0 else None)
        ax.scatter([b], [y], s=95, color=ORANGE, zorder=3, label="Linked to it by another side effect" if y == 0 else None)
        for value in (a, b):
            ax.annotate(f"{value:.0%}", (value, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.axvline(0.5, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
    ax.annotate("guessing", (0.5, len(rows) - 0.45), xytext=(4, 0), textcoords="offset points", fontsize=8.5, color=MUTED, va="top")
    ax.set_yticks(range(len(rows)), [name for name, _ in reversed(rows)], fontsize=10, color=INK)
    ax.set_ylim(-0.5, len(rows) - 0.4)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Share of wrong answers ranked above the right one", fontsize=9, color=MUTED)
    _style(ax, "x")
    _save(fig, out, legend_from=ax)


def figure_side_effects(variants: dict, out: Path) -> None:
    """The side-effect graphs with one thing changed in each, and every method's MRR on it beside guessing."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(13, 4))
    names = {"drugs": "As tested:\n37 relations, every relation\nof a pair hidden together", "drugs_by_edge": "37 relations, each\nhidden by itself", "drugs_merged": "One relation\nin place of 37",
             "drugs_merged_shuffled": "One relation, partners\nexchanged at random"}
    series = (("guessing", "Guessing", "#d9d9d9"), ("popular", "Number of edges only", GREY), ("copying", "Copying", INK), ("distmult", "DistMult", "#00b894"), ("rotate", "RotatE", ORANGE))
    _bars(ax, [(label, variants[key]["mrr"]) for key, label in names.items()], series, max(max(variants[key]["mrr"].values()) for key in names) * 1.15)
    ax.set_ylabel("MRR", fontsize=9, color=MUTED)
    _save(fig, out, legend_from=ax)


def figure_blocks(summary: dict, out: Path) -> None:
    """ogbl-biokg with each block of relations left out: the scores, and the degree pattern with and without the side effects."""
    import matplotlib.pyplot as plt

    biokg = summary["ogbl_biokg"]
    rows = [("Nothing left out", biokg["all"])] + [(f"Without {BLOCK_NAMES[name]}", block["without"]) for name, block in biokg["blocks"].items()]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.9), width_ratios=(1, 1, 1.05))
    for ax, key, title in zip(axes, ("mrr", "mrr_near"), ("All hidden edges", "Hidden edges with a near-copy")):
        _dots(ax, [(name, row[key]) for name, row in rows], (ROTATE, COPYING), 0.85)
        _title(ax, title)
    axes[1].set_yticklabels([])
    for pattern, colour, style, name in ((biokg["degree"], ORANGE, "-", "RotatE"), (biokg["blocks"]["side effects"]["degree_without"], ORANGE, (0, (2, 2)), "RotatE, without side effects")):
        kept = [b for b in pattern["rotate"]["by_degree"] if b["edges"] >= 50 and b["low"] > 0]
        axes[2].plot([np.sqrt(b["low"] * max(b["high"] - 1, b["low"])) for b in kept], [b["mrr"] for b in kept], color=colour, linestyle=style, linewidth=2, marker="o", markersize=4, label=name)
    axes[2].set_xscale("log", base=2)
    axes[2].set_xticks([1, 8, 64, 512, 4096], ["1", "8", "64", "512", "4k"])
    axes[2].set_ylim(0, 1)
    axes[2].set_xlabel("Edges of the less connected node", fontsize=9, color=MUTED)
    axes[2].set_ylabel("MRR", fontsize=9, color=MUTED)
    axes[2].legend(frameon=False, fontsize=8.5, loc="upper right")
    _title(axes[2], "RotatE by how well connected a node is")
    _style(axes[2])
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    _save(fig, out)


def figure_property(summary: dict, out: Path) -> None:
    """Every relation with enough near-copy edges: RotatE's score on them, against the share of edges with a near-copy and against how often near-copies single out the answer."""
    import matplotlib.pyplot as plt

    rows = [(g, r) for g in GRAPHS for r in summary[g]["relations"] if enough_near_copies(r)]
    score = np.array([r["mrr_near"]["rotate"] for _, r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    ours = np.array([g == "ogbl_biokg" for g, _ in rows])
    for ax, of, label in ((axes[0], lambda r: r["near_copy_share"], "Share of the relation's hidden edges with a near-copy"), (axes[1], singled_out, "Share of questions where near-copies single out the right answer")):
        x = np.array([of(r) for _, r in rows])
        ax.scatter(x[~ours], score[~ours], s=55, color=GREY, edgecolor="white", linewidth=0.8, label="Other four graphs")
        ax.scatter(x[ours], score[ours], s=65, color=BLUE, edgecolor="white", linewidth=0.8, label="ogbl-biokg")
        at = next(i for i, (_, r) in enumerate(rows) if r["name"] == "function-function")
        ax.annotate("function-function", (x[at], score[at]), xytext=(0, 9), textcoords="offset points", fontsize=8.5, color=INK, ha="center")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_xlabel(label, fontsize=9, color=MUTED)
        _title(ax, f"Rank correlation {rank_correlation(x, score):.2f}")
        _style(ax, "both")
    axes[0].set_ylabel("RotatE's MRR on edges with a near-copy", fontsize=9, color=MUTED)
    _save(fig, out, legend_from=axes[0])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Draw the figures of docs/pilot/ogbl-biokg.md")
    parser.add_argument("--data-dir", type=Path, default=Path("data/biokg"))
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/pilot/figures"))
    args = parser.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")  # files only; no window
    summary, linked, cuts, variants = (json.loads((args.data_dir / f"{name}.json").read_text()) for name in ("summary", "linked", "cuts", "variants"))
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    out = lambda name: args.figures_dir / f"biokg-{name}.png"
    figure_ends(summary, out("ends"))
    figure_singled_out(summary, out("singled-out"))
    figure_functions(summary, cuts, out("functions"))
    figure_linked(linked, out("linked"))
    figure_side_effects(variants, out("side-effects"))
    figure_blocks(summary, out("blocks"))
    figure_property(summary, out("property"))
    print(f"wrote 7 figures to {args.figures_dir}", flush=True)


if __name__ == "__main__":
    main()
