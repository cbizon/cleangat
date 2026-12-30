"""The figures for docs/what-we-learned.md, drawn from the result files the separate analyses wrote.

Nothing is computed here beyond reading those files: each figure puts results
that were reported on different pages onto shared axes. The files, all under
``data/``:

  - ``similarity/robokop-valid/comparison.json``  the similarity baseline against the GAT
  - ``other_models/test.json``, ``valid.json``    eight models on the same edges and candidates
  - ``other_models/lookup_valid.json``            the similarity lookup on the models' validation sample
  - ``other_graphs/<graph>/lookalikes.json``      the look-alike analysis of each graph
  - ``other_graphs/models/<graph>.json``          the lookup, the GAT, DistMult and RotatE on each graph's same sampled edges
  - ``other_graphs/primekg/reversed_primekg.json``  the same for PrimeKG, ranked without the candidates that keeping an undirected edge once leaves in
  - ``no_twins_thinnings.json``                   the GAT retrained with look-alikes thinned out
  - ``lipids.json``                               how many look-alikes each family of ROBOKOP nodes has
"""

import argparse
import json
from pathlib import Path

import numpy as np

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREEN, PURPLE, PINK, GREY = "#257de0", "#f47230", "#00b894", "#7b4fd6", "#c2185b", "#8a8a8a"

# name, colour, line style: message-passing models in blue, free vectors in orange, everything else grey or green
MODELS = {
    "distmult": ("DistMult", ORANGE, "-"),
    "mlp": ("Free vectors + scorer", ORANGE, "--"),
    "rotate": ("RotatE", ORANGE, ":"),
    "residual_layernorm": ("GAT, residual + LayerNorm", BLUE, "-"),
    "rgcn": ("R-GCN, residual + LayerNorm", BLUE, "--"),
    "plain": ("GAT, plain", BLUE, ":"),
    "features_mlp": ("Text and categories + scorer", GREY, "-"),
    "node2vec_mlp": ("node2vec + scorer", GREEN, "-"),
}
GRAPHS = {  # file, row in the scores, name, colour
    "robokop": ("robokop", "gat_residual", "ROBOKOP", BLUE),
    "robokop_random": ("robokop", "gat_residual_random", "ROBOKOP, no text", PURPLE),
    "hetionet": ("hetionet", "gat_residual", "Hetionet", GREEN),
    "ogbl_biokg": ("ogbl_biokg", "gat_residual", "ogbl-biokg", ORANGE),
    "primekg": ("primekg", "gat_residual", "PrimeKG", PINK),
    "fb15k237": ("fb15k237", "gat_residual", "FB15k-237", GREY),
}


def _style(ax, grid: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _title(ax, text: str) -> None:
    ax.set_title(text, fontsize=10.5, color=INK, loc="left")


def _save(fig, out: Path, legend_from=None) -> None:
    """Write the figure. ``legend_from`` is an axis whose legend goes in one row above all the panels, clear of the lines."""
    import matplotlib.pyplot as plt

    if legend_from is None:
        fig.tight_layout()
    else:
        handles, labels = legend_from.get_legend_handles_labels()
        top = 1 - 0.35 / fig.get_figheight()
        fig.tight_layout(rect=(0, 0, 1, top))
        fig.legend(handles, labels, frameon=False, fontsize=10, loc="lower center", bbox_to_anchor=(0.5, top), ncol=len(handles))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def midpoints(curve: list[dict]) -> np.ndarray:
    return np.array([(b["low"] + b["high"]) / 2 for b in curve])


def figure_similarity(comparison: dict, out: Path) -> None:
    """The baseline's MRR as the threshold moves, and the baseline against the GAT by how close an edge's best look-alike is."""
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.2))
    grid = [str(t) if t else "any" for t in comparison["grid"]]
    variants = [("sum_squared", "Look-alikes weighted by closeness, squared", BLUE, "-"), ("sum", "Weighted by closeness", BLUE, "--"),
                ("count", "Number of look-alikes", GREY, "-"), ("any", "Any look-alike (the rule as stated)", ORANGE, "-")]
    for key, name, colour, dash in variants:
        left.plot(range(len(grid)), [row[key]["mrr"]["edge"] for row in comparison["sweep"]], color=colour, linestyle=dash, linewidth=2, label=name)
    gat = comparison["gat"]["mrr"]["edge"]
    left.axhline(gat, color=INK, linewidth=1.2)
    left.annotate(f"GAT, {gat:.2f}", (len(grid) - 1, gat), xytext=(0, -4), textcoords="offset points", fontsize=9, color=INK, va="top", ha="right")
    left.set_xticks(range(len(grid)), grid, fontsize=8)
    left.set_xlabel("X: the least overlap a node needs to count as a look-alike", fontsize=9, color=MUTED)
    left.set_ylabel("MRR, validation edges", fontsize=9, color=MUTED)
    left.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    _title(left, "A similarity lookup matches the GAT, once look-alikes are weighted")
    _style(left)

    curve = comparison["curve"]
    labels = [b["label"].replace(" to ", "–") for b in curve]
    right.plot(range(len(curve)), [b["gat"] for b in curve], color=INK, marker="o", linewidth=2, label="GAT")
    right.plot(range(len(curve)), [b["baseline"] for b in curve], color=BLUE, marker="o", linewidth=2, label="Similarity lookup")
    right.set_xticks(range(len(curve)), labels, fontsize=8, rotation=30)
    right.set_xlabel("Overlap of the edge's closest look-alike that has the same edge", fontsize=9, color=MUTED)
    right.legend(frameon=False, fontsize=9, loc="upper center")
    right.annotate("no look-alike has the edge:\nonly the GAT can answer", (0, curve[0]["gat"]), xytext=(0.6, 0.78), fontsize=8.5, color=MUTED,
                   arrowprops={"arrowstyle": "-", "color": MUTED})
    _title(right, "Only the GAT answers where nothing can be copied")
    _style(right)
    _save(fig, out)


def figure_model_curves(models: dict, lookup: dict, out: Path) -> None:
    """Every model's MRR, and the similarity lookup's, against best stand-in overlap, on the same sampled edges."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for key, (name, colour, dash) in MODELS.items():
        curve = models["models"][key]["curve"]
        ax.plot(midpoints(curve), [b["mrr"] for b in curve], color=colour, linestyle=dash, linewidth=2, label=name)
    curve = lookup["curve"]
    ax.plot(midpoints(curve), [b["mrr"] for b in curve], color=INK, linestyle="-", linewidth=2.6, label="Similarity lookup (no model)")
    ax.set_xlabel("Best stand-in overlap of the edge", fontsize=9, color=MUTED)
    ax.set_ylabel(f"MRR, {'validation' if models['split'] == 'valid' else models['split']} edges", fontsize=9, color=MUTED)
    ax.set_xticks(np.arange(0, 1.01, 0.1))
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _title(ax, "Eight models and the similarity lookup all score better the closer the stand-in")
    _style(ax)
    _save(fig, out)


def figure_model_bars(models: dict, out: Path) -> None:
    """Each model's MRR on all edges and on edges without a twin."""
    import matplotlib.pyplot as plt

    order = sorted(MODELS, key=lambda k: models["models"][k]["all"]["edge"]["mrr"])
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for y, key in enumerate(order):
        name, colour, _ = MODELS[key]
        every = models["models"][key]["all"]["edge"]["mrr"]
        without = models["models"][key]["groups"]["no_twin"]["edge"]["mrr"]
        ax.plot([without, every], [y, y], color=GRID, linewidth=3, zorder=1)
        ax.scatter([every], [y], s=90, color=colour, zorder=3, edgecolor="white", linewidth=1)
        ax.scatter([without], [y], s=90, facecolor="white", edgecolor=colour, linewidth=2, zorder=3)
        ax.annotate(f"{every:.2f}", (every, y), xytext=(7, 0), textcoords="offset points", fontsize=9, color=INK, va="center")
        ax.annotate(f"{without:.2f}", (without, y), xytext=(-7, 0), textcoords="offset points", fontsize=9, color=MUTED, va="center", ha="right")
    ax.set_yticks(range(len(order)), [MODELS[k][0] for k in order], fontsize=9.5, color=INK)
    ax.set_xlabel("MRR, test edges.  Filled: every edge.  Hollow: edges with no twin in training.", fontsize=9, color=MUTED)
    ax.set_xlim(0, 0.62)
    _title(ax, "Models that learn a free vector per node beat the ones that build it from text and neighbours")
    _style(ax, "x")
    _save(fig, out)


def figure_relations(models: dict, out: Path, model: str = "residual_layernorm") -> None:
    """A relation's MRR against its share of held-out edges with a twin, and against its size."""
    import matplotlib.pyplot as plt

    relations = models["relations"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    score = np.array([r["mrr"][model] for r in relations])
    colours = [ORANGE if r["lipid"] else BLUE for r in relations]
    correlation = models["models"][model]["correlation"]
    for ax, values, label, log, key in ((left, [r["twin_share"] for r in relations], "Share of the relation's held-out edges with a twin in training", False, "twins"),
                                        (right, [r["train_edges"] for r in relations], "Training edges of the relation (log scale)", True, "size")):
        ax.scatter(values, score, s=44, color=colours, alpha=0.85, edgecolor="white", linewidth=0.8, zorder=3)
        if log:
            ax.set_xscale("log")
        ax.set_xlabel(label, fontsize=9, color=MUTED)
        ax.annotate(f"rank correlation {correlation[key]:.2f}", (0.03, 0.93), xycoords="axes fraction", fontsize=10, color=INK)
        for r, x, y in zip(relations, values, score):
            if r["name"] in ("regulates", "subclass_of", "affects:abundance", "expressed_in"):
                ax.annotate(r["name"], (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8.5, color=MUTED)
        _style(ax, "both")
    left.set_ylabel(f"MRR of the relation ({MODELS[model][0]})", fontsize=9, color=MUTED)
    _title(left, "A relation is predicted well when its held-out edges have twins")
    _title(right, "and not because it is large.  Orange: the lipid relations.")
    _save(fig, out)


def figure_graphs(graphs: dict[str, dict], out: Path) -> None:
    """Per graph: MRR with and without a look-alike, and MRR against the closest look-alike's overlap."""
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    names = list(GRAPHS)
    for y, key in enumerate(reversed(names)):
        file, row, name, colour = GRAPHS[key]
        scores, share = graphs[file]["scores"][row], graphs[file]["held_out"]["with_twin"]
        without, with_twin = scores["mrr_without_twin"], scores["mrr_with_twin"]
        left.plot([without, with_twin], [y, y], color=GRID, linewidth=3, zorder=1)
        left.scatter([with_twin], [y], s=90, color=colour, zorder=3, edgecolor="white", linewidth=1)
        left.scatter([without], [y], s=90, facecolor="white", edgecolor=colour, linewidth=2, zorder=3)
        left.annotate(f"{share:.0%} of held-out edges have a look-alike", (0.42, y), xytext=(0, 11), textcoords="offset points", fontsize=8.5, color=MUTED, ha="center")
        curve = scores["by_overlap"]
        right.plot(midpoints(curve), [b["mrr"] for b in curve], color=colour, linewidth=2, marker="o", markersize=4, label=name)
    left.set_yticks(range(len(names)), [GRAPHS[k][2] for k in reversed(names)], fontsize=9.5, color=INK)
    left.set_ylim(-0.6, len(names) - 0.3)
    left.set_xlim(0, 0.85)
    left.set_xlabel("GAT MRR.  Filled: edges with a look-alike.  Hollow: edges without.", fontsize=9, color=MUTED)
    _title(left, "The gap is there in every graph; how many edges fall on each side is not")
    _style(left, "x")
    right.set_xlabel("Overlap of the edge's closest look-alike", fontsize=9, color=MUTED)
    right.set_ylabel("GAT MRR, validation edges", fontsize=9, color=MUTED)
    right.set_xticks(np.arange(0, 1.01, 0.1))
    right.legend(frameon=False, fontsize=9, loc="upper left")
    _title(right, "The curve rises in every graph, though not always to the end")
    _style(right)
    _save(fig, out)


METHODS = {  # key in a graph's scores, name, colour, line style
    "distmult": ("DistMult", ORANGE, "-"),
    "rotate": ("RotatE", ORANGE, ":"),
    "gat_residual": ("GAT, residual + LayerNorm", BLUE, "-"),
    "similarity": ("Similarity lookup (no model)", INK, "-"),
}
GRAPH_NAMES = {"robokop": "ROBOKOP", "hetionet": "Hetionet", "ogbl_biokg": "ogbl-biokg", "primekg": "PrimeKG", "fb15k237": "FB15k-237"}
PANEL_WIDTH = 3.1  # inches per graph in the figures with one panel per graph


def figure_graph_models(by_graph: dict[str, dict], primekg_reversed: dict, out: Path) -> None:
    """Per graph: the lookup and three models, on every validation edge; PrimeKG also without the candidates its folded edges leave in."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.8))
    rows = []
    for graph, title in GRAPH_NAMES.items():
        rows.append((title, by_graph[graph]["scores"]))
        if graph == "primekg":
            rows.append(("PrimeKG, true edges stored\nthe other way removed", primekg_reversed["scores"]))
    rows.reverse()
    for y, (_, scores) in enumerate(rows):
        values = [scores[key]["mrr"] for key in METHODS]
        ax.plot([min(values), max(values)], [y, y], color=GRID, linewidth=3, zorder=1)
        for key, (name, colour, dash) in METHODS.items():
            hollow = dash == ":"
            ax.scatter([scores[key]["mrr"]], [y], s=110, zorder=3, linewidth=2, edgecolor=colour if hollow else "white",
                       facecolor="white" if hollow else colour, marker="s" if key == "similarity" else "o", label=name if y == 0 else None)
    ax.set_yticks(range(len(rows)), [title for title, _ in rows], fontsize=10, color=INK)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0, 0.72)
    ax.set_xlabel("MRR, validation edges", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=4, columnspacing=1.2, handletextpad=0.3)
    _title(ax, "DistMult beats the similarity lookup on every graph; the GAT clearly does only on FB15k-237")
    _style(ax, "x")
    _save(fig, out)


def figure_graph_lookup(by_graph: dict[str, dict], out: Path, min_edges: int = 50) -> None:
    """One panel per graph: the lookup and three models against best stand-in overlap. Thin bins are left off."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(GRAPH_NAMES), figsize=(PANEL_WIDTH * len(GRAPH_NAMES), 4.4), sharey=True)
    for ax, (graph, title) in zip(axes, GRAPH_NAMES.items()):
        scores = by_graph[graph]["scores"]
        for key, (name, colour, dash) in METHODS.items():
            kept = [b for b in scores[key]["by_overlap"] if b["edges"] >= min_edges]
            ax.plot(midpoints(kept), [b["mrr"] for b in kept], color=colour, linestyle=dash, linewidth=2.4 if key == "similarity" else 2, marker="o", markersize=3, label=name)
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.set_xlim(0, 1)
        ax.set_xlabel("Best stand-in overlap", fontsize=9, color=MUTED)
        _title(ax, title)
        _style(ax)
    axes[0].set_ylabel("MRR, validation edges", fontsize=9, color=MUTED)
    _save(fig, out, legend_from=axes[0])


def figure_overlap_distribution(by_graph: dict[str, dict], out: Path) -> None:
    """One panel per graph: the share of sampled validation edges in each tenth of best stand-in overlap. Twins (0.5 and up) are darker."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(GRAPH_NAMES), figsize=(PANEL_WIDTH * len(GRAPH_NAMES), 3.9), sharey=True)
    for ax, (graph, title) in zip(axes, GRAPH_NAMES.items()):
        held_out = by_graph[graph]["held_out"]
        bins = held_out["by_overlap"]
        shares = np.array([b["edges"] for b in bins]) / held_out["sampled"]
        ax.bar(midpoints(bins), shares, width=0.086, color=[BLUE if b["low"] >= 0.5 - 1e-9 else "#a9c8f0" for b in bins])
        ax.plot([held_out["median_overlap"]] * 2, [0, 0.4], color=INK, linewidth=1.2, linestyle="--")
        ax.annotate(f"median {held_out['median_overlap']:.2f}\ntwin {held_out['with_twin']:.0%}\nno stand-in {held_out['with_no_stand_in']:.1%}",
                    (0.97, 0.96), xycoords="axes fraction", fontsize=8.5, color=INK, ha="right", va="top")
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 0.5)  # room for the note above the tallest bar
        ax.set_xlabel("Best stand-in overlap", fontsize=9, color=MUTED)
        _title(ax, title)
        _style(ax)
    axes[0].set_ylabel("Share of sampled validation edges", fontsize=9, color=MUTED)
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    _save(fig, out)


def _degree_axis(ax) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 64, 256, 1024, 4096], ["1", "4", "16", "64", "256", "1k", "4k"])
    ax.set_xlim(0.9, 12000)
    ax.set_xlabel("Degree of the edge's less connected node", fontsize=9, color=MUTED)


def _degree_bins(rows: list[dict], min_edges: int) -> tuple[list[dict], np.ndarray]:
    """The bins with enough edges and a positive degree (a log axis has no zero), and where to draw each: the middle of the bin on a log scale."""
    kept = [row for row in rows if row["edges"] >= min_edges and row["low"] > 0]
    return kept, np.array([np.sqrt(row["low"] * max(row["high"] - 1, row["low"])) for row in kept])


def figure_degree_overlap(by_graph: dict[str, dict], out: Path, min_edges: int = 50) -> None:
    """One panel per graph: best stand-in overlap against degree, as the median and the middle half of the edges in each degree bin."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(GRAPH_NAMES), figsize=(PANEL_WIDTH * len(GRAPH_NAMES), 3.9), sharey=True)
    for ax, (graph, title) in zip(axes, GRAPH_NAMES.items()):
        held_out = by_graph[graph]["held_out"]
        rows, x = _degree_bins(held_out["by_degree"]["lower"], min_edges)
        ax.fill_between(x, [r["q25_overlap"] for r in rows], [r["q75_overlap"] for r in rows], color="#c9dcf5", linewidth=0, label="Middle half of edges")
        ax.plot(x, [r["median_overlap"] for r in rows], color=BLUE, linewidth=2, marker="o", markersize=3, label="Median")
        ax.annotate(f"rank correlation {held_out['correlation_overlap_with_degree']['lower']:+.2f}", (0.97, 0.96), xycoords="axes fraction", fontsize=8.5, color=INK,
                    ha="right", va="top")
        ax.set_ylim(0, 1)
        _degree_axis(ax)
        _title(ax, title)
        _style(ax)
    axes[0].set_ylabel("Best stand-in overlap", fontsize=9, color=MUTED)
    _save(fig, out, legend_from=axes[0])


def figure_graph_degree(by_graph: dict[str, dict], out: Path, min_edges: int = 50) -> None:
    """MRR against degree, one column per graph: every edge (top), then only edges with no twin (bottom), where overlap is low throughout."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, len(GRAPH_NAMES), figsize=(PANEL_WIDTH * len(GRAPH_NAMES), 7.4), sharey=True, sharex=True)
    for column, (graph, title) in enumerate(GRAPH_NAMES.items()):
        scores = by_graph[graph]["scores"]
        for ax, value, count in ((axes[0, column], "mrr", lambda r: r["edges"]), (axes[1, column], "mrr_without_twin", lambda r: r["edges"] - r["edges_with_twin"])):
            for key, (name, colour, dash) in METHODS.items():
                rows, x = _degree_bins(scores[key]["by_degree"]["lower"], 1)
                keep = [i for i, r in enumerate(rows) if count(r) >= min_edges]
                ax.plot(x[keep], [rows[i][value] for i in keep], color=colour, linestyle=dash, linewidth=2.4 if key == "similarity" else 2, marker="o", markersize=3, label=name)
            _style(ax)
        _title(axes[0, column], title)
        _degree_axis(axes[1, column])
        axes[0, column].set_xlim(0.9, 12000)
    axes[0, 0].set_ylabel("MRR, every sampled validation edge", fontsize=9, color=MUTED)
    axes[1, 0].set_ylabel("MRR, edges with no twin", fontsize=9, color=MUTED)
    _save(fig, out, legend_from=axes[0, 0])


def figure_redundancy(graphs: dict[str, dict], lipids: dict, out: Path) -> None:
    """How many look-alikes nodes have: by graph, and by family of node within ROBOKOP."""
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    shades = ["#eeeeee", "#c9dcf5", "#8fb8ee", "#4d8fe3", "#124a9c"]
    files = [("fb15k237", "FB15k-237"), ("hetionet", "Hetionet"), ("primekg", "PrimeKG"), ("ogbl_biokg", "ogbl-biokg"), ("robokop", "ROBOKOP")]
    for y, (file, name) in enumerate(files):
        start = 0.0
        for band, shade in zip(graphs[file]["node_structure"]["twin_counts"]["bands"], shades):
            left.barh(y, band["share"], left=start, color=shade, edgecolor="white", linewidth=1.5, label=band["label"] if y == 0 else None)
            if band["share"] > 0.07:
                left.annotate(f"{band['share']:.0%}", (start + band["share"] / 2, y), fontsize=8.5, ha="center", va="center",
                              color="white" if shade in shades[3:] else INK)
            start += band["share"]
    left.set_yticks(range(len(files)), [name for _, name in files], fontsize=9.5, color=INK)
    left.set_xlim(0, 1)
    left.set_xlabel("Share of the graph's nodes", fontsize=9, color=MUTED)
    left.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=5, handlelength=1, columnspacing=1)
    _title(left, "ROBOKOP has by far the most nodes with a thousand look-alikes")
    _style(left, "x")

    families = sorted(((row["family"], row["median_twins"]) for row in lipids["redundancy"] if row["family"] != "Everything else"), key=lambda f: f[1])
    families = [f for f in families if f[1] > 0][-8:] + [f for f in families if f[1] == 0][:3]
    families.sort(key=lambda f: f[1])
    for y, (name, twins) in enumerate(families):
        right.barh(y, max(twins, 0.5), color=ORANGE if name.startswith("Lipid") else BLUE, edgecolor="white")
        right.annotate(f"{twins:,.0f}", (max(twins, 0.5), y), xytext=(5, 0), textcoords="offset points", fontsize=8.5, color=INK, va="center")
    right.set_xscale("log")
    right.set_xlim(0.5, 200000)
    right.set_yticks(range(len(families)), [name for name, _ in families], fontsize=8.5, color=INK)
    right.set_xlabel("Median number of look-alikes of a node in the family (log scale)", fontsize=9, color=MUTED)
    _title(right, "In ROBOKOP it is the lipid families (orange)")
    _style(right, "x")
    _save(fig, out)


def figure_thinning(thinnings: dict, out: Path) -> None:
    """The GAT trained on all nodes and with look-alikes thinned out, by how close an edge's look-alike was in the full graph."""
    import matplotlib.pyplot as plt

    names = {"first": ("Trained on everything", INK, "-"), "no_twins": ("Look-alikes thinned at 80% overlap", BLUE, "-"),
             "no_twins_050": ("Look-alikes thinned at 50% overlap", ORANGE, "-")}
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for key, (name, colour, dash) in names.items():
        curve = [b for b in thinnings["by_full_overlap"][key] if b["edges"] >= 200]
        ax.plot(midpoints(curve), [b["mrr"] for b in curve], color=colour, linestyle=dash, linewidth=2, marker="o", markersize=4,
                label=f"{name}: {thinnings['all'][key]:.3f} overall")
    ax.set_xlabel("Overlap of the edge's closest look-alike in the full graph", fontsize=9, color=MUTED)
    ax.set_ylabel("MRR on the edges all three can be ranked on", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _title(ax, "Taking the look-alikes out of training does not help the rest")
    _style(ax)
    _save(fig, out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Draw the figures for docs/what-we-learned.md from the stored results")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")  # files only; no window

    def read(*parts: str) -> dict:
        return json.loads(args.data_dir.joinpath(*parts).read_text())

    comparison, models = read("similarity", "robokop-valid", "comparison.json"), read("other_models", "test.json")
    graphs = {file: read("other_graphs", file, "lookalikes.json") for file in {row[0] for row in GRAPHS.values()}}
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    figure_similarity(comparison, args.figures_dir / "learned-similarity.png")
    figure_model_curves(read("other_models", "valid.json"), read("other_models", "lookup_valid.json"), args.figures_dir / "learned-model-curves.png")
    figure_model_bars(models, args.figures_dir / "learned-model-bars.png")
    figure_relations(models, args.figures_dir / "learned-relations.png")
    figure_graphs(graphs, args.figures_dir / "learned-graphs.png")
    by_graph = {graph: read("other_graphs", "models", f"{graph}.json") for graph in GRAPH_NAMES}
    figure_graph_models(by_graph, read("other_graphs", "primekg", "reversed_primekg.json"), args.figures_dir / "learned-graph-models.png")
    figure_graph_lookup(by_graph, args.figures_dir / "learned-graph-lookup.png")
    figure_overlap_distribution(by_graph, args.figures_dir / "learned-overlap-distribution.png")
    figure_degree_overlap(by_graph, args.figures_dir / "learned-degree-overlap.png")
    figure_graph_degree(by_graph, args.figures_dir / "learned-graph-degree.png")
    figure_redundancy(graphs, read("lipids.json"), args.figures_dir / "learned-redundancy.png")
    figure_thinning(read("no_twins_thinnings.json"), args.figures_dir / "learned-thinning.png")
    print(f"wrote 12 figures to {args.figures_dir}", flush=True)


if __name__ == "__main__":
    main()
