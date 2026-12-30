"""Figures and tables for docs/pilot/graph-surgery.md, from the result files of the two experiments.

Nothing is computed here beyond reading those files. The page's sentences are
written by hand around the figures and the tables this writes
(``graph-surgery-tables.md``, beside the result files); the figures go to
``docs/pilot/figures/graph-surgery-*.png``.

The result files, all in one directory:

  - ``clones.json``                 ``cleangat.graph_surgery_report clones``: FB15k-237 with clones added
  - ``thin_<thinning>.json``        ``cleangat.graph_lookalikes`` on ROBOKOP with a thinning's nodes left out, no ranks
  - ``robokop_<thinning>.json``     the same with the GAT's and the lookup's ranks on the thinned graph's edges
  - ``excluded.json``               how many nodes each thinning leaves out
  - ``twin_attention.json``         ``cleangat.twin_attention`` on the trained ROBOKOP GAT
"""

import json
from pathlib import Path

import numpy as np

from cleangat.synthesis import BLUE, GREEN, GREY, INK, MUTED, ORANGE, PURPLE, _save, _style, _title, midpoints

LIGHT_BLUE = "#a9c8f0"
MIN_BIN_EDGES = 50
KINDS = {"all": "Clones that copy held-out edges (twins)", "train": "Clones that copy training edges only (bystanders)"}
THINNINGS = {
    "families_080": "One node per family at 0.8",
    "families_050": "One node per family at 0.5",
    "greedy_050": "No two nodes at 0.5 or more",
    "greedy_030": "No two nodes at 0.3 or more",
    "greedy_020": "No two nodes at 0.2 or more",
}
PREDICTORS = {  # key in a thinned result: name, colour, line style, marker fill
    "gat_text_thinned": ("GAT with text, trained on the thinned graph", BLUE, "-"),
    "gat_text_full": ("GAT with text, trained on the whole graph", BLUE, ":"),
    "gat_random_thinned": ("GAT with random vectors, trained on the thinned graph", PURPLE, "-"),
    "gat_random_full": ("GAT with random vectors, trained on the whole graph", PURPLE, ":"),
    "lookup_thinned": ("Lookup, look-alikes from the thinned graph", ORANGE, "-"),
    "lookup_full": ("Lookup, look-alikes from the whole graph", ORANGE, ":"),
}
ATTENTION_PATHS = {"uniform, two steps": ("Every neighbour weighted equally", GREY), "attention, layers 2 and 1": ("Attention, layers 2 and 1", LIGHT_BLUE),
                   "attention, layers 3 and 2": ("Attention, layers 3 and 2", BLUE)}


def doses(clones: dict, kind: str) -> list[tuple[str, dict]]:
    """The unchanged graph and then the variants of one kind, in order of the share of nodes cloned."""
    variants = clones["variants"]
    rows = [(name, v) for name, v in variants.items() if v["copy"] == kind]
    return [(clones["original"], variants[clones["original"]])] + sorted(rows, key=lambda item: item[1]["share"])


def second_seeds(clones: dict) -> list[dict]:
    return [v for name, v in clones["variants"].items() if v["copy"] is None and name != clones["original"]]


def _percent(ax, axis: str = "y") -> None:
    import matplotlib.pyplot as plt

    getattr(ax, f"{axis}axis").set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))


def figure_clone_gap(clones: dict, out: Path) -> None:
    """GAT and lookup MRR against the share of nodes cloned: every validation edge (top) and the edges with no twin in that variant (bottom)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharey="row", sharex=True)
    for column, (kind, title) in enumerate(KINDS.items()):
        rows = doses(clones, kind)
        x = np.arange(len(rows))
        for row, (group, what) in enumerate((("all", "Every validation edge"), ("no_twin", "Edges with no twin in that variant"))):
            ax = axes[row, column]
            gat = np.array([v["groups"][group]["gat"] for _, v in rows])
            lookup = np.array([v["groups"][group]["lookup"] for _, v in rows])
            ax.fill_between(x, lookup, gat, color=BLUE, alpha=0.08)
            ax.plot(x, gat, "o-", color=BLUE, linewidth=2, label="GAT")
            ax.plot(x, lookup, "o-", color=ORANGE, linewidth=2, label="Similarity lookup")
            for other in second_seeds(clones):
                ax.plot([0], [other["groups"][group]["gat"]], "o", markerfacecolor="white", color=BLUE, label="GAT, second seed")
            for i in x:
                ax.annotate(f"{gat[i] - lookup[i]:+.2f}", (i, max(gat[i], lookup[i]) + 0.025), ha="center", fontsize=9, color=INK)
            ax.set_ylim(0, 0.9)
            _style(ax)
            _title(ax, f"{title}\n{what}" if row == 0 else what)
            if row == 1:
                ax.set_xticks(x, [f"{v['share']:.0%}\n{v['twin_share']:.0%} with a twin" for _, v in rows], fontsize=8.5)
                ax.set_xlabel("Share of nodes cloned, and share of validation edges with a twin", fontsize=9, color=MUTED)
        axes[0, column].legend(frameon=False, fontsize=9, loc="upper left")
    for ax in axes[:, 0]:
        ax.set_ylabel("MRR", fontsize=9, color=MUTED)
    _save(fig, out)


def _distribution(ax, shares: np.ndarray, median: float, twin: float, no_stand_in: float, title: str) -> None:
    middle = np.arange(0.05, 1, 0.1)
    ax.bar(middle, shares, width=0.086, color=[BLUE if m >= 0.5 else LIGHT_BLUE for m in middle])
    ax.axvline(median, color=INK, linewidth=1.2, linestyle="--")
    ax.set_xticks(np.arange(0, 1.01, 0.25), ["0", "", "0.5", "", "1"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.9)
    ax.set_title(f"{title}\nmedian {median:.2f}, twin {twin:.0%}, none {no_stand_in:.1%}", fontsize=9, color=INK, loc="left")
    _style(ax)


def _held_out(result: dict) -> tuple[np.ndarray, float, float, float]:
    held = result["held_out"]
    return np.array([b["edges"] for b in held["by_overlap"]]) / held["sampled"], held["median_overlap"], held["with_twin"], held["with_no_stand_in"]


def figure_distributions(clones: dict, thinned: dict[str, dict], originals: dict[str, dict], out: Path) -> None:
    """Best stand-in overlap of the validation edges of every variant, beside the two unchanged graphs.

    ``thinned`` maps a thinning to its ``graph_lookalikes`` result and
    ``originals`` holds the same for ``fb15k237`` and ``robokop``.
    """
    import matplotlib.pyplot as plt

    rows = []
    for kind, title in KINDS.items():
        cells = [(f"{'FB15k-237' if v['copy'] is None else format(v['share'], '.0%') + ' cloned'}",
                  (np.array(v["overlap_shares"]), v["median_overlap"], v["twin_share"], v["no_stand_in"])) for _, v in doses(clones, kind)]
        rows.append(("FB15k-237 with twins" if kind == "all" else "FB15k-237 with bystanders", cells + [("ROBOKOP", _held_out(originals["robokop"]))]))
    cells = [("ROBOKOP", _held_out(originals["robokop"]))] + [(THINNINGS[name], _held_out(result)) for name, result in thinned.items()]
    rows.append(("ROBOKOP thinned", cells + [("FB15k-237", _held_out(originals["fb15k237"]))]))
    width = max(len(cells) for _, cells in rows)
    fig, axes = plt.subplots(len(rows), width, figsize=(2.7 * width, 3.0 * len(rows)), sharey=True, squeeze=False)
    for axis_row, (label, cells) in zip(axes, rows):
        for ax, (title, values) in zip(axis_row, cells):
            _distribution(ax, *values, title)
        for ax in axis_row[len(cells):]:
            ax.set_visible(False)
        axis_row[0].set_ylabel(f"{label}\nshare of validation edges", fontsize=9, color=INK)
        _percent(axis_row[0])
    for ax in axes[-1]:
        ax.set_xlabel("Best stand-in overlap", fontsize=9, color=MUTED)
    _save(fig, out)


def _shades(count: int) -> list:
    import matplotlib.pyplot as plt

    return [plt.cm.viridis(v) for v in np.linspace(0.0, 0.88, count)]


def _curve(bins: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    kept = [b for b in bins if b["edges"] >= MIN_BIN_EDGES]
    return midpoints(kept), np.array([b[key] for b in kept])


def figure_clone_curves(clones: dict, kind: str, out: Path) -> None:
    """GAT, lookup and their difference by best stand-in overlap in each variant of one kind, one line per dose."""
    import matplotlib.pyplot as plt

    rows = doses(clones, kind)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, (key, title) in zip(axes, (("gat", "GAT"), ("lookup", "Similarity lookup"), ("gap", "GAT minus lookup"))):
        for (_, v), colour in zip(rows, _shades(len(rows))):
            ax.plot(*_curve(v["by_overlap"], key), "o-", color=colour, linewidth=1.8, markersize=4, label=f"{v['share']:.0%} of nodes cloned")
        if key == "gap":
            ax.axhline(0, color=INK, linewidth=0.8)
        else:
            ax.set_ylim(0, 1)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Best stand-in overlap in that variant", fontsize=9, color=MUTED)
        _title(ax, title)
        _style(ax)
    axes[0].set_ylabel("MRR", fontsize=9, color=MUTED)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    _save(fig, out)


def figure_untouched(clones: dict, out: Path) -> None:
    """The GAT on edges no clone gave a stand-in, placed by their overlap in the original graph: one panel per kind, one line per dose."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, (kind, title) in zip(axes, KINDS.items()):
        rows = doses(clones, kind)
        for (_, v), colour in zip(rows, _shades(len(rows))):
            x, y = _curve(v["not_gained_by_original_overlap"], "gat")
            ax.plot(x, y, "o-", color=colour, linewidth=1.8, markersize=4, label=f"{v['share']:.0%} cloned ({v['groups']['not_gained']['edges']:,} edges)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Best stand-in overlap in the original graph", fontsize=9, color=MUTED)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        _title(ax, title)
        _style(ax)
    axes[0].set_ylabel("GAT MRR on edges no clone gave a stand-in", fontsize=9, color=MUTED)
    _save(fig, out)


def thinned_rows(thinned: dict[str, dict], whole: dict) -> list[dict]:
    """One row per comparison of a GAT with a lookup on the same edges: the whole graph first, then each thinning, whole-graph and thinned versions."""
    scores = whole["scores"]
    rows = [{"graph": "Whole graph", "edges": scores["gat_residual"]["ranked_edges"], "what": "GAT with text", "gat": scores["gat_residual"]["mrr"], "lookup": scores["similarity"]["mrr"]}]
    if "gat_residual_random" in scores:
        rows.append({"graph": "Whole graph", "edges": scores["gat_residual_random"]["ranked_edges"], "what": "GAT with random vectors",
                     "gat": scores["gat_residual_random"]["mrr"], "lookup": scores["similarity"]["mrr"]})
    for name, result in thinned.items():
        for features, label in (("text", "GAT with text"), ("random", "GAT with random vectors")):
            for source, phrase in (("full", "both from the whole graph"), ("thinned", "both from the thinned graph")):
                if f"gat_{features}_{source}" not in result["scores"]:
                    continue
                gat, lookup = result["scores"][f"gat_{features}_{source}"], result["scores"][f"lookup_{source}"]
                rows.append({"graph": THINNINGS[name], "edges": gat["ranked_edges"], "what": f"{label}, {phrase}", "gat": gat["mrr"], "lookup": lookup["mrr"],
                             "gat_no_twin": gat["mrr_without_twin"], "lookup_no_twin": lookup["mrr_without_twin"]})
    for row in rows:
        row["gap"] = row["gat"] - row["lookup"]
    return rows


def figure_thinned_gap(rows: list[dict], out: Path) -> None:
    """One line per row of ``thinned_rows``: the lookup's MRR and the GAT's, joined, with the difference written beside."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.5, 0.5 * len(rows) + 1.6))
    y = np.arange(len(rows))[::-1]
    for at, row in zip(y, rows):
        ax.plot([row["lookup"], row["gat"]], [at, at], color=GREY, linewidth=2, zorder=1)
        ax.scatter([row["lookup"]], [at], color=ORANGE, s=60, zorder=2, label="Similarity lookup" if at == y[0] else None)
        ax.scatter([row["gat"]], [at], color=BLUE, s=60, zorder=2, label="GAT" if at == y[0] else None)
        ax.annotate(f"{row['gap']:+.3f}", (max(row["gat"], row["lookup"]) + 0.012, at), va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [f"{row['graph']}: {row['what']}\n{row['edges']:,} edges" for row in rows], fontsize=8.5)
    ax.set_xlim(0, max(max(row["gat"], row["lookup"]) for row in rows) + 0.09)
    ax.set_xlabel("Validation MRR (the number is GAT minus lookup)", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax, grid="x")
    _save(fig, out)


def figure_thinned_curves(thinned: dict[str, dict], out: Path) -> None:
    """One panel per thinning: every predictor's MRR by best stand-in overlap in the thinned graph."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(thinned), figsize=(6.2 * len(thinned), 4.8), sharey=True, squeeze=False)
    for ax, (name, result) in zip(axes[0], thinned.items()):
        for key, (label, colour, dash) in PREDICTORS.items():
            if key in result["scores"]:
                bins = [b for b in result["scores"][key]["by_overlap"] if b["edges"] >= MIN_BIN_EDGES]
                ax.plot(midpoints(bins), [b["mrr"] for b in bins], "o", linestyle=dash, color=colour, linewidth=1.8, markersize=4, label=label)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Best stand-in overlap in the thinned graph", fontsize=9, color=MUTED)
        _title(ax, THINNINGS[name])
        _style(ax)
    axes[0, 0].set_ylabel("MRR", fontsize=9, color=MUTED)
    # the legend goes on the panel that shows the most predictors, so none is left unnamed
    fullest = max(axes[0], key=lambda ax: len(ax.get_lines()))
    fullest.legend(frameon=False, fontsize=8, loc="upper left")
    _save(fig, out)


def figure_attention(attention: dict, out: Path) -> None:
    """Share of what a node hears from two steps away that comes from its own twins, by how many twins it has."""
    import matplotlib.pyplot as plt

    rows = [row for row in attention["by_twins"] if row["nodes"]]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    width = 0.8 / len(ATTENTION_PATHS)
    for i, (path, (label, colour)) in enumerate(ATTENTION_PATHS.items()):
        values = [row[path]["twins"] for row in rows]
        bars = ax.bar(np.arange(len(rows)) + (i - (len(ATTENTION_PATHS) - 1) / 2) * width, values, width=width * 0.92, color=colour, label=label)
        for bar, value in zip(bars, values):
            ax.annotate(f"{value:.0%}", (bar.get_x() + bar.get_width() / 2, value + 0.01), ha="center", fontsize=8, color=INK)
    ax.set_xticks(np.arange(len(rows)), [f"{row['label']}\n{row['nodes']:,} nodes" for row in rows], fontsize=8.5)
    ax.set_ylabel("Share of two-step weight that lands on the node's twins", fontsize=9, color=MUTED)
    ax.set_ylim(0, 1)
    _percent(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax)
    _save(fig, out)


def clone_table(clones: dict) -> list[str]:
    lines = ["| Graph | Nodes cloned | Training edges | Nodes with a look-alike | Validation edges with a twin | Median best stand-in overlap | Best epoch of | GAT | Lookup | GAT minus lookup |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    shown = [(clones["original"], clones["variants"][clones["original"]])] + [(n, v) for n, v in clones["variants"].items() if v["copy"] is None and n != clones["original"]]
    for kind in KINDS:
        shown += doses(clones, kind)[1:]
    for i, (name, v) in enumerate(shown):
        kind = "Unchanged" + ("" if i == 0 else ", second seed") if v["copy"] is None else {"all": "Twins", "train": "Bystanders"}[v["copy"]]
        group, log = v["groups"]["all"], v["training"]
        lines.append(f"| {kind} | {v['share']:.0%} | {v['train_edges']:,} | {v['nodes_with_twin']:.0%} | {v['twin_share']:.1%} | {v['median_overlap']:.2f} | "
                     f"{log['best_epoch']} of {log['epochs']} | {group['gat']:.3f} | {group['lookup']:.3f} | {group['gap']:+.3f} ± {group['gap_se']:.3f} |")
    return lines


def clone_group_table(clones: dict, groups: tuple[str, ...] = ("no_twin", "twin", "not_gained", "gained")) -> list[str]:
    names = {"no_twin": "No twin in the variant", "twin": "A twin in the variant", "not_gained": "No clone gave a stand-in", "gained": "A clone gave a stand-in"}
    lines = ["| Graph | Nodes cloned | " + " | ".join(f"{names[g]}: edges | GAT | lookup" for g in groups) + " |", "|---|---|" + "---|---|---|" * len(groups)]
    shown = [(clones["original"], clones["variants"][clones["original"]])]
    for kind in KINDS:
        shown += doses(clones, kind)[1:]
    for name, v in shown:
        kind = "Unchanged" if v["copy"] is None else {"all": "Twins", "train": "Bystanders"}[v["copy"]]
        cells = []
        for g in groups:
            row = v["groups"][g]
            cells.append(f"{row['edges']:,} | {row['gat']:.3f} | {row['lookup']:.3f}" if row["edges"] else "0 | | ")
        lines.append(f"| {kind} | {v['share']:.0%} | " + " | ".join(cells) + " |")
    return lines


def candidate_table(candidates: dict[str, dict], excluded: dict[str, int], originals: dict[str, dict]) -> list[str]:
    lines = ["| Graph | Nodes left out | Training edges | Validation edges | With a twin | Median best stand-in overlap | With no stand-in |", "|---|---|---|---|---|---|---|"]
    listed = [("ROBOKOP, whole", None, originals["robokop"])] + [(f"ROBOKOP, {THINNINGS[name][0].lower()}{THINNINGS[name][1:]}", excluded.get(name), result) for name, result in candidates.items()]
    for label, left_out, result in listed + [("FB15k-237", None, originals["fb15k237"])]:
        held = result["held_out"]
        lines.append(f"| {label} | {'' if left_out is None else format(left_out, ',')} | {result['edges']['train']:,} | {result['edges']['valid']:,} | {held['with_twin']:.1%} | "
                     f"{held['median_overlap']:.2f} | {held['with_no_stand_in']:.1%} |")
    return lines


def thinned_table(rows: list[dict]) -> list[str]:
    lines = ["| Graph | Validation edges | Compared | GAT | Lookup | GAT minus lookup | GAT, edges with no twin | Lookup, edges with no twin |", "|---|---|---|---|---|---|---|---|"]
    for row in rows:
        no_twin = f"{row['gat_no_twin']:.3f} | {row['lookup_no_twin']:.3f}" if "gat_no_twin" in row else " | "
        lines.append(f"| {row['graph']} | {row['edges']:,} | {row['what']} | {row['gat']:.3f} | {row['lookup']:.3f} | {row['gap']:+.3f} | {no_twin} |")
    return lines


def attention_table(attention: dict) -> list[str]:
    paths = attention["paths"]
    lines = ["| Nodes | Sampled | Median degree | " + " | ".join(f"{p}: twins / self" for p in paths) + " | Overlap-weighted, uniform two steps | Overlap-weighted, attention layers 3 and 2 |",
             "|---|---|---|" + "---|" * (len(paths) + 2)]
    for row in attention["by_twins"]:
        if row["nodes"]:
            cells = " | ".join(f"{row[p]['twins']:.1%} / {row[p]['self']:.1%}" for p in paths)
            lines.append(f"| {row['label']} | {row['nodes']:,} | {row['median_degree']:.0f} | {cells} | {row['uniform, two steps']['overlap_weighted']:.3f} | "
                         f"{row['attention, layers 3 and 2']['overlap_weighted']:.3f} |")
    return lines


def write_page(results_dir: Path, other_graphs: Path, docs_dir: Path) -> None:
    """Draw every figure whose result files are there and write the tables beside the results."""
    figures = docs_dir / "pilot" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    load = lambda path: json.loads(path.read_text())
    originals = {graph: load(other_graphs / f"{graph}.json") for graph in ("robokop", "fb15k237")}
    candidates = {name: load(results_dir / f"thin_{name}.json") for name in THINNINGS if (results_dir / f"thin_{name}.json").exists()}
    thinned = {name: load(results_dir / f"robokop_{name}.json") for name in THINNINGS if (results_dir / f"robokop_{name}.json").exists()}
    tables = []
    if (results_dir / "clones.json").exists():
        clones = load(results_dir / "clones.json")
        figure_clone_gap(clones, figures / "graph-surgery-clone-gap.png")
        for kind in KINDS:
            figure_clone_curves(clones, kind, figures / f"graph-surgery-clone-curves-{kind}.png")
        figure_untouched(clones, figures / "graph-surgery-clone-untouched.png")
        figure_distributions(clones, candidates, originals, figures / "graph-surgery-distributions.png")
        tables += ["## Clones", "", *clone_table(clones), "", *clone_group_table(clones), ""]
    excluded = load(results_dir / "excluded.json") if (results_dir / "excluded.json").exists() else {}
    tables += ["## Thinning candidates", "", *candidate_table(candidates, excluded, originals), ""]
    if thinned:
        rows = thinned_rows(thinned, originals["robokop"])
        figure_thinned_gap(rows, figures / "graph-surgery-thinned-gap.png")
        figure_thinned_curves(thinned, figures / "graph-surgery-thinned-curves.png")
        tables += ["## Thinned", "", *thinned_table(rows), ""]
    if (results_dir / "twin_attention.json").exists():
        attention = load(results_dir / "twin_attention.json")
        figure_attention(attention, figures / "graph-surgery-attention.png")
        tables += ["## Attention", "", *attention_table(attention), ""]
    (results_dir / "graph-surgery-tables.md").write_text("\n".join(tables) + "\n")
