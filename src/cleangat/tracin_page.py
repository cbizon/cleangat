"""The figures of docs/pilot/distmult-tracin.md, drawn from the files ``cleangat.tracin_report`` writes.

Read from ``data/distmult_tracin/``: ``collected.json`` (every run's scores),
``fb_<filter>_<graph>.json`` and ``robokop_<filter>_plain.json`` (credit by
kind), ``ends_all_<dose>.json``, ``ends_scrambled_<dose>.json`` and
``robokop_twins.json``; and from ``data/graph_surgery/clones_none.json`` the
earlier DistMult runs on the cloned graphs.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.synthesis import BLUE, GREEN, INK, MUTED, ORANGE, PURPLE, _save, _style, _title

DOSES = ("010", "025", "050", "100")
PERCENT = [0, 10, 25, 50, 100]
RULES = (  # key, name, colour, line style
    ("plain", "nothing more ruled out", ORANGE, "-"),
    ("heldout", "clones' versions of held-out edges ruled out\n(a diagnostic: it uses the held-out edges)", BLUE, "-"),
    ("pairs", "a node never swapped for its clone", GREEN, "-"),
    ("copies", "clones' versions of training edges ruled out", PURPLE, "-"),
    ("scrambled", "clones that resemble nobody instead", MUTED, "--"),
)
# How the nine kinds are put together to be read. True and false edges of the same shape push hard in opposite directions, so their sum is what counts.
GROUPS = (
    ("edge itself, drawn as false", ("false_self",)),
    ("near-duplicate's version of it, drawn as false", ("false_close",)),
    ("near-duplicate's version of it, in training", ("true_close",)),
    ("other answers to the same question, true and false", ("true_far", "false_far")),
    ("other edges at its two nodes, true and false", ("true_end", "false_end")),
    ("edges sharing only the relation, true and false", ("true_rel", "false_rel")),
)
FILTERS = {"all": "Held-out edges shielded", "train": "Held-out edges not shielded"}


def rule_curves(collected: dict, surgery: dict, chosen: str) -> dict[str, list[float | None]]:
    """MRR on every validation edge at each share of nodes cloned, for each rule run under one filter."""
    score = lambda name: collected["rules"][name]["valid"]["mrr"]
    earlier = lambda graph: surgery["variants"][graph]["groups"]["all"]["gat"]
    start = earlier("fb15k237_seed0") if chosen == "all" else score("train_plain/seed0")
    curves = {"plain": [start] + [earlier(f"fb15k237_train_{d}") if chosen == "all" else score(f"train_plain/train_{d}") for d in DOSES],
              "scrambled": [start] + [score(f"{chosen}_plain/scrambled_{d}") for d in DOSES]}
    for rule in ("heldout", "pairs", "copies"):
        if f"{chosen}_{rule}/train_100" in collected["rules"]:
            curves[rule] = [start] + [score(f"{chosen}_{rule}/train_{d}") for d in DOSES]
    return curves


def figure_rules(collected: dict, surgery: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    lookup = surgery["variants"]["fb15k237_seed0"]["groups"]["all"]["lookup"]
    for ax, chosen in zip(axes, FILTERS):
        curves = rule_curves(collected, surgery, chosen)
        for rule, name, colour, dash in RULES:
            if rule in curves:
                ax.plot(PERCENT, curves[rule], color=colour, linestyle=dash, linewidth=2, marker="o", markersize=6, label=name)
        ax.axhline(lookup, color=INK, linewidth=1, linestyle=":")
        ax.annotate(f"similarity lookup {lookup:.2f}", (100, lookup), xytext=(0, 8), textcoords="offset points", fontsize=8.5, color=MUTED, ha="right")
        ax.annotate(f"{curves['plain'][0]:.3f}", (0, curves["plain"][0]), xytext=(4, 9), textcoords="offset points", fontsize=9, color=INK)
        ax.annotate(f"{curves['plain'][-1]:.3f}", (100, curves["plain"][-1]), xytext=(9, -3), textcoords="offset points", fontsize=9, color=INK, annotation_clip=False)
        ax.set_xticks(PERCENT)
        ax.set_xlim(-4, 110)
        ax.set_xlabel("Percent of nodes given a clone", fontsize=9, color=MUTED)
        ax.set_ylim(0, 0.68)
        _title(ax, FILTERS[chosen])
        _style(ax)
    axes[0].set_ylabel("MRR on the original validation edges", fontsize=9, color=MUTED)
    axes[0].legend(fontsize=8.5, frameon=False, loc="lower left", labelcolor=INK)
    _save(fig, out)


def figure_shield(collected: dict, surgery: dict, out: Path) -> None:
    """Three sets of absent edges, each ranked by a model that never saw them called false and by one that did."""
    import matplotlib.pyplot as plt

    rules = collected["rules"]
    rows = [("Validation edges", surgery["variants"]["fb15k237_seed0"]["groups"]["all"]["gat"], rules["train_plain/seed0"]["valid"]["mrr"]),
            ("Made-up edges,\nranked as if held out", rules["all_plain/decoys"]["valid"]["mrr"], rules["train_plain/decoys"]["valid"]["mrr"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, gridspec_kw={"width_ratios": [1, 1]})
    for i, (_, shielded, not_shielded) in enumerate(rows):
        for shift, value, colour, name in ((-0.19, shielded, ORANGE, "shielded from being drawn as false"), (0.19, not_shielded, BLUE, "not shielded")):
            axes[0].bar(i + shift, value, width=0.36, color=colour, label=name if i == 0 else None)
            axes[0].annotate(f"{value:.3f}", (i + shift, value), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, color=INK)
    axes[0].set_xticks(range(len(rows)), [r[0] for r in rows])
    _title(axes[0], "Shielding everything held out, or nothing")
    half = rules["train_valid/seed0"]
    for i, (value, colour) in enumerate(((half["valid"]["mrr"], ORANGE), (half["test"]["mrr"], BLUE))):
        axes[1].bar(i, value, width=0.36, color=colour)
        axes[1].annotate(f"{value:.3f}", (i, value), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, color=INK)
    axes[1].set_xticks([0, 1], ["Validation edges", "Test edges"])
    axes[1].set_xlim(-0.6, 1.6)
    _title(axes[1], "One model that shields validation edges only")
    axes[0].legend(fontsize=9, frameon=False, labelcolor=INK)
    axes[0].set_ylabel("MRR", fontsize=9, color=MUTED)
    axes[0].set_ylim(0, 0.68)
    for ax in axes:
        _style(ax)
    _save(fig, out)


def figure_ends(ends: dict[str, dict], out: Path) -> None:
    """How far held-out edges fall by how many of their ends have a clone; one panel per share of nodes cloned."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(ends), figsize=(4.2 * len(ends), 4.3), sharey=True)
    for ax, (dose, table) in zip(axes, ends.items()):
        for shift, key, colour, name in ((-0.27, "plain", ORANGE, "clones"), (0, "heldout", BLUE, "clones, their versions of held-out edges never drawn as false"),
                                         (0.27, "scrambled", MUTED, "added nodes that resemble nobody")):
            values = table["change"][key]
            ax.bar(np.arange(3) + shift, [v["mean"] for v in values], width=0.25, color=colour, label=name)
            ax.errorbar(np.arange(3) + shift, [v["mean"] for v in values], yerr=[2 * v["se"] for v in values], fmt="none", ecolor=INK, elinewidth=1)
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_xticks(range(3), [f"neither\n({table['edges'][0]:,} edges)", f"one\n({table['edges'][1]:,})", f"both\n({table['edges'][2]:,})"])
        ax.set_xlabel("Ends of the held-out edge that have a clone", fontsize=9, color=MUTED)
        _title(ax, f"{int(dose)}% of nodes cloned")
        _style(ax)
    axes[0].set_ylabel("Change in mean reciprocal rank", fontsize=9, color=MUTED)
    _save(fig, out, legend_from=axes[0])


def grouped(table: dict) -> list[float]:
    """Mean credit for each of ``GROUPS`` from a table by kind."""
    return [float(sum(np.sum(table[kind]) for kind in kinds)) for _, kinds in GROUPS]


def _group_bars(ax, series: list[tuple[str, list[float], str]]) -> None:
    height = 0.8 / len(series)
    for i, (name, values, colour) in enumerate(series):
        at = np.arange(len(GROUPS)) + (i - (len(series) - 1) / 2) * height
        ax.barh(at, values, height=height * 0.9, color=colour, label=name)
        for y, value in zip(at, values):
            ax.annotate(f"{value:+.1f}", (value, y), xytext=(4 if value >= 0 else -4, 0), textcoords="offset points", va="center", ha="left" if value >= 0 else "right", fontsize=8, color=INK)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_yticks(range(len(GROUPS)), [name for name, _ in GROUPS])
    ax.set_ylim(len(GROUPS) - 0.5, -0.5)  # not invert_yaxis: panels share the axis, and a second call would turn it back
    ax.margins(x=0.16)
    _style(ax, grid="x")


def figure_lead(splits: dict[str, dict], out: Path) -> None:
    """FB15k-237: what the lead of held-out edges over wrong answers is made of, unchanged and with clones, under each filter."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)
    for ax, chosen in zip(axes, FILTERS):
        _group_bars(ax, [(name, grouped(splits[f"fb_{chosen}_{graph}"]["groups"]["all"]["lead"]), colour)
                         for name, graph, colour in (("unchanged", "seed0", INK), ("25% of nodes cloned", "train_025", BLUE), ("every node cloned", "train_100", ORANGE))])
        ax.set_xlabel("Credit towards a held-out edge's lead over wrong answers", fontsize=9, color=MUTED)
        _title(ax, FILTERS[chosen])
    _save(fig, out, legend_from=axes[0])


def figure_robokop(twins: dict, collected: dict, lookup: dict, out: Path) -> None:
    """ROBOKOP: DistMult under four rules for false edges beside the lookup, on all edges and split by twin; and the validation curves."""
    import matplotlib.pyplot as plt

    models = (("all_plain", "shielded", ORANGE, "-"), ("all_pairs", "shielded, near-duplicates never swapped", ORANGE, "--"),
              ("train_plain", "not shielded", BLUE, "-"), ("train_pairs", "not shielded, near-duplicates never swapped", BLUE, "--"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.35, 1]})
    groups = (("all", "All edges"), ("twin", "With a twin"), ("no_twin", "Without a twin"))
    width = 0.16
    for i, (key, name, colour, dash) in enumerate((*models, ("lookup", "similarity lookup (no model)", INK, "-"))):
        values = [(lookup if key == "lookup" else twins["models"][key])[group] for group, _ in groups]
        at = np.arange(3) + (i - 2) * width
        axes[0].bar(at, values, width=width * 0.9, color=colour if dash == "-" else "white", edgecolor=colour, linewidth=1.5, hatch=None if dash == "-" else "///", label=name)
        for x, value in zip(at, values):
            axes[0].annotate(f"{value:.2f}", (x, value), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
        if key != "lookup":
            curve = np.array(collected["robokop"][f"robokop_{key}"]["curve"])
            axes[1].plot(curve[:, 0], curve[:, 1], color=colour, linestyle=dash, linewidth=2)
    axes[0].set_xticks(range(3), [name for _, name in groups])
    axes[0].set_ylabel("MRR on validation edges, best epoch", fontsize=9, color=MUTED)
    axes[0].set_ylim(0, 1.15)
    axes[0].legend(fontsize=8.5, frameon=False, labelcolor=INK, loc="upper right")
    _title(axes[0], "DistMult on ROBOKOP by which false edges are allowed")
    axes[1].set_xlabel("Epoch", fontsize=9, color=MUTED)
    axes[1].set_ylim(0, 0.6)
    _title(axes[1], "MRR on 20,000 validation edges during training")
    for ax in axes:
        _style(ax)
    _save(fig, out)


def figure_robokop_lead(splits: dict[str, dict], out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, chosen in zip(axes, FILTERS):
        groups = splits[f"robokop_{chosen}_plain"]["groups"]
        _group_bars(ax, [(name, grouped(groups[key]["lead"]), colour) for key, name, colour in (("twin", "edges with a twin", ORANGE), ("no_twin", "edges without", BLUE))])
        ax.set_xlabel("Credit towards a held-out edge's lead over wrong answers", fontsize=9, color=MUTED)
        _title(ax, f"{FILTERS[chosen]}, epoch {splits[f'robokop_{chosen}_plain']['epoch']}")
    _save(fig, out, legend_from=axes[0])


def figure_middles(splits: dict[str, dict], out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (key, name, colour) in enumerate((("best", "most credit", ORANGE), ("degree", "others, far ends as well connected", BLUE), ("random", "random edges at the same nodes", MUTED))):
        for j, chosen in enumerate(FILTERS):
            table = splits[f"robokop_{chosen}_plain"]["middles"][key]
            x = j + (i - 1) * 0.26
            ax.bar(x, table["joined"], width=0.24, color=colour, label=name if j == 0 else None)
            ax.errorbar(x, table["joined"], yerr=2 * table["joined_se"], fmt="none", ecolor=INK, elinewidth=1)
            ax.annotate(f"{table['joined']:.1%}", (x, table["joined"] + 2 * table["joined_se"]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.set_xticks([0, 1], list(FILTERS.values()))
    ax.set_ylabel("Pairs (x, S′) joined in training", fontsize=9, color=MUTED)
    ax.margins(y=0.35)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(fontsize=9, frameon=False, labelcolor=INK, loc="upper left", ncols=3)
    _style(ax)
    _save(fig, out)


def setting_name(run: str) -> str:
    """A tuning run's name as what it changes from the usual settings."""
    parts = dict(zip(("rate", "l2", "false", "size", "uniform"), [part for part in run.replace("rate", "").replace("l2", "").replace("false", "").replace("size", "").replace("uniform", "").split("_")]))
    usual = {"rate": "0.001", "l2": "0", "false": "4", "size": "256"}
    words = {"rate": "learning rate {}", "l2": "L2 penalty {}", "false": "{} false edges per true one", "size": "{} numbers per node", "uniform": "wrong nodes uniform for a share {}"}
    changed = [words[key].format(value) for key, value in parts.items() if usual.get(key) != value]
    return ", ".join(changed) or "usual settings"


def figure_tuning(collected: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    rows = sorted(((setting_name(name), run["valid"]["mrr"], run["test"]["mrr"]) for name, run in collected["tuning"].items()), key=lambda row: row[1])
    fig, ax = plt.subplots(figsize=(9, 0.34 * len(rows) + 1.2))
    ax.plot([r[1] for r in rows], range(len(rows)), "o", color=ORANGE, markersize=8, label="validation")
    ax.plot([r[2] for r in rows], range(len(rows)), "o", markerfacecolor="white", markeredgecolor=ORANGE, markersize=8, label="test")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(0, 0.35)
    ax.set_xlabel("MRR of the best epoch by validation", fontsize=9, color=MUTED)
    ax.legend(fontsize=9, frameon=False, labelcolor=INK, loc="upper left")
    _style(ax, grid="x")
    _save(fig, out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Draw the figures of docs/pilot/distmult-tracin.md")
    parser.add_argument("--results-dir", type=Path, default=Path("data/distmult_tracin"))
    parser.add_argument("--surgery", type=Path, default=Path("data/graph_surgery/clones_none.json"))
    parser.add_argument("--robokop-lookalikes", type=Path, default=Path("data/distmult/lookalikes_robokop.json"), help="for the similarity lookup's scores")
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/pilot/figures"))
    args = parser.parse_args(argv)
    read = lambda name: json.loads((args.results_dir / f"{name}.json").read_text())
    collected, surgery, twins = read("collected"), json.loads(args.surgery.read_text()), read("robokop_twins")
    splits = {name: read(name) for name in [f"fb_{f}_{g}" for f in FILTERS for g in ("seed0", "train_025", "train_100")] + [f"robokop_{f}_plain" for f in FILTERS]}
    scores = json.loads(args.robokop_lookalikes.read_text())["scores"]["similarity"]
    lookup = {"all": scores["mrr"], "twin": scores["mrr_with_twin"], "no_twin": scores["mrr_without_twin"]}
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    out = lambda name: args.figures_dir / f"distmult-tracin-{name}.png"
    figure_rules(collected, surgery, out("rules"))
    figure_shield(collected, surgery, out("shield"))
    ends = {dose: read(f"ends_all_{dose}") for dose in ("010", "025", "050")}
    for dose, table in ends.items():
        table["change"] |= read(f"ends_scrambled_{dose}")["change"]
    figure_ends(ends, out("ends"))
    figure_lead(splits, out("lead"))
    figure_robokop(twins, collected, lookup, out("robokop"))
    figure_robokop_lead(splits, out("robokop-lead"))
    figure_middles(splits, out("middles"))
    figure_tuning(collected, out("settings"))


if __name__ == "__main__":
    main()
