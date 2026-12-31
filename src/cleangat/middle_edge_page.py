"""Figures and summary numbers for docs/pilot/tracin-middle-edge.md, from the outputs of ``middle_edge`` and ``middle_edge_saved``.

Uncertainty is a 95% bootstrap interval over predictions (resampling whole
predictions), on the mean of a per-prediction difference, so a prediction's
top list and its controls stay paired.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.middle_edge import CONTROLS

BOOTSTRAP = 2000
GROUPS = {"treats-like": True, "other relations": False}
VERSIONS = {"all": "all far nodes", "no_hubs": "hubs left out"}
FULL_VERSIONS = {"true_edges_only": "true edges only", "false_edges_in_training_loss": "false edges in the training loss",
                 "false_edges_in_both_losses": "false edges in both losses"}


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator, draws: int = BOOTSTRAP) -> dict:
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"n": 0, "mean": None, "low": None, "high": None}
    means = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return {"n": int(len(values)), "mean": float(values.mean()), "low": float(np.percentile(means, 2.5)), "high": float(np.percentile(means, 97.5))}


def join_summary(predictions: list[dict], version: str, k: str, treats: bool, rng: np.random.Generator, category: str = "linked") -> dict | None:
    rows = [p[version]["joins"][k] for p in predictions if p["treats_like"] == treats and k in p[version]["joins"]]
    if not rows:
        return None
    top = np.array([r["top"][category] for r in rows])
    out = {"n": len(rows), "top": bootstrap_mean(top, rng)}
    for kind in CONTROLS:
        control = np.array([r[kind][category] for r in rows])
        out[kind] = bootstrap_mean(control, rng)
        out[f"top_minus_{kind}"] = bootstrap_mean(top - control, rng)
        out[f"top_above_{kind}"] = float(np.mean(top > control))
    return out


def likeness_summary(predictions: list[dict], version: str, k: str, treats: bool, which: str, rng: np.random.Generator) -> dict:
    values = [p[version]["likeness"][k][which] for p in predictions if p["treats_like"] == treats and p[version]["likeness"][k][which] is not None]
    return bootstrap_mean(np.array(values), rng)


def full_summary(full: list[dict]) -> dict:
    """Per TracIn version: medians over predictions of how many edges sharing nothing score nonzero, their largest score against the tail's, and the middle-edge AUC."""
    out = {}
    for version in FULL_VERSIONS:
        rows = [f[version] for f in full]
        # positive scores (proponents) are what a top list shows; with false edges in the training loss most of the new scores are negative
        ratio = [max(r["unrelated"]["max"], 0.0) / max(r["tail"]["max"], r["head"]["max"]) for r in rows]
        ratio_abs = [r["unrelated"]["max_abs"] / max(r["tail"]["max_abs"], r["head"]["max_abs"]) for r in rows]
        out[version] = {
            "unrelated_nonzero": [r["unrelated"]["nonzero"] for r in rows],
            "unrelated_edges": rows[0]["unrelated"]["edges"],
            "unrelated_max_over_end_max": ratio,
            "unrelated_max_abs_over_end_max_abs": ratio_abs,
            "middle_auc": [r["middle"]["auc_vs_other_unrelated"] for r in rows],
            "unrelated_in_top1000": [r["top1000_kinds"][3] for r in rows],
            "middle_in_top1000": [r["top1000_middle"] for r in rows],
        }
    return out


def summarise(heldout: dict, saved: dict, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    predictions = heldout["predictions"]
    ks = [str(k) for k in heldout["ks"]]
    out = {"joins": {}, "same": {}, "two_step": {}, "likeness": {}, "full": full_summary(heldout["full"]), "saved": [], "counts": {
        "predictions": len(predictions), "treats_like": int(sum(p["treats_like"] for p in predictions)), "hubs": heldout["hubs"], "hub_degree": heldout["hub_degree"]}}
    for version in VERSIONS:
        for group, treats in GROUPS.items():
            for k in ks:
                key = f"{version}|{group}|{k}"
                out["joins"][key] = join_summary(predictions, version, k, treats, rng)
                out["same"][key] = join_summary(predictions, version, k, treats, rng, "same")
                out["two_step"][key] = join_summary(predictions, version, k, treats, rng, "two_step")
                out["likeness"][key] = {which: likeness_summary(predictions, version, k, treats, which, rng) for which in ("tail_to_s", "head_to_o")}
    for p in saved["predictions"]:
        out["saved"].append({
            "name": p["name"], "label": f"{p['s_label']} -> {p['o_label']}", "coverage": p["coverage"],
            "joins": {v: {k: {c: p[v]["joins"][k][c]["linked"] for c in ("top", *CONTROLS)} for k in p[v]["joins"]} for v in VERSIONS},
            "likeness": {v: {k: {w: p[v]["likeness"][k][w] for w in ("tail_to_s", "head_to_o")} for k in p[v]["likeness"]} for v in VERSIONS},
            "unrelated": {key: p["unrelated"][key] for key in ("unrelated_middle", "middle_auc", "near_auc", "middle_share_top1000", "near_share_top1000")},
            "kinds": p["unrelated"]["kinds"],
        })
    return out


# --------------------------------------------------------------------------- figures

COLOURS = {"top": "#1f4e79", "random": "#bbbbbb", "relation": "#e0a040", "degree": "#7aa95c"}
LABELS = {"top": "top TracIn far nodes", "random": "random far nodes", "relation": "matched on relation", "degree": "matched on degree"}


def _errorbar(ax, x, entry, colour, label):
    ax.errorbar(x, entry["mean"], yerr=[[entry["mean"] - entry["low"]], [entry["high"] - entry["mean"]]], fmt="o", color=colour, label=label, capsize=3)


def figure_joins(summary: dict, out: Path, ks: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for row, version in enumerate(VERSIONS):
        for col, group in enumerate(GROUPS):
            ax = axes[row, col]
            for i, k in enumerate(ks):
                entry = summary["joins"].get(f"{version}|{group}|{k}")
                if entry is None:
                    continue
                for j, kind in enumerate(("top", *CONTROLS)):
                    _errorbar(ax, i + (j - 1.5) * 0.15, entry[kind], COLOURS[kind], LABELS[kind] if i == 0 else None)
                ax.text(i, -0.03, f"n={entry['n']}", ha="center", fontsize=8, color="#555")
            ax.set_xticks(range(len(ks)), [f"k={k}" for k in ks])
            ax.set_title(f"{group}, {VERSIONS[version]}", fontsize=10)
            ax.set_ylim(-0.05, max(ax.get_ylim()[1], 0.3))
            if col == 0:
                ax.set_ylabel("share of (x, S') pairs joined by one edge")
    axes[0, 0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Held-out edges, ROBOKOP RotatE: are the top far nodes at S and at O joined by one training edge?", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def figure_saved(summary: dict, out: Path, ks: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, s in zip(axes, summary["saved"]):
        for i, k in enumerate(ks):
            entry = s["joins"]["all"].get(k)
            if entry is None:
                continue
            for j, kind in enumerate(("top", *CONTROLS)):
                ax.bar(i + (j - 1.5) * 0.2, entry[kind], width=0.2, color=COLOURS[kind], label=LABELS[kind] if i == 0 else None)
        ax.set_xticks(range(len(ks)), [f"k={k}" for k in ks])
        ax.set_title(s["label"], fontsize=8.5)
    axes[0].set_ylabel("share of (x, S') pairs joined by one edge")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def figure_unrelated(summary: dict, saved: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    for i, (version, label) in enumerate(FULL_VERSIONS.items()):
        values = summary["full"][version]["unrelated_max_over_end_max"]
        ax.scatter(np.full(len(values), i) + np.linspace(-0.15, 0.15, len(values)), values, color="#1f4e79", s=18)
    for j, s in enumerate(summary["saved"]):
        kinds = s["kinds"]
        ratio = kinds["unrelated"]["max"] / max(kinds["tail"]["max"], kinds["head"]["max"])
        ax.scatter([3 + (j - 1.5) * 0.1], [ratio], color="#e0a040", marker="D", s=22, label="saved results" if j == 0 else None)
    ax.set_xticks(range(4), ["our RotatE:\ntrue edges only", "false edges in\ntraining loss", "false edges in\nboth losses", "saved\nresults"], fontsize=8)
    ax.set_ylabel("largest positive score sharing nothing\n/ largest score at S or O")
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_ylim(-2e-4, 2)
    ax.legend(fontsize=8)
    ax = axes[1]
    for p, marker in zip(saved["predictions"][:3], ("s", "D", "^")):
        if not p["unrelated"]["middle_share_by_decile"]:
            continue
        ax.plot(range(1, 11), p["unrelated"]["middle_share_by_decile"], marker=marker, label=f"{p['s_label']} -> {p['o_label'][:28]}")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("decile of score among edges sharing nothing (1 = highest)")
    ax.set_ylabel("share that could be a middle edge\n(joins a neighbour of S to one of O)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- the direct likeness test across graphs and models

LIKENESS_MEASURES = ("neighbours", "typed", "same_relation", "stand_in")


def likeness_test_summary(predictions: list[dict], version: str, k: str, treats: bool | None, which: str, rng: np.random.Generator) -> dict | None:
    """Per measure: the top k's mean, each control's, and the paired top-minus-control differences, over predictions (all when ``treats`` is None)."""
    rows = [p[version]["likeness_test"][k][which] for p in predictions
            if (treats is None or p["treats_like"] == treats) and p[version].get("likeness_test", {}).get(k, {}).get(which) is not None]
    if not rows:
        return None
    out = {"n": len(rows)}
    for measure in LIKENESS_MEASURES:
        top = np.array([r["top"][measure] for r in rows])
        entry = {"top": bootstrap_mean(top, rng)}
        for kind in CONTROLS:
            control = np.array([r[kind][measure] for r in rows])
            entry[kind] = bootstrap_mean(control, rng)
            entry[f"top_minus_{kind}"] = bootstrap_mean(top - control, rng)
        out[measure] = entry
    return out


def run_groups(heldout: dict) -> dict[str, bool | None]:
    """ROBOKOP runs split into treats-like and other edges; a graph with no treats-like edges is one group."""
    if any(p["treats_like"] for p in heldout["predictions"]):
        return {"treats-like": True, "other relations": False}
    return {"all edges": None}


def compare_runs(runs: dict[str, dict], seed: int = 0, k: str = "10", version: str = "all") -> list[dict]:
    """For each run and group: the one-edge joins and the likeness test at one k, with intervals."""
    rng = np.random.default_rng(seed)
    out = []
    for label, heldout in runs.items():
        for group, treats in run_groups(heldout).items():
            chosen = [p for p in heldout["predictions"] if treats is None or p["treats_like"] == treats]
            joins = {}
            rows = [p[version]["joins"][k] for p in chosen if k in p[version]["joins"]]
            for category in ("linked", "same", "two_step"):
                top = np.array([r["top"][category] for r in rows])
                joins[category] = {"top": bootstrap_mean(top, rng), **{kind: bootstrap_mean(np.array([r[kind][category] for r in rows]), rng) for kind in CONTROLS},
                                   **{f"top_minus_{kind}": bootstrap_mean(top - np.array([r[kind][category] for r in rows]), rng) for kind in CONTROLS}}
            out.append({"run": label, "group": group, "predictions": len(chosen), "k": k, "version": version, "joins_n": len(rows), "joins": joins,
                        "head_to_o": likeness_test_summary(chosen, version, k, None, "head_to_o", rng),
                        "tail_to_s": likeness_test_summary(chosen, version, k, None, "tail_to_s", rng)})
    return out


def figure_graphs(comparison: list[dict], out: Path) -> None:
    """Top k minus each control, per run and group: one-edge joins, and the likeness of each side's far nodes to the other end."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"{c['run']}\n{c['group']}" for c in comparison]
    panels = (("joined by one edge\n(share of pairs)", lambda c: c["joins"]["linked"]),
              ("head side: is Y like O?\n(relation-aware overlap)", lambda c: c["head_to_o"]["typed"] if c["head_to_o"] else None),
              ("tail side: is S' like S?\n(relation-aware overlap)", lambda c: c["tail_to_s"]["typed"] if c["tail_to_s"] else None))
    fig, axes = plt.subplots(1, len(panels), figsize=(12, 4.6), sharey=False)
    for ax, (title, pick) in zip(axes, panels):
        for i, c in enumerate(comparison):
            entry = pick(c)
            if entry is None:
                continue
            for j, kind in enumerate(("random", "degree")):
                _errorbar(ax, i + (j - 0.5) * 0.25, entry[f"top_minus_{kind}"], COLOURS[kind], f"top minus {LABELS[kind]}" if i == 0 else None)
        ax.axhline(0, color="#666", lw=0.8)
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=8)
        ax.set_title(title, fontsize=9.5)
    axes[0].set_ylabel("top TracIn far nodes minus control")
    axes[0].legend(fontsize=7.5)
    fig.suptitle(f"k = {comparison[0]['k']}: how far the top TracIn far nodes are above random and degree-matched far nodes (95% intervals)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def pooled_joins(heldout: dict, k: str, version: str = "all", seed: int = 0) -> dict:
    """Joined-by-one-edge shares over every prediction of a run, whatever its relation: top, controls, and top minus each control."""
    rng = np.random.default_rng(seed)
    rows = [p[version]["joins"][k] for p in heldout["predictions"] if k in p[version]["joins"]]
    top = np.array([r["top"]["linked"] for r in rows])
    out = {"n": len(rows), "predictions": len(heldout["predictions"]), "top": bootstrap_mean(top, rng)}
    for kind in CONTROLS:
        control = np.array([r[kind]["linked"] for r in rows])
        out[kind] = bootstrap_mean(control, rng)
        out[f"top_minus_{kind}"] = bootstrap_mean(top - control, rng)
    return out


def joining_relations_table(heldout: dict, k: str, treats: bool | None, version: str = "all", shown: int = 8) -> dict:
    """Summed over predictions: how many joined pairs have an edge of each relation between them, for the top and each control.

    A control's count is already its mean over draws. Relations are listed by their count among the top pairs, then the controls'.
    """
    names = heldout["relation_names"]
    totals: dict[str, dict[int, float]] = {kind: {} for kind in ("top", *CONTROLS)}
    for p in heldout["predictions"]:
        if treats is not None and p["treats_like"] != treats:
            continue
        entry = p[version]["joins"].get(k)
        if entry is None or "relations" not in entry:
            continue
        for kind, counts in entry["relations"].items():
            for r, c in counts.items():
                totals[kind][int(r)] = totals[kind].get(int(r), 0.0) + c
    order = sorted(set().union(*totals.values()), key=lambda r: (-totals["top"].get(r, 0.0), -totals["degree"].get(r, 0.0)))
    rows = [{"name": names[r], **{kind: totals[kind].get(r, 0.0) for kind in totals}} for r in order[:shown]]
    rest = {kind: sum(v for r, v in totals[kind].items() if r not in order[:shown]) for kind in totals}
    return {"rows": rows, "other": rest, "total": {kind: sum(totals[kind].values()) for kind in totals}}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Summary and figures for the middle-edge page")
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--saved", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    parser.add_argument("--run", action="append", default=[], metavar="LABEL=PATH", help="a held-out result to compare across graphs and models")
    parser.add_argument("--unfiltered", action="append", default=[], metavar="LABEL=PATH",
                        help="a held-out result drawn without the rank filter or relation strata, read pooled at k = 5")
    args = parser.parse_args(argv)
    heldout, saved = json.loads(args.heldout.read_text()), json.loads(args.saved.read_text())
    summary = summarise(heldout, saved)
    args.summary.write_text(json.dumps(summary, indent=1) + "\n")
    ks = [str(k) for k in heldout["ks"]]
    args.figures.mkdir(parents=True, exist_ok=True)
    figure_joins(summary, args.figures / "middle-edge-joins.png", ks)
    figure_saved(summary, args.figures / "middle-edge-saved.png", ks)
    figure_unrelated(summary, saved, args.figures / "middle-edge-unrelated.png")
    if args.run:
        runs = {label: json.loads(Path(path).read_text()) for label, path in (item.split("=", 1) for item in args.run)}
        summary["comparison"] = {k: compare_runs(runs, k=k) for k in ks}
        summary["comparison_no_hubs"] = {k: compare_runs(runs, k=k, version="no_hubs") for k in ks}
        summary["saved_likeness_test"] = [{"name": p["name"], "likeness_test": p["all"].get("likeness_test")} for p in saved["predictions"]]
        args.summary.write_text(json.dumps(summary, indent=1) + "\n")
        figure_graphs(summary["comparison"]["10" if "10" in ks else ks[0]], args.figures / "middle-edge-graphs.png")
        summary["joining_relations"] = {label: {k: {group: joining_relations_table(heldout_run, k, treats) for group, treats in run_groups(heldout_run).items()}
                                                for k in ks} for label, heldout_run in runs.items()}
    if args.unfiltered:
        summary["unfiltered"] = {label: {k: pooled_joins(json.loads(Path(path).read_text()), k) for k in ks}
                                 for label, path in (item.split("=", 1) for item in args.unfiltered)}
    if args.run or args.unfiltered:
        args.summary.write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
