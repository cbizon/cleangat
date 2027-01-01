"""Summary numbers and figures for docs/pilot/tracin-paths.md, from the outputs of ``cleangat.tracin_paths``.

Intervals are 95% bootstrap intervals over predictions. A prediction's two ends
are averaged first, so that each prediction counts once.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.features import load_relation_names
from cleangat.middle_edge import CONTROLS
from cleangat.middle_edge_page import bootstrap_mean
from cleangat.synthesis import BLUE, GREY, GRID, INK, MUTED, ORANGE, _save, _style, _title
from cleangat.tracin_paths import ARMS, GROUPS, TOP

PREFERENCES = ("auc", "auc_relation", "auc_degree", "auc_both")


def load_measures(folder: Path, shards: int) -> list[dict]:
    """The measured predictions in the order of chosen.npz, from which shard i took every ``shards``-th."""
    parts = [json.loads((folder / f"measure-{i}.json").read_text()) for i in range(shards)]
    rows = [None] * sum(len(p) for p in parts)
    for i, part in enumerate(parts):
        rows[i::shards] = part
    return rows


def both_ends(row: dict, measure: str, name: str) -> float:
    """The mean of a measure over the ends of the prediction where it exists, else NaN."""
    values = [row[f"{measure}_{end}"][name] for end in "so" if row[f"{measure}_{end}"][name] is not None]
    return float(np.mean(values)) if values else np.nan


def flat(row: dict) -> dict[str, float]:
    """One prediction's measures as plain numbers; NaN where a measure does not apply."""
    joins, k = row["joins"], row["k"]
    out = {
        "two_step_exists": float(row["two_step"] > 0), "two_step_count": float(row["two_step"]), "least_connected": float(min(row["degree_s"], row["degree_o"])),
        "most_connected": float(max(row["degree_s"], row["degree_o"])), "measured": float(joins is not None), "k": float(k) if k else np.nan,
        "others_two_step": row["other_objects"]["two_step"] if row["other_objects"] else np.nan,
    }
    out |= {f"prefer_{name}": both_ends(row, "prefer", name) for name in (*PREFERENCES, "credit_share", "node_share")}
    half = [(d["half"], d["edges"], d["top_share"]) for d in (row["diffuse"]["s"], row["diffuse"]["o"]) if d["half"] is not None]
    out["half"] = float(np.mean([h for h, _, _ in half])) if half else np.nan
    out["half_share"] = float(np.mean([h / n for h, n, _ in half])) if half else np.nan
    out["top_share"] = float(np.mean([t for _, _, t in half])) if half else np.nan
    out["edges"] = float(np.mean([row["diffuse"][end]["edges"] for end in "so"]))
    out["relation_half"] = float(row["diffuse"]["relation"]["half"] or np.nan)
    credit = [row["diffuse"][part]["credit"] for part in ("s", "o", "relation")]
    out["relation_credit_share"] = credit[2] / sum(credit)
    for kind in ("top", *CONTROLS):
        # paths made only of top nodes, as a count, and the share of top pairs joined by a hidden edge
        out[f"{kind}_paths"] = joins[kind]["same"] * k * k if joins else np.nan
        out[f"{kind}_linked"] = joins[kind]["linked"] if joins else np.nan
    out["returned"] = float(joins["top"]["same"] > 0) if joins else np.nan
    for kind in CONTROLS:
        out[f"paths_above_{kind}"] = out["top_paths"] - out[f"{kind}_paths"]
        out[f"linked_above_{kind}"] = out["top_linked"] - out[f"{kind}_linked"]
    return out


def columns(rows: list[dict]) -> dict[str, np.ndarray]:
    flats = [flat(r) for r in rows]
    return {name: np.array([f[name] for f in flats]) for name in flats[0]}


def describe(table: dict[str, np.ndarray], index: np.ndarray, rng: np.random.Generator) -> dict:
    """Mean with its interval, and the median, of every measure over the given predictions, leaving out those it does not apply to."""
    out = {}
    for name, values in table.items():
        kept = values[index][~np.isnan(values[index])]
        out[name] = bootstrap_mean(kept, rng) | {"median": float(np.median(kept)) if len(kept) else None}
    return out


def paired(table: dict[str, np.ndarray], a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> dict:
    """The mean difference a - b of every measure over the pairs in which both have it."""
    out = {}
    for name, values in table.items():
        gap = values[a] - values[b]
        out[name] = bootstrap_mean(gap[~np.isnan(gap)], rng)
    return out


def summarise(rows: list[dict], samples: dict, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    table = columns(rows)
    exists = np.flatnonzero(table["two_step_exists"] > 0)
    # with 20 neighbours or more at each end every top list has its full 10, so none is short enough to hold a path by luck of its size
    connected = np.flatnonzero(table["least_connected"] >= 2 * TOP + 1)
    out = {"groups": {}, "groups_with_path": {}, "groups_connected": {}, "matched": {}}
    for name, index in samples["group"].items():
        index = np.array(index)
        out["groups"][name] = describe(table, index, rng)
        out["groups_with_path"][name] = describe(table, np.intersect1d(index, exists), rng)
        out["groups_connected"][name] = describe(table, np.intersect1d(index, connected), rng)
    for name, (a, b) in samples["matched"].items():
        a, b = np.array(a), np.array(b)
        out["matched"][name] = {"under": describe(table, a, rng), "other": describe(table, b, rng), "difference": paired(table, a, b, rng)}
    return out


def by_relation(rows: list[dict], matched: dict, names: list[str], least: int = 20) -> dict:
    """For each relation with ``least`` matched pairs or more: how often a path is returned on either side of the pairs, and how far above equally connected nodes."""
    table, relation = columns(rows), np.array([r["r"] for r in rows])
    out = {}
    for name, (a, b) in matched.items():
        a, b = np.array(a), np.array(b)
        out[name] = []
        for r in np.unique(relation[a]):
            m = relation[a] == r
            if m.sum() >= least:
                out[name].append({"relation": names[r], "pairs": int(m.sum())} | {
                    f"{side}_{measure}": float(np.nanmean(table[measure][index[m]])) for side, index in (("under", a), ("other", b)) for measure in ("returned", "paths_above_degree", "two_step_exists")})
    return out


# --------------------------------------------------------------------------- retraining


def retraining(folder: Path, seeds: tuple[int, ...] = (1, 2, 3), seed: int = 0) -> dict:
    """Per group and arm: the change in reciprocal rank and in RotatE's score against the models trained on every edge, averaged over seeds."""
    rng = np.random.default_rng(seed)
    plan = json.loads((folder / "plan.json").read_text())
    runs = {}
    for arm in ("full", *ARMS):
        loaded = [dict(np.load(folder / f"ranks-{arm}-{s}.npz")) for s in seeds]
        if any((z["index"] != [p["index"] for p in plan]).any() for z in loaded):
            raise ValueError(f"The ranks of {arm} are not in the order of the plan")
        runs[arm] = {"mrr": np.array([(1 / z["ranks"]).mean(axis=1) for z in loaded]), "score": np.array([z["score"] for z in loaded])}
    group = np.array([p["group"] for p in plan])
    out = {}
    for name in GROUPS:
        m = group == name
        entry = {"n": int(m.sum()), "neighbours_cut": float(np.median([p["neighbours_cut"] for p in plan if p["group"] == name])),
                 "share_cut": float(np.median([p["edges_cut"]["path10"] / (p["edges_s"] + p["edges_o"]) for p in plan if p["group"] == name])),
                 "full_mrr": bootstrap_mean(runs["full"]["mrr"].mean(axis=0)[m], rng), "arms": {}}
        for measure in ("mrr", "score"):
            change = {arm: runs[arm][measure].mean(axis=0) - runs["full"][measure].mean(axis=0) for arm in ARMS}
            for arm in ARMS:
                entry["arms"].setdefault(arm, {})[measure] = bootstrap_mean(change[arm][m], rng)
            for a, b in (("path1", "other1"), ("path10", "other10"), ("path10", "random10")):
                entry.setdefault("gaps", {}).setdefault(f"{a}-{b}", {})[measure] = bootstrap_mean((change[a] - change[b])[m], rng)
        # the change between two full trainings that differ only in their seed
        entry["seed_noise_mrr"] = float(np.abs(runs["full"]["mrr"][0] - runs["full"]["mrr"][1])[m].mean())
        out[name] = entry
    return out


# --------------------------------------------------------------------------- what the returned paths are (decided on after seeing them)

SHAPES = ("passed along", "same kind of edge", "other")


def path_shape(r: int, key_s: int, key_o: int) -> str:
    """What kind of two-step path S - x - O is, for a prediction S -r-> O.

    Keys are relation * 2 + direction, direction 0 when the prediction's own node is the subject. ``passed along``: x already has
    the predicted edge, to O or from S, so the path copies it from a neighbour (S - x, x -r-> O). ``same kind of edge``: S and O
    each have the same relation to x, in the same direction, so the path says what they have in common. Otherwise ``other``.
    """
    if key_o == 2 * r + 1 or key_s == 2 * r:
        return "passed along"
    return "same kind of edge" if key_s == key_o else "other"


def shapes(listed: list[dict], rows: list[dict]) -> dict:
    """Per group, the predictions with a two-step path among the top nodes, and the shape of the best one: that whose worse rank is best."""
    out = {name: dict.fromkeys(SHAPES, 0) | {"returned": 0, "n": 0} for name in GROUPS}
    for entry in listed:
        k = rows[entry["index"]]["k"]
        group = out[entry["group"]]
        group["n"] += 1
        best = [p for p in entry["paths"] if max(p[1], p[2]) < k][:1]
        for _, _, _, key_s, key_o in best:
            group["returned"] += 1
            group[path_shape(entry["r"], key_s, key_o)] += 1
    return out


# --------------------------------------------------------------------------- figures

GROUP_LABELS = {"none": "Nothing\nto copy", "low": "Under 0.1", "middle": "0.3 to 0.7", "high": "Over 0.9"}
ARM_LABELS = {"path1": "Best path", "other1": "Best neighbours\nnot on a path", "path10": "Up to 10\nbest paths", "other10": "As many best\nneighbours\nnot on a path",
              "random10": "As many random\nneighbours\nnot on a path"}


def _points(ax, x: np.ndarray, entries: list[dict], colour: str, label: str, marker: str = "o", hollow: bool = False) -> None:
    mean = np.array([e["mean"] for e in entries])
    error = np.array([[e["mean"] - e["low"] for e in entries], [e["high"] - e["mean"] for e in entries]])
    ax.errorbar(x, mean, yerr=error, fmt=marker, ms=8, color=colour, mfc="white" if hollow else colour, mew=1.8, elinewidth=1.8, label=label)


def _groups_axis(ax) -> None:
    ax.set_xticks(range(len(GROUPS)), GROUP_LABELS.values())
    ax.set_xlim(-0.5, len(GROUPS) - 0.5)
    ax.set_xlabel("Similarity of the closest node to copy from", fontsize=9, color=MUTED)


def _matched_axis(ax) -> None:
    ax.set_xticks([0, 1, 2.6, 3.6], ["Under 0.1", "0.3 to 0.7", "Under 0.1", "Over 0.9"])
    ax.set_xlim(-0.6, 4.2)
    ax.axvline(1.8, color=GRID, lw=1)
    ax.set_xlabel("Two sets of pairs, each alike in relation and connectedness", fontsize=9, color=MUTED)


def _matched(summary: dict, measure: str) -> list[dict]:
    return [summary["matched"][name][side][measure] for name in ("middle", "high") for side in ("under", "other")]


MATCHED_X = np.array([0, 1, 2.6, 3.6])


def figure_returned(summary: dict, out: Path) -> None:
    """Two-step paths made wholly of TracIn's top nodes, against the same number of equally connected and of same-relation neighbours."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    series = (("top_paths", ORANGE, "TracIn's top neighbours", "o", False), ("degree_paths", GREY, "Equally connected neighbours", "s", False),
              ("relation_paths", GREY, "Neighbours by the same relation", "D", True))
    for i, (measure, colour, label, marker, hollow) in enumerate(series):
        shift = (i - 1) * 0.16
        _points(axes[0], np.arange(len(GROUPS)) + shift, [summary["groups"][g][measure] for g in GROUPS], colour, label, marker, hollow)
        _points(axes[1], MATCHED_X + shift, _matched(summary, measure), colour, label, marker, hollow)
    _groups_axis(axes[0])
    _matched_axis(axes[1])
    _title(axes[0], "All accurate predictions, as they come")
    _title(axes[1], "Matched pairs")
    axes[0].set_ylabel("Two-step paths per prediction", fontsize=9, color=MUTED)
    axes[0].set_ylim(bottom=0)
    for ax in axes:
        _style(ax)
    _save(fig, out, legend_from=axes[0])


def figure_exists(summary: dict, out: Path) -> None:
    """Whether a two-step path joins the ends at all in the training graph, against wrong answers of the same relation and connectedness."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for i, (measure, colour, label, marker) in enumerate((("two_step_exists", BLUE, "The prediction", "o"), ("others_two_step", GREY, "A wrong answer, as well connected", "s"))):
        _points(ax, np.arange(len(GROUPS)) + (i - 0.5) * 0.16, [summary["groups"][g][measure] for g in GROUPS], colour, label, marker)
    _groups_axis(ax)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("Joined by a two-step path in training", fontsize=9, color=MUTED)
    _style(ax)
    _save(fig, out, legend_from=ax)


def figure_diffuse(summary: dict, out: Path) -> None:
    """How many edges at an end hold half of its credit, as the predictions come and between matched pairs (medians)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, x, entries in ((axes[0], np.arange(len(GROUPS)), [summary["groups"][g]["half"] for g in GROUPS]), (axes[1], MATCHED_X, _matched(summary, "half"))):
        values = [e["median"] for e in entries]
        ax.vlines(x, 1, values, color=BLUE, lw=2)
        ax.plot(x, values, "o", ms=9, color=BLUE)
        for a, v in zip(x, values):
            ax.annotate(f"{v:,.0f}" if v >= 10 else f"{v:.2g}", (a, v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=10, color=INK)
        ax.set_yscale("log")
        ax.set_ylim(1, 10_000)
        _style(ax)
    _groups_axis(axes[0])
    _matched_axis(axes[1])
    _title(axes[0], "All accurate predictions, as they come")
    _title(axes[1], "Matched pairs")
    axes[0].set_ylabel("Edges that hold half the credit at an end\n(median, log scale)", fontsize=9, color=MUTED)
    _save(fig, out)


def figure_retraining(result: dict, out: Path) -> None:
    """The change in MRR of the predictions when RotatE is trained without the edges of each arm, per group."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(GROUPS), figsize=(13, 4.2), sharex=True, sharey=True)
    y = np.arange(len(ARMS))[::-1]
    for ax, name in zip(axes, GROUPS):
        for i, arm in zip(y, ARMS):
            e = result[name]["arms"][arm]["mrr"]
            ax.errorbar(e["mean"], i, xerr=[[e["mean"] - e["low"]], [e["high"] - e["mean"]]], fmt="o", ms=8, elinewidth=1.8, color=ORANGE if arm.startswith("path") else GREY)
        ax.axvline(0, color=MUTED, lw=0.9)
        ax.set_yticks(y, [ARM_LABELS[a] for a in ARMS])
        _title(ax, GROUP_LABELS[name].replace("\n", " "))
        _style(ax, grid="x")
    fig.supxlabel("Change in MRR when these edges are left out of training", fontsize=9, color=MUTED)
    _save(fig, out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Summary and figures for docs/pilot/tracin-paths.md")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=64)
    parser.add_argument("--figures-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = load_measures(args.data_dir / "measure", args.shards)
    samples = json.loads((args.data_dir / "samples.json").read_text())
    summary = summarise(rows, samples)
    summary["by_relation"] = by_relation(rows, samples["matched"], load_relation_names(args.inputs_dir))
    summary["shapes"] = shapes(json.loads((args.data_dir / "top_edges.json").read_text()), rows)
    summary["retraining"] = retraining(args.data_dir / "removal")
    (args.data_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    figure_returned(summary, args.figures_dir / "tracin-paths-returned.png")
    figure_exists(summary, args.figures_dir / "tracin-paths-exist.png")
    figure_diffuse(summary, args.figures_dir / "tracin-paths-diffuse.png")
    figure_retraining(summary["retraining"], args.figures_dir / "tracin-paths-retraining.png")


if __name__ == "__main__":
    main()
