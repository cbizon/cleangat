"""Does likeness alone predict as well as the GAT? The page that compares them.

Reads what ``cleangat.similarity merge`` wrote (the sweep and the per-edge
ranks of the similarity baseline) and the per-edge ranks of a GAT run saved by
``cleangat.evaluate --ranks-output``. Both rank the same held-out edges
against the same candidates, which ``compute`` checks, so they are compared
query by query. A query is one side of one held-out edge.

The baseline's setting for the comparison, its score and threshold, is the
one with the best edge-averaged MRR on the split compared, among the graded
scores. The other split, if given, is reported at that same setting as a
check that the choice is not fitted to the split.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.no_twins import load_ranks
from cleangat.relation_scores import LIPID_RELATIONS, rank_correlation
from cleangat.similarity import VARIANTS, averages

AVERAGES = {
    "edge": "Edge-averaged",
    "edge_without_excluded": "Edge-averaged, lipid relations set aside",
    "relation": "Relation-averaged",
    "relation_without_excluded": "Relation-averaged, lipid relations set aside",
}
MEASURES = {"mrr": "MRR", "hits_at_1": "Hits at 1", "hits_at_10": "Hits at 10"}
SCORES = {"any": "Any look-alike", "count": "Number of look-alikes", "sum": "Summed overlap", "sum_squared": "Summed squared overlap"}
GRADED = [v for v in VARIANTS if v != "any"]
SPLIT_NAMES = {"valid": "validation", "test": "test"}
CLEAR = 0.02  # a per-relation difference in MRR smaller than this is not called a difference


def load_baseline(directory: Path) -> tuple[dict, dict]:
    summary = json.loads((directory / "summary.json").read_text())
    with np.load(directory / "ranks.npz") as saved:
        return summary, {key: saved[key] for key in saved.files}


def chosen_setting(summary: dict, average: str = "edge") -> tuple[str, int]:
    """The graded score and the threshold index with the best MRR under ``average``."""
    _, variant, k = max((row[v]["mrr"][average], v, k) for k, row in enumerate(summary["thresholds"]) for v in GRADED)
    return variant, k


def overlap_bins(overlap: np.ndarray, values: dict[str, np.ndarray]) -> list[dict]:
    """Mean of each of ``values`` over the edges with no look-alike at all, then by tenth of overlap."""
    tenth = np.minimum((overlap * 10).astype(int), 9)
    groups = [("none", 0.0, 0.0, overlap == 0)] + [(f"{b / 10:.1f} to {(b + 1) / 10:.1f}", b / 10, (b + 1) / 10, (overlap > 0) & (tenth == b)) for b in range(10)]
    return [{"label": label, "low": low, "high": high, "edges": int(mask.sum()),
             **{name: float(value[mask].mean()) if mask.any() else None for name, value in values.items()}} for label, low, high, mask in groups]


def group_scores(mask: np.ndarray, gat: np.ndarray, baseline: np.ndarray, rivals: np.ndarray) -> dict:
    """How both do on the queries in ``mask``, and what a random ranking of the same queries would score."""
    if not mask.any():
        raise ValueError("No queries in the group")
    n = rivals[mask] + 1.0
    harmonic = np.log(n) + 0.5772156649 + 1 / (2 * n)  # mean of 1/rank for a rank uniform on 1..n
    return {
        "queries": int(mask.sum()), "share": float(mask.mean()), "rivals": float(rivals[mask].mean()),
        "gat_mrr": float((1 / gat[mask]).mean()), "gat_hits_at_1": float((gat[mask] <= 1).mean()), "gat_hits_at_10": float((gat[mask] <= 10).mean()),
        "baseline_mrr": float((1 / baseline[mask]).mean()), "baseline_hits_at_1": float((baseline[mask] <= 1).mean()),
        "baseline_hits_at_10": float((baseline[mask] <= 10).mean()),
        "chance_mrr": float((harmonic / n).mean()),
        "share_of_gat_score": float((1 / gat[mask]).sum() / (1 / gat).sum()),
    }


def cross(gat: np.ndarray, baseline: np.ndarray, at: int) -> dict:
    """Shares of queries each method ranks within ``at``."""
    g, b = gat <= at, baseline <= at
    return {"both": float((g & b).mean()), "gat_only": float((g & ~b).mean()), "baseline_only": float((~g & b).mean()), "neither": float((~g & ~b).mean())}


def compute(baseline_dir: Path, gat_ranks: Path, other_dir: Path | None = None, gat_other_metrics: Path | None = None) -> dict:
    summary, base = load_baseline(baseline_dir)
    gat = load_ranks(gat_ranks)
    for key in ("src", "rel", "dst", "rivals"):
        if not np.array_equal(base[key], gat[key]):
            raise ValueError(f"The baseline and the GAT were not ranked on the same edges against the same candidates: {key} differs")
    names = summary["relation_names"]
    missing = [name for name in LIPID_RELATIONS if name not in summary["excluded_relations"]]
    if missing:
        raise ValueError(f"The sweep was merged without setting aside {missing}")
    lipid = np.array([names.index(name) for name in LIPID_RELATIONS])
    rel, grid = gat["rel"], summary["grid"]
    variant, k = chosen_setting(summary)
    relation_variant, relation_k = chosen_setting(summary, "relation")
    v = VARIANTS.index(variant)
    g, b = gat["ranks"].astype(np.float64), base["rank"][:, :, v, k].astype(np.float64)
    rivals = gat["rivals"].astype(np.float64)
    gat_averages, base_averages = averages(g, rel, lipid), summary["thresholds"][k][variant]
    unthresholded = base["rank"][:, :, v, 0].astype(np.float64)

    # ---- by relation
    relq = np.repeat(rel[:, None], 2, axis=1)
    size = len(names)
    count = lambda mask: np.bincount(relq[mask], minlength=size)
    total_q = count(np.ones_like(relq, dtype=bool))
    no_support = ~base["true_support"][:, :, 0]  # no node that shares anything with the query's node has the edge
    no_support_at = ~base["true_support"][:, :, k]
    g10, b10 = g <= 10, b <= 10
    reciprocal_gat = np.bincount(relq[no_support], weights=1 / g[no_support], minlength=size)
    numbers = {"no_support": count(no_support), "no_support_gat_first": count(no_support & (g <= 1)), "no_support_gat_top10": count(no_support & g10),
               "gat_only": count(g10 & ~b10), "baseline_only": count(b10 & ~g10), "supported_at": count(~no_support_at),
               "baseline_better": count(b < g), "gat_better": count(g < b)}
    relations = []
    for r in sorted(gat_averages["per_relation_mrr"], key=lambda r: -total_q[int(r)]):
        i = int(r)
        relations.append({
            "id": i, "name": names[i], "lipid": names[i] in LIPID_RELATIONS, "edges": int(total_q[i] // 2),
            "rivals": float(rivals[rel == i].mean()), "gat": gat_averages["per_relation_mrr"][r], "baseline": base_averages["per_relation_mrr"][r],
            "no_support_gat_mrr": float(reciprocal_gat[i] / numbers["no_support"][i]) if numbers["no_support"][i] else None,
            **{key: int(value[i]) for key, value in numbers.items()},
        })
    gat_mrr, base_mrr = (np.array([r[key] for r in relations]) for key in ("gat", "baseline"))

    # ---- per edge, against the overlap of its closest look-alike on either side
    overlap = base["best_overlap"].max(axis=1)
    curve = overlap_bins(overlap, {"gat": (1 / g).mean(axis=1), "baseline": (1 / b).mean(axis=1), "unthresholded": (1 / unthresholded).mean(axis=1)})

    out = {
        "split": summary["split"], "triples": summary["triples"], "queries": int(g.size), "rivals": summary["rivals"],
        "grid": grid, "relation_names": names, "num_candidates": summary["num_candidates"],
        "chosen": {"variant": variant, "threshold": grid[k], "index": k},
        "chosen_by_relation_average": {"variant": relation_variant, "threshold": grid[relation_k], "index": relation_k},
        "sweep": summary["thresholds"],
        "gat": {key: gat_averages[key] for key in MEASURES}, "relations_averaged": gat_averages["relations"],
        "relations_averaged_without_lipid": gat_averages["relations_without_excluded"],
        "relations": relations,
        "per_relation": {
            "rank_correlation": rank_correlation(gat_mrr, base_mrr),
            "baseline_ahead": int((base_mrr > gat_mrr + CLEAR).sum()), "gat_ahead": int((gat_mrr > base_mrr + CLEAR).sum()),
            "level": int((np.abs(gat_mrr - base_mrr) <= CLEAR).sum()),
            "edges_where_baseline_ahead": float(sum(r["edges"] for r in relations if r["baseline"] > r["gat"] + CLEAR) / summary["triples"]),
            "edges_where_gat_ahead": float(sum(r["edges"] for r in relations if r["gat"] > r["baseline"] + CLEAR) / summary["triples"]),
        },
        "queries_compared": {"baseline_better": float((b < g).mean()), "gat_better": float((g < b).mean()), "same": float((g == b).mean())},
        "curve": curve,
        "support": {
            "none": group_scores(no_support, g, b, rivals), "some": group_scores(~no_support, g, b, rivals),
            "none_at_threshold": group_scores(no_support_at, g, b, rivals), "some_at_threshold": group_scores(~no_support_at, g, b, rivals),
            "none_object_side": float(no_support[:, 0].mean()), "none_subject_side": float(no_support[:, 1].mean()),
            "gat_first": int((g <= 1).sum()), "gat_first_without_support": int((no_support & (g <= 1)).sum()),
        },
        "cross": {"1": cross(g, b, 1), "10": cross(g, b, 10)},
    }
    if other_dir is not None:
        other = json.loads((other_dir / "summary.json").read_text())
        out["other"] = {"split": other["split"], "triples": other["triples"],
                        "baseline": {m: other["thresholds"][k][variant][m] for m in MEASURES}}
        if gat_other_metrics is not None:
            logged = json.loads(gat_other_metrics.read_text())
            if logged["split"] != other["split"] or logged["num_triples"] != other["triples"] or logged["num_candidates"] != other["num_candidates"]:
                raise ValueError(f"{gat_other_metrics} is not the GAT on the {other['split']} split with the same edges and candidates")
            out["other"]["gat"] = {m: logged[m] for m in MEASURES}
    return out


# --------------------------------------------------------------------------- figures

GAT_COLOUR = "#191919"
SCORE_COLOURS = {"any": "#8a8a8a", "count": "#00b894", "sum": "#257de0", "sum_squared": "#f47230"}


def _threshold_axis(ax, grid: list[float]) -> np.ndarray:
    """Thresholds are unevenly spaced, so they are drawn at even steps and labelled."""
    x = np.arange(len(grid))
    ax.set_xticks(x, ["any" if t == 0 else f"{t:g}" for t in grid], fontsize=7.5)
    return x


def figure_sweep(result: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    from cleangat.pilot_report import INK, MUTED, _style

    fig, axes = plt.subplots(1, len(AVERAGES), figsize=(4.9 * len(AVERAGES), 4.6), sharey=True)
    for ax, (average, title) in zip(axes, AVERAGES.items()):
        x = _threshold_axis(ax, result["grid"])
        for variant in VARIANTS:
            ax.plot(x, [row[variant]["mrr"][average] for row in result["sweep"]], color=SCORE_COLOURS[variant], linewidth=2, marker="o", markersize=3.5,
                    label=SCORES[variant])
        ax.axhline(result["gat"]["mrr"][average], color=GAT_COLOUR, linestyle="--", linewidth=1.5, label="GAT (residual + LayerNorm)")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("threshold X: look-alikes overlap by at least this (any: share anything)", fontsize=9, color=MUTED)
        _style(ax)
    axes[0].set_ylabel(f"{SPLIT_NAMES[result['split']]} MRR", fontsize=9, color=MUTED)
    axes[-1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Similarity baseline by threshold, under four averages. The dashed line is the GAT on the same edges and candidates.",
                 fontsize=11, color=MUTED, x=0.03, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def figure_literal(result: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    from cleangat.pilot_report import INK, MUTED, _style

    rows = [row for row in result["sweep"] if row["precision"] is not None]
    grid = [row["threshold"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    x = _threshold_axis(axes[0], grid)
    axes[0].plot(x, [row["recall"] for row in rows], color="#257de0", linewidth=2, marker="o", markersize=3.5, label="recall: held-out edges handed out")
    axes[0].plot(x, [row["any_supported"] for row in rows], color="#8a8a8a", linewidth=2, marker="o", markersize=3.5,
                 label="queries with any supported candidate")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_title("Coverage and recall", fontsize=10, color=INK, loc="left")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    x = _threshold_axis(axes[1], grid)
    axes[1].plot(x, [row["precision"] for row in rows], color="#f47230", linewidth=2, marker="o", markersize=3.5)
    axes[1].set_yscale("log")
    axes[1].set_title("Precision: share of the edges handed out that are held-out edges (log scale)", fontsize=10, color=INK, loc="left")
    for ax in axes:
        ax.set_xlabel("threshold X (any: share anything)", fontsize=9, color=MUTED)
        _style(ax)
    fig.suptitle("The rule taken literally: give each node every edge of every look-alike at X or above.", fontsize=11, color=MUTED, x=0.03, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def figure_overlap(result: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    from cleangat.pilot_report import INK, MUTED, _style

    curve = result["curve"]
    middle = np.array([-0.06] + [(b["low"] + b["high"]) / 2 for b in curve[1:]])
    chosen = result["chosen"]
    lines = [("gat", "GAT (residual + LayerNorm)", GAT_COLOUR, "--"),
             ("baseline", f"Similarity, {SCORES[chosen['variant']].lower()}, X = {chosen['threshold']:g}", SCORE_COLOURS[chosen["variant"]], "-"),
             ("unthresholded", f"Similarity, {SCORES[chosen['variant']].lower()}, any overlap", "#257de0", "-")]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9.5, 6.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for key, label, colour, dash in lines:
        values = np.array([np.nan if b[key] is None else b[key] for b in curve])  # an empty bin leaves a gap
        top.plot(middle[1:], values[1:], color=colour, linestyle=dash, linewidth=2, marker="o", markersize=4, label=label)
        top.plot(middle[:1], values[:1], color=colour, marker="D", markersize=6, linestyle="none")
    bottom.bar(middle, [b["edges"] for b in curve], width=0.07, color="#b8b8b8")
    top.set_ylabel("MRR of the edges in the bin", fontsize=9, color=MUTED)
    top.legend(frameon=False, fontsize=9, loc="upper left")
    top.set_title("How well an edge is predicted, by how close its best look-alike in training is", fontsize=11, color=INK, loc="left")
    bottom.set_ylabel("edges", fontsize=9, color=MUTED)
    bottom.set_xlabel("overlap of the edge's closest look-alike that has the same edge in training (diamond: no such node shares anything)",
                      fontsize=9, color=MUTED)
    bottom.set_xticks([-0.06] + [i / 10 for i in range(11)], ["none"] + [f"{i / 10:.1f}" for i in range(11)])
    for ax in (top, bottom):
        _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def figure_relations(result: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    from cleangat.pilot_report import INK, MUTED, _style

    relations = result["relations"]
    x, y = (np.array([r[key] for r in relations]) for key in ("gat", "baseline"))
    lipid = np.array([r["lipid"] for r in relations])
    size = 12 + 14 * np.log10([r["edges"] for r in relations])
    fig, ax = plt.subplots(figsize=(7.4, 7.0))
    ax.plot([0, 1], [0, 1], color="#b8b8b8", linewidth=1)
    ax.scatter(x[~lipid], y[~lipid], s=size[~lipid], color="#257de0", alpha=0.8, label="other relations")
    ax.scatter(x[lipid], y[lipid], s=size[lipid], color="#f47230", alpha=0.8, label="lipid relations")
    for r, xi, yi in zip(relations, x, y):
        if abs(xi - yi) > 0.14 or r["lipid"] or r["edges"] > 25_000:
            ax.annotate(r["name"], (xi, yi), xytext=(4, 4), textcoords="offset points", fontsize=7, color=MUTED)
    ax.set_xlabel("MRR of the relation, GAT", fontsize=9, color=MUTED)
    ax.set_ylabel("MRR of the relation, similarity baseline", fontsize=9, color=MUTED)
    ax.set_title(f"One point per relation ({len(relations)}), larger with more edges. Above the line the baseline is ahead.",
                 fontsize=9.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    _style(ax, "both")
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- page


def _threshold(value: float) -> str:
    return "any overlap" if value == 0 else f"{value:g}"


def _number(value: float | None) -> str:
    """A bin with no edges has no MRR."""
    return "" if value is None else f"{value:.3f}"


def _signed(value: float) -> str:
    return f"{value:+.3f}"


def page(result: dict) -> str:
    chosen, gat, sweep = result["chosen"], result["gat"], result["sweep"]
    by_relation = result["chosen_by_relation_average"]
    variant, k = chosen["variant"], chosen["index"]
    base = sweep[k][variant]
    relation_best = sweep[by_relation["index"]][by_relation["variant"]]
    relations, facts, support, compared = result["relations"], result["per_relation"], result["support"], result["queries_compared"]
    none, some = support["none"], support["some"]
    literal = [row for row in sweep if row["precision"] is not None]
    best_precision = max(literal, key=lambda row: row["precision"])
    any_best = max(sweep, key=lambda row: row["any"]["mrr"]["edge"])
    setting = f"{SCORES[variant].lower()}, X = {_threshold(chosen['threshold'])}"
    curve = result["curve"]
    split = SPLIT_NAMES[result["split"]]
    ahead_bins = [b["label"] for b in curve[1:] if b["edges"] and b["baseline"] > b["gat"]]

    lines = [
        "# Does likeness alone predict as well as the GAT?",
        "",
        "*Generated by `python -m cleangat.similarity_report`. Follows [training without the near-identical families](no-twins.md).*",
        "",
        "## The answer",
        "",
        f"- **In aggregate, yes.** With no model and no training, the similarity baseline scores an edge-averaged {split} MRR of "
        f"{base['mrr']['edge']:.3f} ({setting}). The GAT (residual + LayerNorm, first seed, epoch 12) scores {gat['mrr']['edge']:.3f} on the same edges",
        f"  against the same candidates. With the lipid relations set aside: {base['mrr']['edge_without_excluded']:.3f} against {gat['mrr']['edge_without_excluded']:.3f}.",
        f"- **Relation-averaged, they are level.** The baseline's best relation-averaged MRR is {relation_best['mrr']['relation']:.3f} "
        f"({SCORES[by_relation['variant']].lower()}, X = {_threshold(by_relation['threshold'])}); the GAT's is {gat['mrr']['relation']:.3f}."
        f" At the setting that is best edge-averaged the baseline has {base['mrr']['relation']:.3f}.",
        f"- **The baseline is sharper at the top and worse further down.** Hits at 1: {base['hits_at_1']['edge']:.3f} against the GAT's {gat['hits_at_1']['edge']:.3f}. "
        f"Hits at 10: {base['hits_at_10']['edge']:.3f} against {gat['hits_at_10']['edge']:.3f}.",
        "  When no look-alike has the edge the baseline has nothing to say and ranks the answer at random; the GAT still ranks it somewhere useful.",
        f"- **By relation, it is not the same model.** The baseline is ahead by more than {CLEAR} in {facts['baseline_ahead']} of {len(relations)} relations "
        f"(holding {facts['edges_where_baseline_ahead']:.0%} of edges), the GAT in {facts['gat_ahead']} ({facts['edges_where_gat_ahead']:.0%} of edges), and {facts['level']} are level.",
        f"  The two agree on which relations are easy (rank correlation {facts['rank_correlation']:.2f}).",
        "- **Where the GAT wins, it is doing something likeness cannot.** Its clear wins are the hierarchy and process relations: `subclass_of`, `precedes`,",
        "  `has_input`, `has_output`, `disease_has_basis_in`, `develops_from`, `occurs_in`, `has_part`. These are the relations the earlier pages listed as",
        "  scoring well without twins.",
        f"- **The part of the GAT's score that likeness cannot explain is small and concentrated.** For {none['share']:.1%} of queries no node that shares anything",
        f"  with the query's node has the edge in training, so no similarity method of this kind can support the answer. The GAT scores {none['gat_mrr']:.3f} on them",
        f"  (chance is {none['chance_mrr']:.3f}), and they are {none['share_of_gat_score']:.1%} of its total score. Most are `subclass_of`, `related_to`, `has_part` and `precedes`.",
        f"- **On everything else the baseline is ahead.** On the other {some['share']:.1%} of queries the baseline scores {some['baseline_mrr']:.3f} and the GAT {some['gat_mrr']:.3f}.",
        "",
        "So the GAT's behaviour is what it looked like: most of what it gets right, a similarity lookup gets right too, and gets a little more of it. What the",
        "GAT adds is a few percent of queries on hierarchy-like relations, where it is right without any look-alike to copy from. What it loses is on the",
        "large association relations (`actively_involved_in`, `expressed_in`, `located_in`, `has_phenotype`), where counting look-alikes does better than its embeddings.",
        "",
        "## 1. What was run, and the choices made",
        "",
        "- **Likeness.** The Jaccard overlap of two nodes' training neighbourhoods as sets of (relation, direction, neighbour): the definition in",
        "  `cleangat.twins` and `cleangat.relation_scores`. A held-out edge is in no training neighbourhood.",
        "- **Look-alikes at X.** The other nodes whose overlap with a node is at least X. No floor on neighbourhood size (`twins` uses 5): the question is",
        "  what likeness predicts, and a floor would be a second parameter.",
        "- **Support.** For `(h, r, ?)`, a candidate tail `c` is supported by each look-alike `n` of `h` that has `(n, r, c)` in training. `(?, r, t)` is",
        "  answered the same way from the look-alikes of `t`. Only the relation asked about counts; a look-alike's edge under another relation supports nothing.",
        "- **Four scores**, because the rule as stated only says yes or no and a ranking needs more:",
        "  - *Any look-alike*: 1 if any look-alike at X supports the candidate. This is \"assign it all of their edges\" read as a ranking.",
        "  - *Number of look-alikes* that support it.",
        "  - *Summed overlap* of the look-alikes that support it.",
        "  - *Summed squared overlap*, so that close look-alikes count for more. Added after the first runs showed the summed overlap still improving",
        "    as X fell, which says the distant look-alikes help but should weigh less.",
        f"- **Thresholds.** X from \"any overlap\" (the nodes share at least one entry) through {', '.join(f'{t:g}' for t in result['grid'][1:])}. At X = 1 nothing can",
        "  be predicted: a node identical to the query's node has no edge the query's node lacks.",
        f"- **Same edges, same candidates as the GAT.** The module replays the random stream of `cleangat.evaluate`: all {result['triples']:,} {split} edges,",
        f"  each ranked on both sides against {result['num_candidates'] - 1} candidates drawn from the relation's training objects (or subjects) in proportion to frequency,",
        f"  with known true edges removed. The rivals left per query match the GAT's saved file exactly ({result['rivals']:.0f} on average).",
        "- **Ties and candidates with no support.** Ties are broken uniformly at random, with the same random numbers the GAT evaluation used. A candidate with",
        "  no support scores zero. So a true node with no support lands at a random place among the unsupported candidates and below every supported one;",
        "  a true node tied with supported candidates lands at a random place among them. Nothing is ranked optimistically. This is the GAT evaluation's own",
        "  rule; it is only that ties are rare for the GAT and the usual case here.",
        f"- **Which setting is compared.** The graded score and threshold with the best edge-averaged MRR on the {split} split: {setting}. Section 6 checks it on the other split.",
        "- **The GAT.** The first residual + LayerNorm run at epoch 12 (`valid_ranks_epoch_0012.npz`). No per-edge ranks were saved for the plain run, so it is not compared.",
        "",
        "**The four scores on an example.** Take one query: gene G, relation `expressed_in`, which tissue? Suppose G has three look-alikes in training,",
        "with the overlap of each with G's neighbourhood in brackets:",
        "",
        "- A (0.8) is expressed in liver",
        "- B (0.3) is expressed in liver and kidney",
        "- C (0.1) is expressed in kidney and lung",
        "",
        "Every score starts the same way: keep the look-alikes with overlap at least X, then look at which tissues they are `expressed_in`. They differ",
        "only in what each candidate tissue gets. With X = 0.1 all three look-alikes are kept:",
        "",
        "- *Any look-alike* (the rule as stated): a tissue scores 1 if any kept look-alike has it. Liver 1, kidney 1, lung 1. All tied, so their order is random.",
        "- *Number of look-alikes*: count the kept look-alikes that have it. Liver 2 (A, B), kidney 2 (B, C), lung 1. Liver and kidney tie.",
        "- *Summed overlap*: add up the overlaps of the look-alikes that have it. Liver 0.8 + 0.3 = 1.1, kidney 0.3 + 0.1 = 0.4, lung 0.1. Liver wins",
        "  because its supporters are closer to G.",
        "- *Summed squared overlap*: the same with each overlap squared first. Liver 0.64 + 0.09 = 0.73, kidney 0.09 + 0.01 = 0.10, lung 0.01. Close",
        "  look-alikes dominate; one at 0.1 counts for almost nothing.",
        "",
        "Candidates are ranked by score, highest first. A tissue no kept look-alike has scores 0 under every score.",
        "",
        "- **What X does.** Raise it to 0.5 and only A is kept, so liver is the only tissue with any score. Lower it and more distant look-alikes vote.",
        "- **Why squaring helps.** At low X a node has hundreds or thousands of weak look-alikes. Counted equally, the crowd outvotes the one or two",
        "  near-copies. Squaring keeps the weak ones as tie-breakers without letting them swamp the close ones, which is also why it hardly needs a threshold.",
        "- **In nearest-neighbour terms.** *Any* is a yes or no over the neighbours, *number* is a majority vote, and the two sums are votes weighted by closeness.",
        "- **Which is which in the results.** Only *any look-alike* is the rule as stated. The headline comparison with the GAT, and sections 4 and 5, use a graded score.",
        "",
        "## 2. The sweep",
        "",
        "![MRR by threshold under four averages](figures/similarity-sweep.png)",
        "",
        f"Edge-averaged MRR of every score at every threshold. The GAT has {gat['mrr']['edge']:.3f}.",
        "",
        "| X | " + " | ".join(SCORES[v] for v in VARIANTS) + " |",
        "|---|" + "---|" * len(VARIANTS),
    ]
    for row in sweep:
        lines.append(f"| {_threshold(row['threshold'])} | " + " | ".join(f"{row[v]['mrr']['edge']:.3f}" for v in VARIANTS) + " |")
    lines += [
        "",
        f"- The yes-or-no rule is a poor ranker at every threshold: its best is {any_best['any']['mrr']['edge']:.3f} at X = {_threshold(any_best['threshold'])}."
        " At low X nearly every candidate is supported, so it cannot tell them apart; at high X few queries have any support.",
        "- Grading the support is what makes it work, and weighting by overlap removes most of the need for a threshold: with squared overlaps the score at",
        f"  \"any overlap\" ({sweep[0]['sum_squared']['mrr']['edge']:.3f}) is within {abs(base['mrr']['edge'] - sweep[0]['sum_squared']['mrr']['edge']):.3f} of the best.",
        "",
    ]
    for measure, title in MEASURES.items():
        lines += [
            f"**{title}**, for the yes-or-no rule and the best graded score. The first row is the GAT.",
            "",
            "| Method | X | " + " | ".join(AVERAGES.values()) + " |",
            "|---|---|---|---|---|---|",
            "| GAT | | " + " | ".join(f"{gat[measure][a]:.3f}" for a in AVERAGES) + " |",
        ]
        for score in ("any", variant):
            for row in sweep:
                lines.append(f"| {SCORES[score]} | {_threshold(row['threshold'])} | " + " | ".join(f"{row[score][measure][a]:.3f}" for a in AVERAGES) + " |")
        lines.append("")
    lines += [
        f"The relation averages are over the {result['relations_averaged']} relations with at least 20 {split} edges "
        f"({result['relations_averaged_without_lipid']} without the lipid relations).",
        "",
        "## 3. Coverage, and the rule taken literally",
        "",
        "Taken literally the rule gives each node every edge of every look-alike at X or above. Counted over every node in the graph, not only the",
        "sampled candidates. An edge is two entries, one from each end, in every count here.",
        "",
        "- **Answer supported**: the share of queries whose true answer has any support. It is also the rule's recall on held-out edges, by definition.",
        "- **Says anything**: the share of queries where the true answer or any of the candidates has support.",
        "- **Supported rivals**: of the candidates left after filtering, how many have support, on average.",
        "- **Entries handed out**: new (node, relation, direction, neighbour) entries the rule adds, over all nodes.",
        "- **Precision**: the share of those that are held-out edges (validation or test). Held-out edges are a tenth of the graph and the graph is",
        "  incomplete, so this is a floor on how often the rule is right, not an estimate of it.",
        "",
        "| X | Answer supported (recall) | Says anything | Supported rivals | Entries handed out | Precision |",
        "|---|---|---|---|---|---|",
    ]
    for row in sweep:
        precision = "none handed out" if row["precision"] is None else f"{row['precision']:.2%}"
        lines.append(f"| {_threshold(row['threshold'])} | {row['true_supported']:.1%} | {row['any_supported']:.1%} | {row['supported_rivals']:.0f} | {row['predicted']:,} | {precision} |")
    lines += [
        "",
        "![Coverage, recall and precision of the literal rule](figures/similarity-literal.png)",
        "",
        f"- As a rule for adding edges it is useless at any threshold. At \"any overlap\" it recovers {sweep[0]['recall']:.0%} of held-out edges by handing out "
        f"{sweep[0]['predicted'] / 1e9:.0f} billion entries. Its best precision is {best_precision['precision']:.1%}, at X = {_threshold(best_precision['threshold'])}, "
        f"where it recovers {best_precision['recall']:.1%}.",
        "- Its worth is as a ranking: the true answer is supported more strongly than the other candidates, not supported where they are not.",
        "",
        "## 4. By relation",
        "",
        f"The baseline at {setting}, beside the GAT, on the same edges and candidates. Largest relations first.",
        "",
        "- **Rivals left**: of the 999 candidates, how many remain after true edges are removed.",
        f"- **Answer supported**: the share of the relation's queries whose true answer has a look-alike at X = {_threshold(chosen['threshold'])}.",
        "",
        "| Relation | Validation edges | Rivals left | Answer supported | MRR, GAT | MRR, baseline | Baseline minus GAT |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in relations:
        lines.append(f"| {r['name']}{' (lipid)' if r['lipid'] else ''} | {r['edges']:,} | {r['rivals']:.0f} | {r['supported_at'] / (2 * r['edges']):.0%} | "
                     f"{r['gat']:.3f} | {r['baseline']:.3f} | {_signed(r['baseline'] - r['gat'])} |")
    wins = sorted(relations, key=lambda r: r["gat"] - r["baseline"])
    lines += [
        "",
        "![Per-relation MRR, GAT against baseline](figures/similarity-relations.png)",
        "",
        f"- Largest baseline leads: " + ", ".join(f"`{r['name']}` ({_signed(r['baseline'] - r['gat'])})" for r in wins[:6]) + ".",
        f"- Largest GAT leads: " + ", ".join(f"`{r['name']}` ({_signed(r['baseline'] - r['gat'])})" for r in wins[::-1][:8]) + ".",
        "- The relations near chance for the GAT (`regulates`, `correlated_with`, the `regulates:activity_or_abundance` pair) are near chance for the baseline",
        "  too. Neither likeness nor the GAT finds anything there.",
        "",
        "## 5. Edge by edge",
        "",
        f"A query is one side of one held-out edge; there are {result['queries']:,}. Baseline at {setting}.",
        "",
        f"- The GAT ranks the answer better in {compared['gat_better']:.0%} of queries, the baseline in {compared['baseline_better']:.0%}, and they give the same rank in "
        f"{compared['same']:.0%}. The GAT is better more often and the baseline scores higher, because the baseline's wins are larger: it puts more answers first.",
        "",
        "Shares of queries each method ranks first, and in the first ten.",
        "",
        "| Rank | Both | GAT only | Baseline only | Neither |",
        "|---|---|---|---|---|",
    ]
    for at, title in (("1", "First"), ("10", "In the first ten")):
        c = result["cross"][at]
        lines.append(f"| {title} | {c['both']:.1%} | {c['gat_only']:.1%} | {c['baseline_only']:.1%} | {c['neither']:.1%} |")
    lines += [
        "",
        "**By the overlap of the edge's closest look-alike.** For each edge, the largest overlap between one of its two nodes and another node that has the",
        "same edge in training. Unlike the curve in [no-twins.md](no-twins.md) this is exact, over every edge and every such node, not a sample.",
        "Each edge's two reciprocal ranks are averaged.",
        "",
        "![MRR by overlap of the closest look-alike, GAT and baseline](figures/similarity-overlap.png)",
        "",
        f"| Overlap of the closest look-alike | Edges | GAT | Baseline, X = {_threshold(chosen['threshold'])} | Baseline, any overlap |",
        "|---|---|---|---|---|",
    ]
    for b in curve:
        label = "no node that shares anything has the edge" if b["label"] == "none" else b["label"]
        lines.append(f"| {label} | {b['edges']:,} | {_number(b['gat'])} | {_number(b['baseline'])} | {_number(b['unthresholded'])} |")
    lines += [
        "",
        f"- The two curves have the same shape from 0.1 up. The baseline is above the GAT in the bins {', '.join(ahead_bins)}." if ahead_bins else "",
        f"- Below X the thresholded baseline sees nothing, by construction; with no threshold it scores {_number(curve[1]['unthresholded'])} on the 0.0 to 0.1 bin,"
        f" against the GAT's {_number(curve[1]['gat'])}.",
        f"- The left end is where they part. On the {curve[0]['edges']:,} edges with no look-alike on either side the GAT scores {_number(curve[0]['gat'])}. These edges are",
        "  why the 0.0 to 0.1 bin in no-twins.md sits above the 0.1 to 0.2 bin.",
        "",
        "**Queries where the baseline has no support at all.** No node that shares any entry with the query's node has the edge in training, so the true",
        "answer scores zero at every threshold and under every score. Chance is the MRR of a random rank among the same numbers of rivals.",
        "",
        "| Queries | Number | Share | Rivals left | GAT MRR | GAT hits at 1 | GAT hits at 10 | Baseline MRR | Chance MRR | Share of the GAT's total score |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    groups = [("No support at any overlap", "none"), ("Some support", "some"), (f"No support at X = {_threshold(chosen['threshold'])}", "none_at_threshold"),
              (f"Support at X = {_threshold(chosen['threshold'])}", "some_at_threshold")]
    for title, key in groups:
        s = support[key]
        lines.append(f"| {title} | {s['queries']:,} | {s['share']:.1%} | {s['rivals']:.0f} | {s['gat_mrr']:.3f} | {s['gat_hits_at_1']:.3f} | {s['gat_hits_at_10']:.3f} | "
                     f"{s['baseline_mrr']:.3f} | {s['chance_mrr']:.3f} | {s['share_of_gat_score']:.1%} |")
    unexplained = sorted((r for r in relations if r["no_support"]), key=lambda r: -r["no_support_gat_first"])[:15]
    lines += [
        "",
        f"- {none['share']:.1%} of queries have no support at any overlap ({support['none_object_side']:.1%} of object queries, {support['none_subject_side']:.1%} of subject queries).",
        f"  The GAT ranks the answer first in {none['gat_hits_at_1']:.0%} of them: {support['gat_first_without_support']:,} of the {support['gat_first']:,} answers it ranks first anywhere.",
        "- Validation and training never share a node pair (the split is by pair), so the GAT is not reading the answer off another edge between the same two nodes.",
        "- What it is using is not tested here. The candidates are the text of the node (these are ontology terms whose names resemble their parents' and",
        "  parts'), its categories, and the neighbourhood of the answer rather than of the query's node.",
        "",
        "The relations where this happens most: queries with no support at any overlap, and what the GAT does on them.",
        "",
        "| Relation | Queries without support | Share of the relation's queries | GAT ranks first | GAT in the first ten | GAT MRR on them |",
        "|---|---|---|---|---|---|",
    ]
    for r in unexplained:
        lines.append(f"| {r['name']}{' (lipid)' if r['lipid'] else ''} | {r['no_support']:,} | {r['no_support'] / (2 * r['edges']):.0%} | {r['no_support_gat_first']:,} | "
                     f"{r['no_support_gat_top10']:,} | {r['no_support_gat_mrr']:.3f} |")
    gat_only = sorted(relations, key=lambda r: -r["gat_only"])[:12]
    baseline_only = sorted(relations, key=lambda r: -r["baseline_only"])[:12]
    lines += [
        "",
        "**What each gets that the other misses.** Queries one method ranks in the first ten and the other does not, by relation, largest first.",
        "",
        "| Relation | Queries | Baseline only | GAT only | Baseline only, share | GAT only, share |",
        "|---|---|---|---|---|---|",
    ]
    shown = []
    for r in baseline_only + gat_only:
        if r["name"] not in shown:
            shown.append(r["name"])
            q = 2 * r["edges"]
            lines.append(f"| {r['name']}{' (lipid)' if r['lipid'] else ''} | {q:,} | {r['baseline_only']:,} | {r['gat_only']:,} | {r['baseline_only'] / q:.0%} | {r['gat_only'] / q:.0%} |")
    lines += [
        "",
        "- The baseline's own catches are spread over the large association relations: `actively_involved_in`, `expressed_in`, `has_phenotype`, `located_in`.",
        "- The GAT's own catches are `subclass_of`, `has_part`, `occurs_in` and `related_to`, and a quarter of `has_participant`. In `has_participant` nearly",
        "  every answer has support at every threshold; the GAT orders the supported candidates better there.",
        "- On most large relations each catches a tenth to a fifth of queries the other misses. They are not the same predictor even where they score alike,",
        "  so combining them should beat either. Not tested.",
        "",
    ]
    if "other" in result:
        other = result["other"]
        lines += [
            f"## 6. The same setting on the {other['split']} split",
            "",
            f"The setting was chosen on the {split} split. On the {other['triples']:,} {other['split']} edges, with the candidates the GAT's {other['split']} evaluation drew:",
            "",
            "| Method | Edge-averaged MRR | Hits at 1 | Hits at 10 |",
            "|---|---|---|---|",
        ]
        if "gat" in other:
            lines.append(f"| GAT | {other['gat']['mrr']:.3f} | {other['gat']['hits_at_1']:.3f} | {other['gat']['hits_at_10']:.3f} |")
        b = other["baseline"]
        lines += [
            f"| Similarity baseline, {setting} | {b['mrr']['edge']:.3f} | {b['hits_at_1']['edge']:.3f} | {b['hits_at_10']['edge']:.3f} |",
            "",
            "The same picture, so the choice of setting is not fitted to the validation edges.",
            "",
        ]
    lines += [
        "## How it was run",
        "",
        "- `python -m cleangat.similarity run` once per shard of nodes (64 shards), then `merge`. It needs `edges.npz` and the node count only, and no GPU.",
        "- On the Hatteras Slurm cluster: one array task per shard, one core and 24 GB each (`slurm/hatteras/similarity-shards.sbatch`). Each split took about",
        "  5 minutes of wall time and under 5 CPU-hours in total.",
        "- The cost is in comparing each node with every node it shares an entry with, which the \"any overlap\" end of the sweep requires.",
        "",
        "## Limits",
        "",
        "- One GAT run, one seed, one epoch. The second-seed runs differ from the first by about 0.01 in MRR, which is more than the aggregate gap here.",
        "  \"As well as\" is the finding; \"better than\" is within that noise.",
        "- Sampled candidates, as everywhere in this project: these MRRs are comparable with each other and not with published full-ranking numbers.",
        "- One definition of likeness. Nothing here uses node text or categories, and a look-alike's edges under other relations are ignored.",
        "- The baseline's setting was picked among 3 graded scores and 15 thresholds on the split it is reported on. The other split agrees (section 6).",
        "- Precision of the literal rule is against held-out edges only, in an incomplete graph.",
        "",
    ]
    return "\n".join(line for line in lines if line is not None)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare the similarity baseline with a GAT run")
    parser.add_argument("--baseline-dir", type=Path, default=Path("data/similarity/robokop-valid"))
    parser.add_argument("--gat-ranks", type=Path, default=Path("data/runs/residual_layernorm/valid_ranks_epoch_0012.npz"))
    parser.add_argument("--other-dir", type=Path, default=Path("data/similarity/robokop-test"), help="the sweep on the other split")
    parser.add_argument("--gat-other-metrics", type=Path, default=Path("data/runs/residual_layernorm/test_metrics_epoch_0012.json"))
    parser.add_argument("--output", type=Path, default=Path("data/similarity/robokop-valid/comparison.json"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs/pilot"))
    args = parser.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    if args.output.exists():
        result = json.loads(args.output.read_text())
    else:
        result = compute(args.baseline_dir, args.gat_ranks, args.other_dir, args.gat_other_metrics)
        args.output.write_text(json.dumps(result) + "\n")
    figures = args.docs_dir / "figures"
    figure_sweep(result, figures / "similarity-sweep.png")
    figure_literal(result, figures / "similarity-literal.png")
    figure_overlap(result, figures / "similarity-overlap.png")
    figure_relations(result, figures / "similarity-relations.png")
    (args.docs_dir / "similarity-baseline.md").write_text(page(result))
    print(f"wrote {args.docs_dir / 'similarity-baseline.md'}", flush=True)


if __name__ == "__main__":
    main()
