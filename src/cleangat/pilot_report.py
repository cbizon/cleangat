"""The numbers and figures behind the pilot write-up.

Reads a scored pilot (blind store, labels, key, scores) and writes, for the
supplement pages under docs/pilot/:

  - per-unit distributions of each measure by kind of unit (real channel,
    rotated direction, random-initialisation channel);
  - for each duplicate pair, the two labels' rule parts against each other;
  - the text reference against the label, unit by unit;
  - the replacement test: each label against its own shuffle;
  - worked examples: the strongest nodes of a few units with their values and
    what the rule says about them;
  - how alike a unit's strongest 200 nodes are, against 200 nodes drawn at
    random and 200 drawn at random with the same node types.

Nothing here is used by labelling or scoring. It re-derives what it plots from
the label files, so a figure can be traced to the calculation that made it.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.dossier import TOP
from cleangat.families import effective_families, family_labels
from cleangat.features import GraphFacts, build_graph_facts
from cleangat.replace import fit_mask
from cleangat.rules import predict, terms
from cleangat.score import load_labels, type_values
from cleangat.units import Unit, load_key

KINDS = ("channel", "rotated", "random_init")  # the kinds in the pilot, and the ones a labeller writes rules for
ALL_KINDS = KINDS + ("type_shuffled",)  # the second pass added a control with nothing in it beyond node type
KIND_NAMES = {"channel": "Real channel", "rotated": "Random blend", "random_init": "Untrained channel", "type_shuffled": "Type-shuffled"}
COLOURS = {"channel": "#257de0", "rotated": "#f47230", "random_init": "#00b894", "type_shuffled": "#8a8a8a"}
MODEL_NAMES = {"residual_layernorm": "Model with residual + LayerNorm", "plain": "Plain model"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def likeness(nodes: np.ndarray, facts: GraphFacts, text: np.ndarray) -> dict:
    """How alike a set of nodes is: four numbers that need no label and no rule.

    ``cosine`` is the mean cosine between the text embeddings of every pair;
    ``largest_source`` the share of the set from its commonest source
    vocabulary; ``families`` the effective number of near-duplicate families
    (``families.effective_families``), which falls as the set becomes one
    repeated thing; ``degree_spread`` the standard deviation of log(1 + degree)
    across the set, which falls when the nodes are alike in how connected
    they are, whatever they are about.
    """
    embedding = np.asarray(text[nodes], dtype=np.float32)
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    embedding = embedding / np.where(norms > 0, norms, 1.0)
    cosine = embedding @ embedding.T
    n = len(nodes)
    _, counts = np.unique(facts.nodes.prefixes[nodes], return_counts=True)
    labels = family_labels(nodes, text, facts.nodes.categories, facts.nodes.names)
    return {"cosine": float((cosine.sum() - n) / (n * (n - 1))), "largest_source": float(counts.max() / n),
            "families": effective_families(labels), "degree_spread": float(np.log1p(facts.degree[nodes]).std())}


def type_matched(nodes: np.ndarray, pool: np.ndarray, types: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """As many nodes from ``pool`` as ``nodes`` holds, drawn at random with the same count of each node type."""
    out = []
    for t, count in zip(*np.unique(types[nodes], return_counts=True)):
        candidates = pool[types[pool] == t]
        out.append(rng.choice(candidates, size=count, replace=False))
    return np.concatenate(out)


def top_nodes(z: np.ndarray, pool: np.ndarray, sign: int, count: int = TOP) -> np.ndarray:
    """The ``count`` nodes of ``pool`` strongest towards a pole: what a dossier lists."""
    return pool[np.argsort(-sign * z[pool], kind="stable")[:count]]


def top_against_random(units: dict[tuple[int, int], Unit], store: Path, facts: GraphFacts, text: np.ndarray,
                       fit: np.ndarray, seed: int = 0) -> list[dict]:
    """For each unit and pole: its strongest 200, 200 at random, and 200 at random with the same types."""
    rng = np.random.default_rng(seed)
    types = facts.nodes.primary_type
    rows = []
    for (layer, index), unit in sorted(units.items()):
        if unit.duplicate_of is not None:
            continue
        z = np.asarray(np.load(store / f"layer_{layer}.npy", mmap_mode="r")[index], dtype=np.float64)
        pool = np.flatnonzero(fit)
        for pole, sign in (("positive", 1), ("negative", -1)):
            top = top_nodes(z, pool, sign)
            rows.append({
                "layer": layer, "index": index, "kind": unit.kind, "model": unit.model, "pole": pole,
                "top": likeness(top, facts, text),
                "random": likeness(rng.choice(pool, size=len(top), replace=False), facts, text),
                "type_matched": likeness(type_matched(top, pool, types, rng), facts, text),
            })
    return rows


def rule_part(label: dict, facts: GraphFacts, z: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """What a label adds to node type at every node: its prediction minus the per-type fit."""
    return predict(label, facts, z, fit).values - type_values(facts, z, fit)


def duplicate_pairs(units: dict[tuple[int, int], Unit], labels: dict[tuple[int, int], dict], store: Path,
                    facts: GraphFacts, fit: np.ndarray, sample: int = 4000, seed: int = 0) -> list[dict]:
    """Both labels of each duplicated unit, as rule parts at the same sampled nodes, with their correlation over all nodes."""
    shown = np.sort(np.random.default_rng(seed).choice(facts.nodes.num_nodes, min(sample, facts.nodes.num_nodes), replace=False))
    out = []
    for (layer, index), unit in sorted(units.items()):
        if unit.duplicate_of is None:
            continue
        z = np.asarray(np.load(store / f"layer_{layer}.npy", mmap_mode="r")[index], dtype=np.float64)
        first = rule_part(labels[(layer, unit.duplicate_of)], facts, z, fit)
        second = rule_part(labels[(layer, index)], facts, z, ~fit if unit.flipped else fit)
        out.append({
            "layer": layer, "original": unit.duplicate_of, "copy": index, "model": unit.model,
            "arm": "complementary half" if unit.flipped else "same half",
            "correlation": float(np.corrcoef(first, second)[0, 1]),
            "first": first[shown].round(4).tolist(), "second": second[shown].round(4).tolist(),
            "texts": [{pole: (label.get(pole) or {}).get("text") for pole in ("positive", "negative")}
                      for label in (labels[(layer, unit.duplicate_of)], labels[(layer, index)])],
        })
    return out


def example(unit: Unit, label: dict, record: dict, store: Path, facts: GraphFacts, fit: np.ndarray,
            rows: int = 12, sample: int = 3000, seed: int = 0) -> dict:
    """One unit laid out: its strongest nodes with their values and the rule's, and a sample across its range.

    Nodes come from the held-out half, which the labeller never saw, so the
    table shows the rule predicting, not being fitted.
    """
    z = np.asarray(np.load(store / f"layer_{unit.layer}.npy", mmap_mode="r")[unit.index], dtype=np.float64)
    unit_fit = ~fit if unit.flipped else fit
    prediction = predict(label, facts, z, unit_fit)
    type_fit = type_values(facts, z, unit_fit)
    held = np.flatnonzero(~unit_fit)
    nodes = facts.nodes

    def listed(order: np.ndarray) -> list[dict]:
        return [{"name": str(nodes.names[n])[:70], "type": nodes.type_names[nodes.primary_type[n]], "value": round(float(z[n]), 2),
                 "type_alone": round(float(type_fit[n]), 2), "label": round(float(prediction.values[n]), 2)} for n in order[:rows]]

    shown = np.random.default_rng(seed).choice(held, min(sample, len(held)), replace=False)
    return {
        "layer": unit.layer, "index": unit.index, "kind": unit.kind, "model": unit.model, "source_channel": unit.channel,
        "verdict": label.get("verdict"), "texts": {pole: (label.get(pole) or {}).get("text") for pole in ("positive", "negative")},
        "rules": {pole: (label.get(pole) or {}).get("rule") for pole in ("positive", "negative")},
        "type_only_r2": record["type_only_r2"], "held_out_r2": record["held_out_r2"], "added_r2": record["added_r2"],
        "precision": {pole: stats["precision_at_top"] for pole, stats in record["precision"].items()},
        "pole_added_r2": record["pole_added_r2"],
        "highest": listed(held[np.argsort(-z[held])]), "lowest": listed(held[np.argsort(z[held])]),
        "sample_value": z[shown].round(3).tolist(), "sample_label": prediction.values[shown].round(3).tolist(),
        "histogram": np.histogram(z, bins=80)[0].tolist(), "histogram_edges": [float(z.min()), float(z.max())],
    }


def pick_examples(records: list[dict]) -> list[tuple[int, int]]:
    """For each kind of unit: the one whose label adds most to node type, and the one at the median. No other choosing."""
    chosen = []
    for kind in KINDS:
        group = sorted((r for r in records if r["kind"] == kind and r["duplicate_of"] is None), key=lambda r: r["added_r2"])
        chosen += [(group[-1]["layer"], group[-1]["channel"]), (group[len(group) // 2]["layer"], group[len(group) // 2]["channel"])]
    return chosen


def compute(inputs_dir: Path, store: Path, labels_dir: Path, key_path: Path, scores_path: Path, seed: int = 0) -> dict:
    facts = build_graph_facts(inputs_dir)
    text = np.load(inputs_dir / "text_embeddings.npy", mmap_mode="r")
    fit = fit_mask(facts.nodes.num_nodes, seed)
    units = load_key(key_path)
    labels = {(label["layer"], label["channel"]): label for label in load_labels(labels_dir)}
    records = json.loads(scores_path.read_text())["units"]
    by_unit = {(r["layer"], r["channel"]): r for r in records}
    return {
        "likeness": top_against_random(units, store, facts, text, fit, seed),
        "duplicates": duplicate_pairs(units, labels, store, facts, fit, seed=seed),
        "examples": [example(units[name], labels[name], by_unit[name], store, facts, fit, seed=seed) for name in pick_examples(records)],
    }


# --------------------------------------------------------------------------- figures


def _style(ax, grid: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _strip(ax, groups: list[tuple[str, list[float], str]], rng: np.random.Generator, log: bool = False) -> None:
    """One dot per unit in a column per group, with the group's median as a line and a number."""
    for x, (name, values, colour) in enumerate(groups):
        values = np.asarray(values, dtype=np.float64)
        ax.scatter(x + rng.uniform(-0.18, 0.18, len(values)), values, s=34, color=colour, alpha=0.75, edgecolor="white", linewidth=0.8, zorder=3)
        median = float(np.median(values))
        ax.hlines(median, x - 0.3, x + 0.3, color=INK, linewidth=2, zorder=4)
        ax.annotate(f"{median:.0f}" if log and median >= 10 else f"{median:.2f}", (x + 0.33, median), fontsize=9, color=INK, va="center")
    ax.set_xticks(range(len(groups)), [f"{name}\nn={len(values)}" for name, values, _ in groups], fontsize=8.5, color=INK)
    ax.set_xlim(-0.6, len(groups) - 0.2)
    if log:
        from matplotlib.ticker import ScalarFormatter

        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.minorticks_off()
    _style(ax)


def unit_measures(record: dict) -> dict[str, float]:
    poles = record["precision"].values()
    return {
        "added_r2": record["added_r2"],
        "precision": max((p["precision_at_top"] for p in poles), default=0.0),
        "lift": max((p["lift"] for p in poles), default=1.0),
        "probe_r2": record["text_probe"]["r2"],
    }


def figure_distributions(records: list[dict], out: Path) -> None:
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    measures = [("added_r2", "What the label adds to node type (held-out R²)", False),
                ("precision", "Precision against the strongest 1% of nodes, the unit's better pole (chance is 0.01)", False),
                ("lift", "Precision inside the pole's node types, as a multiple of chance, better pole (log scale)", True)]
    fig, axes = plt.subplots(len(measures), 2, figsize=(11, 12), sharey="row")
    for row, (measure, title, log) in enumerate(measures):
        for column, model in enumerate(MODEL_NAMES):
            groups = []
            for kind in ALL_KINDS:
                values = [unit_measures(r)[measure] for r in records if r["kind"] == kind and r["model"] == model and r["duplicate_of"] is None]
                if values:
                    groups.append((KIND_NAMES[kind].replace(" ", "\n"), [max(v, 0.05) for v in values] if log else values, COLOURS[kind]))
            _strip(axes[row, column], groups, rng, log)
            axes[row, column].set_title(f"{title}\n{MODEL_NAMES[model]}" if column == 0 else f"\n{MODEL_NAMES[model]}",
                                        fontsize=10, color=INK, loc="left")
    fig.suptitle("Each dot is one unit. The line is the group's median.", fontsize=11, color=MUTED, x=0.07, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def principal_rows(records: list[dict]) -> list[dict]:
    """One row per labelled principal direction: its rank in its layer (1 is the largest) and what its label reached."""
    return [{"model": r["model"], "trained": r["kind"] == "principal", "rank": r["source_channel"] + 1, "type_only_r2": r["type_only_r2"],
             "added_r2": r["added_r2"], "text_after_label": r["text_probe"]["added_to_label"]}
            for r in records if r["kind"] in ("principal", "principal_random_init")]


def _cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def _pole_precision(record: dict, pole: str) -> str:
    scored = record["precision"].get(pole)
    return f"{100 * scored['precision_at_top']:.0f}%" if scored and scored["judged_on"] else "–"


def principal_markdown(labels: dict[tuple[int, int], dict], records: list[dict]) -> str:
    """Every labelled principal direction by model, layer and rank, with the label in words and its scores.

    The sign of a principal direction is arbitrary, so "high end" and "low end"
    are the two ends as the labeller saw them, not a property of the model.
    """
    lines = ["# The labels of the principal directions", "",
             "Generated by `python -m cleangat.pilot_report --principal SCORES --principal-labels LABELS_DIR`; do not edit.",
             "Back to [labelling principal directions](principal-directions-labelled.md).", "",
             "- One row per principal direction. Rank 1 is the largest direction of its layer.",
             "- The sign of a direction is arbitrary, so which end is called high is too.",
             "- **Type** is the held-out R² of node type alone. **Label adds** is what the label adds to that.",
             "  **Text adds** is what a linear read of the text embedding adds after the label.",
             "- **Precision** is against the strongest 1% of nodes at each end, high end then low end; chance is 1%.",
             "  A dash means that end had no rule or could not be scored.",
             "- The full text for each end is under each table."]
    for model, model_name in MODEL_NAMES.items():
        for trained, heading in ((True, "trained"), (False, "untrained")):
            kind = "principal" if trained else "principal_random_init"
            for layer in sorted({r["layer"] for r in records}):
                rows = sorted((r for r in records if r["kind"] == kind and r["model"] == model and r["layer"] == layer),
                              key=lambda r: r["source_channel"])
                if not rows:
                    continue
                lines += ["", f"## {model_name}, {heading}, layer {layer}", "",
                          "| Rank | What it is | Verdict | Type | Label adds | Text adds | Precision |", "|---|---|---|---|---|---|---|"]
                for r in rows:
                    label = labels[(r["layer"], r["channel"])]
                    lines.append(f"| {r['source_channel'] + 1} | {_cell(label['summary'])} | {r['verdict']} | {r['type_only_r2']:.2f} | "
                                 f"{r['added_r2']:+.2f} | {r['text_probe']['added_to_label']:+.2f} | "
                                 f"{_pole_precision(r, 'positive')} / {_pole_precision(r, 'negative')} |")
                lines += ["", "<details><summary>Full text for each end</summary>", ""]
                for r in rows:
                    label = labels[(r["layer"], r["channel"])]
                    lines.append(f"- **Rank {r['source_channel'] + 1}**")
                    for pole, name in (("positive", "High end"), ("negative", "Low end")):
                        verdict = (label.get("pole_verdicts") or {}).get(pole)
                        text = _cell(label[pole]["text"]) if label.get(pole) else "no rule"
                        lines.append(f"  - {name}{f' ({verdict})' if verdict else ''}: {text}")
                lines += ["", "</details>"]
    return "\n".join(lines) + "\n"


def figure_principal(records: list[dict], out: Path) -> None:
    """Principal directions by rank: what the label adds to node type, and what the text still adds after the label."""
    import matplotlib.pyplot as plt

    rows = principal_rows(records)
    series = [(True, "Trained model", "#7b4fd6"), (False, "Untrained model", COLOURS["random_init"])]
    measures = [("added_r2", "What the label adds to node type (held-out R²)"),
                ("text_after_label", "What the text embedding still adds after the label (R²)")]
    fig, axes = plt.subplots(len(measures), 2, figsize=(11, 8), sharey="row", sharex=True)
    for row, (measure, title) in enumerate(measures):
        for column, model in enumerate(MODEL_NAMES):
            ax = axes[row, column]
            for trained, name, colour in series:
                chosen = [r for r in rows if r["model"] == model and r["trained"] == trained]
                ax.scatter([r["rank"] for r in chosen], [r[measure] for r in chosen], s=38, color=colour, alpha=0.8,
                           edgecolor="white", linewidth=0.8, zorder=3, label=name)
            if measure == "added_r2":
                for kind in ("channel", "rotated"):
                    values = [r["added_r2"] for r in records if r["kind"] == kind and r["model"] == model]
                    if values:
                        median = float(np.median(values))
                        ax.axhline(median, color=COLOURS[kind], linewidth=1.2, linestyle="--", zorder=2)
                        ax.annotate(f"{KIND_NAMES[kind].lower()}, median {median:.2f}", (16.4, median), fontsize=8, color=COLOURS[kind],
                                    va="bottom" if kind == "channel" else "top", ha="right")
            ax.set_title(f"{title}\n{MODEL_NAMES[model]}" if column == 0 else f"\n{MODEL_NAMES[model]}", fontsize=10, color=INK, loc="left")
            ax.set_xticks(range(1, 17, 3))
            if row == len(measures) - 1:
                ax.set_xlabel("Rank of the principal direction in its layer (1 is the largest)", fontsize=9, color=MUTED)
            _style(ax)
    axes[0, 1].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("Each dot is one principal direction of one layer.", fontsize=11, color=MUTED, x=0.07, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def figure_duplicates(pairs: list[dict], out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2))
    ordered = sorted(pairs, key=lambda p: (p["arm"] != "same half", -p["correlation"]))
    for ax, pair in zip(axes.ravel(), ordered):
        ax.scatter(pair["first"], pair["second"], s=9, color=COLOURS["channel"], alpha=0.35, linewidth=0)
        ax.set_title(f"{pair['layer']}:{pair['original']} and {pair['layer']}:{pair['copy']} ({pair['arm']})\nr = {pair['correlation']:.2f}",
                     fontsize=10, color=INK, loc="left")
        ax.set_xlabel("first label: what it adds to node type", fontsize=8, color=MUTED)
        ax.set_ylabel("second label", fontsize=8, color=MUTED)
        _style(ax, "both")
    fig.suptitle("Two labels of the same unit. Each dot is one node (4,000 sampled); r is over all 316,952.", fontsize=11, color=MUTED, x=0.05, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def figure_text(records: list[dict], out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.6))
    for kind in KINDS:
        group = [r for r in records if r["kind"] == kind and r["duplicate_of"] is None]
        left.scatter([r["held_out_r2"] for r in group], [r["text_probe"]["r2"] for r in group], s=36, color=COLOURS[kind], alpha=0.8,
                     edgecolor="white", linewidth=0.8, label=f"{KIND_NAMES[kind]} (n={len(group)})", zorder=3)
    left.plot([0, 0.85], [0, 0.85], color=MUTED, linewidth=1, linestyle="--")
    left.annotate("equal", (0.74, 0.76), fontsize=8, color=MUTED, rotation=38)
    left.set_xlabel("held-out R² of the label (node type + rule)", fontsize=9, color=MUTED)
    left.set_ylabel("held-out R² of the text reference (node type + text)", fontsize=9, color=MUTED)
    left.set_title("Text against label, one dot per unit", fontsize=11, color=INK, loc="left")
    left.legend(frameon=False, fontsize=9, loc="lower right")
    _style(left, "both")

    ordered = sorted((r for r in records if r["duplicate_of"] is None), key=lambda r: r["text_probe"]["label_then_probe_r2"])
    x = np.arange(len(ordered))
    type_only = np.array([r["type_only_r2"] for r in ordered])
    label = np.array([r["held_out_r2"] for r in ordered])
    both = np.array([r["text_probe"]["label_then_probe_r2"] for r in ordered])
    right.bar(x, type_only, width=0.8, color="#b8b8b8", label="node type alone")
    right.bar(x, np.maximum(label - type_only, 0), bottom=type_only, width=0.8, color=COLOURS["channel"], label="added by the label")
    right.bar(x, np.maximum(both - label, 0), bottom=np.maximum(label, type_only), width=0.8, color=COLOURS["rotated"], label="added by text, after the label")
    right.set_xlabel(f"the {len(ordered)} units, sorted by the total", fontsize=9, color=MUTED)
    right.set_ylabel("share of the unit explained on held-out nodes (R²)", fontsize=9, color=MUTED)
    right.set_title("What explains each unit", fontsize=11, color=INK, loc="left")
    right.set_xticks([])
    right.set_ylim(0, 1)
    right.legend(frameon=False, fontsize=9, loc="upper left")
    _style(right)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def figure_replacement(scores: dict[str, list[dict]], out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharex=True, sharey=True)
    for ax, (model, records) in zip(axes, scores.items()):
        replaced = [r for r in records if "replacement" in r]
        shuffled = np.array([r["replacement"]["shuffled"]["kl"] for r in replaced])
        label = np.array([r["replacement"]["label"]["kl"] for r in replaced])
        z = np.array([r["replacement_contrasts"]["shuffled-label"]["delta"] / r["replacement_contrasts"]["shuffled-label"]["se"] for r in replaced])
        for mask, colour, name in ((z >= 3, COLOURS["channel"], "label is closer (z ≥ 3)"), (np.abs(z) < 3, "#9c9c9c", "no clear difference"),
                                   (z <= -3, COLOURS["rotated"], "shuffle is closer (z ≤ −3)")):
            ax.scatter(shuffled[mask], label[mask], s=40, color=colour, edgecolor="white", linewidth=0.8, label=f"{name}: {int(mask.sum())}", zorder=3)
        low, high = min(shuffled.min(), label.min()) * 0.7, max(shuffled.max(), label.max()) * 1.4
        ax.plot([low, high], [low, high], color=MUTED, linewidth=1, linestyle="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(MODEL_NAMES[model], fontsize=11, color=INK, loc="left")
        ax.set_xlabel("how far the model moves with the SHUFFLED label in the unit's place (KL)", fontsize=9, color=MUTED)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        _style(ax, "both")
    axes[0].set_ylabel("how far it moves with the LABEL in the unit's place (KL)", fontsize=9, color=MUTED)
    fig.suptitle("One dot per real channel. Below the dashed line, the label disturbs the model less than its own shuffle.",
                 fontsize=11, color=MUTED, x=0.05, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def figure_likeness(rows: list[dict], out: Path) -> None:
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    measures = [("cosine", "Text similarity between pairs of the 200 (mean cosine)", False),
                ("largest_source", "Share of the 200 from one source vocabulary", False),
                ("families", "Number of distinct families among the 200 (log scale)", True),
                ("degree_spread", "Spread of connectedness among the 200 (sd of log degree)", False)]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, (measure, title, log) in zip(axes.ravel(), measures):
        short = {"channel": "Real\nchannel", "rotated": "Random\nblend", "random_init": "Untrained\nchannel"}
        groups = [(short[kind], [r["top"][measure] for r in rows if r["kind"] == kind], COLOURS[kind]) for kind in KINDS]
        groups.append(("Random,\nsame types", [r["type_matched"][measure] for r in rows], "#8a8a8a"))
        groups.append(("Random\n", [r["random"][measure] for r in rows], "#c4c4c4"))
        _strip(ax, groups, rng, log)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Each dot is one pole of one unit. The first three columns are a unit's strongest 200 nodes; the last two are 200 nodes drawn at random.",
                 fontsize=10.5, color=MUTED, x=0.04, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def figure_examples(examples: list[dict], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    for item in examples:
        fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6))
        counts = np.array(item["histogram"])
        edges = np.linspace(*item["histogram_edges"], len(counts) + 1)
        left.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color=COLOURS[item["kind"]], linewidth=0)
        left.set_yscale("log")
        left.set_xlabel("the unit's value at a node (standardised)", fontsize=9, color=MUTED)
        left.set_ylabel("number of nodes (log scale)", fontsize=9, color=MUTED)
        left.set_title("All 316,952 nodes", fontsize=10, color=INK, loc="left")
        _style(left)
        right.scatter(item["sample_label"], item["sample_value"], s=9, color=COLOURS[item["kind"]], alpha=0.4, linewidth=0)
        low, high = min(item["sample_value"]), max(item["sample_value"])
        right.plot([low, high], [low, high], color=MUTED, linewidth=1, linestyle="--")
        right.set_xlabel("what the label predicts (node type + rule)", fontsize=9, color=MUTED)
        right.set_ylabel("the unit's real value", fontsize=9, color=MUTED)
        right.set_title(f"3,000 held-out nodes; R² = {item['held_out_r2']:.2f}, of which node type {item['type_only_r2']:.2f}", fontsize=10, color=INK, loc="left")
        _style(right, "both")
        fig.tight_layout()
        fig.savefig(out_dir / f"example-{item['layer']}-{item['index']}.png", dpi=150, facecolor="white")
        plt.close(fig)


CONNECTED = {"count", "degree"}  # how connected a node is, and to what kinds of thing
NAMED = {"descendant_of": "ontology term", "within": "anchor node", "name": "name pattern"}  # a particular biological thing


def atoms(expr) -> list[str]:
    """Every atom an expression looks up, in order: ``type``, ``count``, ``descendant_of`` and so on. Wrappers are not atoms."""
    if not isinstance(expr, dict):
        return []
    ((op, arg),) = expr.items()
    if op in ("and", "or", "mul", "add", "min", "max"):
        return [a for part in arg for a in atoms(part)]
    if op in ("not", "log1p"):
        return atoms(arg)
    if op in ("ge", "gt", "le", "lt", "eq"):
        return atoms(arg[0])
    if op == "const":
        return []
    if op == "count" and isinstance(arg, dict) and isinstance(arg.get("neighbour"), dict):
        return ["count"] + atoms(arg["neighbour"])
    return [op]


def rule_traits(rule) -> dict:
    """What a pole's rule uses. Read off the rule itself, so it involves no judgement.

    ``counts``: it uses how connected a node is: a count of neighbours (by
    edge type, direction or neighbour type) or the node's degree.
    ``biology``: it names a particular biological thing: an ontology term
    (``descendant_of``), an anchor node (``within``) or a pattern in node
    names (``name``), whether about the node itself or about its neighbours.
    A rule can be both, neither (node type, category, source vocabulary and
    hierarchy depth only), or either alone.
    """
    used = [a for term in (rule if isinstance(rule, list) else [rule]) for a in atoms(term)]
    return {"counts": any(a in CONNECTED for a in used), "biology": any(a in NAMED for a in used),
            "names_by": sorted({NAMED[a] for a in used if a in NAMED}), "atoms": sorted(set(used))}


def rule_rows(labels: dict[tuple[int, int], dict], records: list[dict], units: dict[tuple[int, int], Unit], labelling_pass: str = "") -> list[dict]:
    """One row per pole that has a rule: what the labeller wrote, what the rule uses, and how it scored.

    ``labelling_pass`` goes in front of the unit's name, since row numbers start again in each pass.
    """
    rows = []
    for record in records:
        name = (record["layer"], record["channel"])
        unit, label = units[name], labels[name]
        if unit.duplicate_of is not None:
            continue
        for pole, stats in record["precision"].items():
            rows.append({
                "unit": f"{labelling_pass} {name[0]}:{name[1]}".strip(), "kind": unit.kind, "model": unit.model, "pole": pole, "text": label[pole]["text"],
                "pole_verdict": (label.get("pole_verdicts") or {}).get(pole), "added_r2": record["added_r2"],
                "pole_added_r2": record["pole_added_r2"][pole],
                "precision": stats["precision_at_top"], "lift": stats["lift"], "terms": len(terms(label[pole])),
                **rule_traits(label[pole]["rule"]),
            })
    return rows


def rules_markdown(rows: list[dict]) -> str:
    """The rule-kinds page: a summary by what rules use, then every rule."""
    def yes(flag: bool) -> str:
        return "yes" if flag else "no"

    def cell(group: list[dict]) -> str:
        if not group:
            return "–"
        return f"{len(group)} ({np.median([r['precision'] for r in group]):.0%}, ×{np.median([r['lift'] for r in group]):.0f})"

    combos = [(True, True, "counts and biology"), (True, False, "counts only"), (False, True, "biology only"), (False, False, "neither")]
    lines = [
        "# What kinds of rule did the labellers write?", "",
        "*Generated by `python -m cleangat.pilot_report` from the labels and scores of every labelling pass given to it. Supplement to",
        "[where-we-are.md](../where-we-are.md), section 9.2.*", "",
        "## The question", "",
        "Every kind of unit, real or fake, picks nodes that are alike in how connected they are",
        "([strongest-against-random.md](strongest-against-random.md)). So a rule about connectedness can always be written. Is that",
        "what the rules for fake units are, and are the rules for real channels different?", "",
        "## How each rule was classified", "",
        "Two yes-or-no questions, answered by reading the rule itself, not by anyone's judgement:", "",
        "- **Uses counts.** The rule uses how connected a node is: a count of its neighbours (by edge type, direction or",
        "  neighbour type), or its total number of edges.",
        "- **Uses biology.** The rule names a particular biological thing: an ontology term (\"everything under",
        "  *nucleoplasm*\"), one anchor node (\"within one hop of MC4R\"), or a pattern in node names (\"name starts with",
        "  *Cardiolipin Biosynthesis*\"). This counts whether the named thing is the node itself or one of its neighbours.", "",
        "A rule can use both: \"count of neighbours under *nucleoplasm*\" is counts and biology. A rule that uses neither refers only",
        "to node type, category, source vocabulary or depth in the hierarchy.", "",
        "One row below is one **pole** of one unit. Duplicates are left out. Type-shuffled units do not appear: no labeller wrote",
        "a rule for any of them.", "",
        "## Summary", "",
        "Each cell is: number of poles (median precision against the strongest 1%, median multiple of chance inside the pole's node",
        "types).", "",
        "| Rule uses | " + " | ".join(KIND_NAMES[k] for k in KINDS) + " |", "|---|" + "---|" * len(KINDS),
    ]
    for counts, biology, name in combos:
        lines.append(f"| {name} | " + " | ".join(cell([r for r in rows if r["kind"] == k and r["counts"] == counts and r["biology"] == biology]) for k in KINDS) + " |")
    lines.append("| **all poles with a rule** | " + " | ".join(cell([r for r in rows if r["kind"] == k]) for k in KINDS) + " |")
    lines += ["", "Share of poles, by kind of unit:", "", "| | " + " | ".join(KIND_NAMES[k] for k in KINDS) + " |", "|---|" + "---|" * len(KINDS)]
    for title, test in (("Uses counts", lambda r: r["counts"]), ("Uses biology", lambda r: r["biology"]),
                        ("  by ontology term", lambda r: "ontology term" in r["names_by"]), ("  by anchor node", lambda r: "anchor node" in r["names_by"]),
                        ("  by name pattern", lambda r: "name pattern" in r["names_by"]), ("Counts and no biology", lambda r: r["counts"] and not r["biology"])):
        cells = []
        for k in KINDS:
            group = [r for r in rows if r["kind"] == k]
            cells.append(f"{sum(map(test, group))} of {len(group)} ({np.mean([test(r) for r in group]):.0%})" if group else "–")
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    for kind in KINDS:
        group = sorted((r for r in rows if r["kind"] == kind), key=lambda r: (r["model"], r["unit"].rpartition(" ")[0], [int(x) for x in r["unit"].rpartition(" ")[2].split(":")], r["pole"]))
        lines += ["", f"## Every rule: {KIND_NAMES[kind].lower()}s", "",
                  "| Unit | Model | Pole | What the labeller wrote | Precision | × chance | Added R²: this pole | Added R²: whole label | Uses counts | Uses biology | Atoms |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in group:
            text = " ".join(r["text"].split()).replace("|", "/")
            lines.append(f"| {r['unit']} | {'residual' if r['model'] == 'residual_layernorm' else 'plain'} | {r['pole'][:3]} | {text} | {r['precision']:.0%} | "
                         f"{r['lift']:.0f} | {r['pole_added_r2']:+.2f} | {r['added_r2']:+.2f} | {yes(r['counts'])} | {yes(r['biology'])} | {', '.join(r['atoms'])} |")
    return "\n".join(lines) + "\n"


def examples_markdown(examples: list[dict]) -> str:
    """The worked examples as a page: for each unit, what it was, its label, its strongest nodes, and a figure."""
    lines = [
        "# Worked examples: six units, their values and their labels", "",
        "*Generated by `python -m cleangat.pilot_report` from the pilot's labels and scores. Supplement to",
        "[where-we-are.md](../where-we-are.md), section 9.*", "",
        "Six units, two of each kind: for each kind, the unit whose label adds most to node type, and the unit at the",
        "median. Nothing else was chosen. Unit numbers are rows of the blind store, not channel numbers.", "",
        "How to read each one:", "",
        "- **Values are standardised**: 0 is the unit's average over all nodes and 1 is one standard deviation.",
        "- **Fit is one number for the whole label**, because the label is one fit: node type plus the rules of both",
        "  poles, weighted together. It is also given by pole: how much the fit drops when that pole's rule is taken out.",
        "  The two parts need not add up to the whole, since one pole's rule can partly stand in for the other's.",
        "- The tables list **held-out nodes**, which the labeller never saw. *Value* is the unit's real value there.",
        "  *Type alone* is what you would predict knowing only the node's type. *Label* is what the label predicts:",
        "  node type plus the rule. A label that works puts *Label* close to *Value*.",
        "- The left plot is the unit's value over every node. The right plot is label against value on 3,000 held-out",
        "  nodes; a perfect label would put every dot on the dashed line.", "",
    ]
    for item in examples:
        what = KIND_NAMES[item["kind"]]
        source = f", channel {item['source_channel']}" if item["source_channel"] is not None else ""
        lines += [
            "---", "", f"## Unit {item['layer']}:{item['index']} — {what.lower()}", "",
            f"- **What it really was:** {what.lower()}, {MODEL_NAMES[item['model']].lower()}, layer {item['layer']}{source}.",
            f"- **Labeller's verdict:** `{item['verdict']}`.",
            f"- **Fit on held-out nodes:** node type alone explains {item['type_only_r2']:.2f} of the unit; the label "
            f"{item['held_out_r2']:.2f}; so the rules add {item['added_r2']:+.2f}. By pole (the label's fit minus its fit with that "
            "pole's rule taken out): " + "; ".join(f"{pole} {value:+.2f}" for pole, value in item["pole_added_r2"].items()) + ".",
            "- **Precision against the strongest 1%:** "
            + ("; ".join(f"{pole} pole {value:.0%}" for pole, value in item["precision"].items()) or "no rule") + ".", "",
        ]
        for pole in ("positive", "negative"):
            text = item["texts"][pole]
            lines.append(f"**{pole.capitalize()} pole, the labeller's words:** {text if text else '*no explanation found*'}")
            if item["rules"][pole] is not None:
                lines += ["", f"Rule: `{json.dumps(item['rules'][pole])}`"]
            lines.append("")
        lines += [f"![Unit {item['layer']}:{item['index']}](figures/example-{item['layer']}-{item['index']}.png)", ""]
        for title, key in (("The 12 held-out nodes where the unit is highest", "highest"), ("The 12 held-out nodes where it is lowest", "lowest")):
            lines += [f"**{title}**", "", "| Node | Type | Value | Type alone | Label |", "|---|---|---|---|---|"]
            lines += [f"| {row['name'].replace('|', '/')} | {row['type']} | {row['value']:+.2f} | {row['type_alone']:+.2f} | {row['label']:+.2f} |" for row in item[key]]
            lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Numbers and figures for the pilot supplement")
    parser.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
    parser.add_argument("--pilot-dir", type=Path, default=Path("data/labels/pilot"))
    parser.add_argument("--key-dir", type=Path, default=Path("data/labels/pilot-key"))
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/pilot/figures"))
    parser.add_argument("--also", action="append", default=[], metavar="NAME=PASS_DIR,KEY_DIR,SCORES",
                        help="a further labelling pass to pool into the real-against-fake figure and the rule table; repeat per pass")
    parser.add_argument("--principal", type=Path, metavar="SCORES",
                        help="scores of a pass that labelled principal directions: writes principal-by-rank.png and nothing else")
    parser.add_argument("--principal-labels", type=Path, metavar="LABELS_DIR",
                        help="with --principal, that pass's labels: also writes principal-labels.md, every direction's label by rank")
    args = parser.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")  # files only; no window
    if args.principal:
        args.figures_dir.mkdir(parents=True, exist_ok=True)
        records = json.loads(args.principal.read_text())["units"]
        figure_principal(records, args.figures_dir / "principal-by-rank.png")
        print(f"wrote {args.figures_dir / 'principal-by-rank.png'}", flush=True)
        if args.principal_labels:
            labels = {(label["layer"], label["channel"]): label for label in load_labels(args.principal_labels)}
            page = args.figures_dir.parent / "principal-labels.md"
            page.write_text(principal_markdown(labels, records))
            print(f"wrote {page}", flush=True)
        return

    scores = {model: json.loads((args.key_dir / f"scores_{model}.json").read_text())["units"] for model in MODEL_NAMES}
    records = scores["plain"]  # everything but replacement is the same in both
    computed_path = args.key_dir / "supplement.json"
    if computed_path.exists():
        computed = json.loads(computed_path.read_text())
    else:
        computed = compute(args.inputs_dir, args.pilot_dir / "blind", args.pilot_dir / "labels", args.key_dir / "key.json",
                           args.key_dir / "scores_plain.json")
        computed_path.write_text(json.dumps(computed) + "\n")
    labels = {(label["layer"], label["channel"]): label for label in load_labels(args.pilot_dir / "labels")}
    rows = rule_rows(labels, records, load_key(args.key_dir / "key.json"), "pilot" if args.also else "")
    pooled = list(records)
    for spec in args.also:
        name, _, paths = spec.partition("=")
        parts = paths.split(",")
        if not name or len(parts) != 3:
            raise SystemExit(f"--also takes NAME=PASS_DIR,KEY_DIR,SCORES, got {spec!r}")
        pass_dir, key_dir, scores_file = map(Path, parts)
        more = json.loads(scores_file.read_text())["units"]
        pooled += more
        more_labels = {(label["layer"], label["channel"]): label for label in load_labels(pass_dir / "labels")}
        rows += rule_rows(more_labels, more, load_key(key_dir / "key.json"), name)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    figure_distributions(pooled, args.figures_dir / "real-against-fake.png")
    figure_duplicates(computed["duplicates"], args.figures_dir / "duplicates.png")
    figure_text(records, args.figures_dir / "text-reference.png")
    figure_replacement(scores, args.figures_dir / "replacement-shuffle.png")
    figure_likeness(computed["likeness"], args.figures_dir / "strongest-against-random.png")
    figure_examples(computed["examples"], args.figures_dir)
    (args.figures_dir.parent / "examples.md").write_text(examples_markdown(computed["examples"]))
    (args.figures_dir.parent / "rule-kinds.md").write_text(rules_markdown(rows))
    print(f"wrote figures to {args.figures_dir}", flush=True)


if __name__ == "__main__":
    main()
