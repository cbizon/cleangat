"""The figures of docs/pilot/distmult-vectors.md, drawn from what ``cleangat.distmult_vectors_run`` wrote to ``data/distmult_vectors/``.

``clean/`` holds the model trained without the leak and is what the page reports. ``leaky/`` and ``leaky_short/`` hold the
same measurements of models trained with it, and ``gat/`` those of two GATs trained with it, which the page does not draw.

The page's text is written by hand from the same files.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.synthesis import BLUE, GREEN, GREY, GRID, INK, MUTED, ORANGE, PINK, PURPLE, _save, _style, _title

BASES = {"positions": ("DistMult positions", ORANGE, "-"), "random": ("Rotated DistMult", GREY, "--"), "principal": ("Principal directions", BLUE, "-")}
CONCEPT_SETS = (  # file, set, label, colour
    ("distmult", "units", "DistMult\npositions", ORANGE), ("distmult", "random", "Rotated\nDistMult", GREY), ("distmult", "shuffled within type", "DistMult positions,\nnodes shuffled\nwithin type", GREY),
    ("distmult_untrained", "units", "Untrained\nDistMult", GREY),
    ("gat-trained", "units", "GAT on text,\nchannels", BLUE), ("gat-trained", "random", "Rotated\nGAT on text", GREY), ("gat-untrained", "units", "Untrained\nGAT on text", GREY),
    ("text_free_L3-trained", "units", "GAT on text and\nfree vectors,\nchannels", BLUE), ("text_free_L3-trained", "random", "Rotated GAT\non text and\nfree vectors", GREY),
    ("text_free_L3-untrained", "units", "Untrained GAT\non text and\nfree vectors", GREY))
STRONGEST = 200
SPARSITY = (8, 16, 32, 64)
SIZES = (1024, 4096)
MATCHED = 0.5  # agreement above which a unit is said to match a node set
RECURS = 0.7  # |correlation| over nodes above which a unit is said to be found again in another run
TRAINED_ON = {"all": ("all nodes", ORANGE), "one": ("one node per family", PURPLE)}


def load(folder: Path, *parts: str) -> dict:
    """Every result file in these subfolders of ``folder``, by name."""
    found = {}
    for part in parts:
        paths = sorted((folder / part).glob("*.json"))
        if not paths:
            raise FileNotFoundError(f"No result file in {folder / part}")
        found |= {path.stem: json.loads(path.read_text()) for path in paths}
    return found


def alive(sae: dict, minimum: int = 1) -> np.ndarray:
    return np.array(sae["active_nodes"]) >= minimum


def lipid_end(found: dict, which: str = "strongest") -> np.ndarray:
    """Per unit, the larger of its ends' shares of lipid nodes among the strongest."""
    return np.max([end[which]["lipid"] for end in found["ends"].values()], axis=0)


def matched(found: dict, chosen: np.ndarray | None = None, which: str = "one_per_family") -> tuple[int, int, int]:
    """Units whose best node set agrees above ``MATCHED``, how many different node sets those are, and how many units there are."""
    kappa, concept = np.array(found[which]["kappa"]), np.array(found[which]["concept"])
    chosen = np.ones(len(kappa), dtype=bool) if chosen is None else chosen
    good = chosen & (kappa > MATCHED)
    return int(good.sum()), len(set(concept[good].tolist())), int(chosen.sum())


def strips(ax, groups: list[tuple], rng: np.random.Generator, digits: int = 2) -> None:
    """One column of dots per group (name, values, colour, and optionally which are lipid units), with its median as a line and a number. Lipid units are pink."""
    for x, (_, values, colour, *lipid) in enumerate(groups):
        pink = np.asarray(lipid[0], dtype=bool) if lipid else np.zeros(len(values), dtype=bool)
        across = x + rng.uniform(-0.28, 0.28, len(values))
        for chosen, shade, front in ((~pink, colour, 3), (pink, PINK, 3.5)):
            ax.scatter(across[chosen], np.asarray(values)[chosen], s=9, color=shade, alpha=0.5, linewidth=0, zorder=front)
        middle = float(np.median(values))
        ax.plot([x - 0.36, x + 0.36], [middle, middle], color=INK, linewidth=2, zorder=4)
        ax.annotate(f"{middle:.{digits}f}", (x + 0.36, middle), xytext=(2, 3), textcoords="offset points", fontsize=8.5, color=INK, zorder=5)
    ax.set_xticks(range(len(groups)), [name for name, *_ in groups], fontsize=8.5)
    ax.set_xlim(-0.6, len(groups) - 0.1)
    _style(ax)


def lipid_key(fig) -> None:
    """One line under a figure saying what pink means."""
    fig.text(0.01, 0.004, f"Pink: a lipid unit. More than half of the {STRONGEST} strongest nodes at one of its ends are lipid pathways or lipid chemicals.", fontsize=9, color=PINK, ha="left", va="bottom")


def rotation_rows(scores: dict) -> dict[str, tuple[list[int], list[float]]]:
    """Per way of choosing what to mix, MRR (mean over draws) by how many positions are mixed at a time; 1 is the model as trained."""
    out = {}
    for grouping in ("alike", "at random"):
        rows = [r for r in scores["rotations"] if r["grouping"] == grouping and r["scale"] == "equal"]
        blocks = sorted({r["block"] for r in rows})
        out[grouping] = ([1, *blocks], [scores["mrr"], *(float(np.mean([r["mrr"] for r in rows if r["block"] == b])) for b in blocks)])
    return out


def figure_basis(scores: dict, out: Path) -> None:
    """Left: rotate the vectors. Right: keep only a query's largest units."""
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6))
    blocks, mrr = rotation_rows(scores)["at random"]
    left.plot(blocks, mrr, color=ORANGE, linewidth=2, marker="o", markersize=6)
    left.axhline(scores["controls"]["untrained"], color=GREY, linewidth=1.2, linestyle=":")
    left.annotate("untrained DistMult", (1, scores["controls"]["untrained"]), xytext=(0, 4), textcoords="offset points", fontsize=8.5, color=MUTED)
    left.set_xscale("log", base=2)
    left.set_xticks(blocks, [str(b) for b in blocks])
    left.set_xlabel("positions mixed together at a time (1 = as trained)", fontsize=9, color=MUTED)
    left.set_ylabel("validation MRR", fontsize=9, color=MUTED)
    left.set_ylim(0, None)
    _title(left, "MRR after mixing positions together")
    for name, (label, colour, dash) in BASES.items():
        cells = scores["bases"][name]
        right.plot(cells[0]["keep"], np.mean([c["kept"]["query"] for c in cells], axis=0), color=colour, linestyle=dash, linewidth=2, marker="o", markersize=5, label=label)
    right.set_xscale("log", base=2)
    right.set_xticks(scores["bases"]["positions"][0]["keep"], [str(k) for k in scores["bases"]["positions"][0]["keep"]], fontsize=8)
    right.set_xlabel("k, of 256", fontsize=9, color=MUTED)
    right.set_ylim(0, None)
    right.legend(frameon=False, fontsize=9)
    _title(right, "MRR when each query uses only its k largest products")
    for ax in (left, right):
        _style(ax)
    _save(fig, out)


def figure_concentration(scores: dict, out: Path) -> None:
    """How many units a prediction, and a relation, rest on."""
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4))
    share = np.linspace(0, 1, 101)
    rng = np.random.default_rng(0)
    groups = []
    for name, (label, colour, dash) in BASES.items():
        cells = scores["bases"][name]
        left.plot(np.mean([c["per_prediction"] for c in cells], axis=0), share, color=colour, linestyle=dash, linewidth=2, label=label)
        groups.append((label.replace(", ", ",\n").replace(" ", "\n", 1) if name != "positions" else "DistMult\npositions", np.array(cells[0]["per_relation"]), colour))
    left.plot(scores["untrained"]["per_prediction"], share, color=GREEN, linestyle=":", linewidth=2, label="Untrained DistMult")
    groups.append(("Untrained\nDistMult", np.array(scores["untrained"]["per_relation"]), GREEN))
    left.set_xlabel("effective number of units behind a prediction, of 256", fontsize=9, color=MUTED)
    left.set_ylabel("share of predictions with fewer", fontsize=9, color=MUTED)
    left.set_xlim(0, 256)
    left.legend(frameon=False, fontsize=9)
    _style(left, "both")
    _title(left, "One prediction")
    strips(right, groups, rng, digits=0)
    right.set_ylim(0, 256)
    right.set_ylabel("effective number of units, of 256", fontsize=9, color=MUTED)
    _title(right, "One relation (each dot), averaged over its predictions")
    _save(fig, out)


def figure_positions(scores: dict, concepts: dict, out: Path) -> None:
    """Each position: MRR lost without it, and how much of its strongest nodes are the lipid block."""
    import matplotlib.pyplot as plt

    lost = np.array(scores["bases"]["positions"][0]["removed"])
    order = np.argsort(-lost)
    lipid = lipid_end(concepts["sets"]["units"])[order]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 5.6), sharex=True)
    colours = [ORANGE if share > 0.5 else GREY for share in lipid]
    top.bar(range(len(order)), lost[order], color=colours, width=0.8)
    top.axhline(0, color=GRID, linewidth=1)
    top.set_ylabel("MRR lost without it", fontsize=9, color=MUTED)
    _title(top, f"Each position taken away on its own (MRR as trained {scores['mrr']:.3f}); orange: over half of the strongest 200 nodes at one end are lipids")
    bottom.bar(range(len(order)), lipid, color=colours, width=0.8)
    bottom.axhline(concepts["block_share"], color=MUTED, linewidth=1, linestyle=":")
    _title(bottom, "What its strongest nodes are; dotted: the lipid share of all nodes")
    bottom.set_ylabel("lipid share of an end's\nstrongest 200 nodes", fontsize=9, color=MUTED)
    bottom.set_xlabel("position, most important first", fontsize=9, color=MUTED)
    bottom.set_ylim(0, 1)
    for ax in (top, bottom):
        _style(ax)
        ax.set_xlim(-1, len(order))
    _save(fig, out)


def figure_concepts(results: dict, out: Path) -> None:
    """The best node set for every unit, beside its controls, for DistMult and both GATs."""
    import matplotlib.pyplot as plt

    sets = [entry for entry in CONCEPT_SETS if f"concepts_{entry[0]}" in results]  # a model that has not been measured is left out
    fig, axes = plt.subplots(2, 1, figsize=(3 + 1.1 * len(sets), 8), sharex=True)
    for ax, (which, title) in zip(axes, (("all", "Every node"), ("one_per_family", "One node per near-duplicate family"))):
        strips(ax, [(label, np.array(results[f"concepts_{file}"]["sets"][name][which]["kappa"]), colour, lipid_end(results[f"concepts_{file}"]["sets"][name]) > 0.5) for file, name, label, colour in sets], np.random.default_rng(0))
        ax.axhline(MATCHED, color=MUTED, linewidth=1, linestyle=":")
        for x, (file, name, _, _) in enumerate(sets):
            count, _, of = matched(results[f"concepts_{file}"]["sets"][name], which=which)
            ax.annotate(f"{count} of {of}", (x, 1.0), ha="center", fontsize=8.5, color=INK)
        ax.set_ylim(0, 1.06)
        ax.set_ylabel("agreement with the best-matching\nnode set, above chance", fontsize=9, color=MUTED)
        _title(ax, f"{title}. Above each column: units over {MATCHED}")
    axes[0].tick_params(labelbottom=True)
    axes[1].set_xlabel(" \n", fontsize=9)  # room for the key
    lipid_key(fig)
    _save(fig, out)


def figure_seeds(agreement: dict, out: Path) -> None:
    """Positions of two seeds paired up, beside a random basis; and whether a pair's relation weights agree too."""
    import matplotlib.pyplot as plt

    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(14, 4.4))
    pairs = agreement["pairs"]

    def pooled(key: str) -> np.ndarray:
        return np.concatenate([p[key] for p in pairs])

    bins = np.linspace(0, 1, 41)
    left.hist(pooled("matched_random_basis"), bins=bins, color=GREY, alpha=0.7, label="Partner from the other seed, rotated", weights=np.full(len(pooled("matched")), 1 / len(pairs)))
    left.hist(pooled("matched"), bins=bins, color=ORANGE, alpha=0.7, label="Partner among the other seed's positions", weights=np.full(len(pooled("matched")), 1 / len(pairs)))
    left.set_xlabel("|correlation| over nodes with its partner", fontsize=9, color=MUTED)
    left.set_ylabel("positions, of 256", fontsize=9, color=MUTED)
    left.legend(frameon=False, fontsize=8.5)
    _title(left, "Is each position found again?")
    middle.scatter(pooled("matched"), pooled("profile"), s=9, color=ORANGE, alpha=0.5, linewidth=0)
    middle.set_xlabel("|correlation| over nodes with its partner", fontsize=9, color=MUTED)
    middle.set_ylabel("correlation of their relation weights", fontsize=9, color=MUTED)
    middle.axhline(0, color=GRID)
    _title(middle, "Do paired positions do the same job?")
    right.hist(pooled("predicted"), bins=bins, color=BLUE, alpha=0.8, weights=np.full(len(pooled("predicted")), 1 / len(pairs)))
    right.set_xlabel("share of a position that all 256 of the\nother seed's positions predict together", fontsize=9, color=MUTED)
    _title(right, "Is the space the same?")
    for ax in (left, middle, right):
        _style(ax)
    _save(fig, out)


def figure_sae_loss(results: dict, out: Path) -> None:
    """How much of the vectors' variation over nodes each autoencoder rebuilds, beside keeping as many numbers per node in other ways."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    for ax, size in zip(axes, SIZES):
        def line(names: list[str], rebuild: str) -> list[float]:
            return [100 * (1 - results[name]["rebuilds"][rebuild]["unexplained"]) for name in names]

        for nodes, (label, colour) in TRAINED_ON.items():
            ax.plot(SPARSITY, line([f"sae_seed0-{nodes}-{size}-{k}" for k in SPARSITY], "sae"), color=colour, linewidth=2, marker="o", markersize=6, label=f"Autoencoder, trained on {label}")
        for name, label, colour in (("principal, each node's own", "The node's k largest principal directions", BLUE), ("largest positions", "The node's k largest DistMult positions", GREEN)):
            ax.plot(SPARSITY, line([f"sae_seed0-all-{size}-{k}" for k in SPARSITY], name), color=colour, linewidth=2, marker="s", markersize=5, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks(SPARSITY, [str(k) for k in SPARSITY])
        ax.set_xlabel("k, directions used per node", fontsize=9, color=MUTED)
        _style(ax)
        _title(ax, f"{size:,} directions to choose from")
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("% of the vectors' variation rebuilt", fontsize=9, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="upper center", ncol=2)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def figure_sae_scores(results: dict, out: Path) -> None:
    """MRR when every node's vector is replaced by its rebuild, by numbers kept per node: on every edge, and on edges that touch no lipid."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8), sharex=True, sharey=True)
    for row, (measure, edges) in zip(axes, (("mrr", "every edge"), ("mrr_off_lipids", "edges with no lipid"))):
        for ax, size in zip(row, SIZES):
            def line(names: list[str], rebuild: str) -> list[float]:
                return [results[name]["rebuilds"][rebuild][measure] for name in names]

            for nodes, (label, colour) in TRAINED_ON.items():
                ax.plot(SPARSITY, line([f"sae_seed0-{nodes}-{size}-{k}" for k in SPARSITY], "sae"), color=colour, linewidth=2, marker="o", markersize=6, label=f"Autoencoder, trained on {label}")
            ax.plot(SPARSITY, line([f"sae_random-{size}-{k}" for k in SPARSITY], "sae"), color=GREY, linewidth=2, linestyle="--", marker="o", markersize=5, label="Autoencoder, untrained")
            for name, label, colour in (("largest positions", "The node's largest positions", GREEN), ("principal, each node's own", "The node's largest principal directions", BLUE)):
                ax.plot(SPARSITY, line([f"sae_seed0-all-{size}-{k}" for k in SPARSITY], name), color=colour, linewidth=2, marker="s", markersize=5, label=label)
            ax.axhline(results[f"sae_seed0-all-{size}-32"][measure], color=INK, linewidth=1.2, linestyle=":", label="The vectors as trained")
            ax.set_xscale("log", base=2)
            ax.set_xticks(SPARSITY, [str(k) for k in SPARSITY])
            _style(ax)
            _title(ax, f"{size:,} features, {edges}")
        row[0].set_ylabel("validation MRR", fontsize=9, color=MUTED)
    axes[0, 0].set_ylim(0, None)  # shared by all four, so only once everything is drawn
    for ax in axes[1]:
        ax.set_xlabel("units kept per node", fontsize=9, color=MUTED)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="upper center", ncol=3)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def figure_sae_units(results: dict, out: Path, k: int = 32) -> None:
    """Autoencoder features beside positions: agreement with node sets, how many sets are found, and features found again."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"width_ratios": [7, 4, 4]})
    own = results["concepts_distmult"]["sets"]["units"]
    groups, counts = [("DistMult\npositions", np.array(own["one_per_family"]["kappa"]), GREEN, lipid_end(own) > 0.5)], [matched(own)]
    for size in SIZES:
        for name, label, colour in ((f"random-{size}-{k}", "untrained", GREY), (f"seed0-all-{size}-{k}", "all nodes", ORANGE), (f"seed0-one-{size}-{k}", "one per\nfamily", PURPLE)):
            sae = results[f"sae_{name}"]
            groups.append((f"{size:,}\n{label}".replace("all nodes", "all\nnodes").replace("untrained", "un-\ntrained"), np.array(sae["sets"]["units"]["one_per_family"]["kappa"])[alive(sae)], colour, lipid_end(sae["sets"]["units"])[alive(sae)] > 0.5))
            counts.append(matched(sae["sets"]["units"], alive(sae)))
    strips(axes[0], groups, np.random.default_rng(0))
    axes[0].axhline(MATCHED, color=MUTED, linewidth=1, linestyle=":")
    for x, (count, _, of) in enumerate(counts):
        axes[0].annotate(f"{count}\nof {of:,}", (x, 1.0), ha="center", fontsize=8.5, color=INK)
    axes[0].set_ylim(0, 1.1)
    axes[0].set_ylabel("agreement with the best-matching node set", fontsize=9, color=MUTED)
    _title(axes[0], f"Best node set per feature, {k} kept per node")
    for nodes, (label, colour) in TRAINED_ON.items():
        for size, dash in zip(SIZES, (":", "-")):
            sets = [matched(r["sets"]["units"], alive(r))[1] for r in (results[f"sae_seed0-{nodes}-{size}-{kept}"] for kept in SPARSITY)]
            axes[1].plot(SPARSITY, sets, color=colour, linestyle=dash, linewidth=2, marker="o", markersize=5, label=f"{size:,}, {label}")
    for size, dash in zip(SIZES, (":", "-")):
        axes[1].plot(SPARSITY, [matched(r["sets"]["units"], alive(r))[1] for r in (results[f"sae_random-{size}-{kept}"] for kept in SPARSITY)], color=GREY, linestyle=dash, linewidth=2,
                     marker="o", markersize=5, label=f"{size:,}, untrained")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(SPARSITY, [str(kept) for kept in SPARSITY])
    axes[1].set_ylim(0, None)
    axes[1].set_xlabel("features kept per node", fontsize=9, color=MUTED)
    axes[1].legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    _style(axes[1])
    _title(axes[1], f"Different node sets matched above {MATCHED}")
    ax = axes[2]
    rows = [("DistMult positions", {"another seed": np.concatenate([p["matched"] for p in results["agreement"]["pairs"] if p["first"] == 0]), "control": np.concatenate([p["matched_random_basis"] for p in results["agreement"]["pairs"] if p["first"] == 0])})]
    for nodes in TRAINED_ON:
        for size in SIZES:
            pairs = results[f"sae_agreement-{nodes}-{size}"]["pairs"]
            rows.append((f"{size:,}, {'all' if nodes == 'all' else 'one per family'}", {"same vectors": pairs[0]["matched"], "another seed": np.concatenate([pairs[1]["matched"], pairs[2]["matched"]]), "control": pairs[3]["matched"]}))
    shown = {"same vectors": (BLUE, "Autoencoder trained again, same vectors"), "another seed": (ORANGE, "Another DistMult seed"), "control": (GREY, "Rotated DistMult, or untrained autoencoder")}
    for y, (name, values) in enumerate(reversed(rows)):
        for key, (colour, label) in shown.items():
            if key in values:
                ax.scatter([100 * np.mean(np.asarray(values[key]) > RECURS)], [y], s=70, color=colour, zorder=3, edgecolor="white", linewidth=1, label=label if name == rows[1][0] else None)
    ax.set_yticks(range(len(rows)), [name for name, _ in reversed(rows)], fontsize=8.5)
    ax.set_xlim(-2, None)
    ax.set_xlabel(f"% of units with a partner that correlates above {RECURS}", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.4, -0.17))
    _style(ax, "x")
    _title(ax, "Found again in another run")
    lipid_key(fig)
    _save(fig, out)


def relation_shares(scores: dict, minimum: int = 1000) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Signed weights of every relation with ``minimum`` training edges, each relation's sizes adding up to 1; the relations' names and training edges."""
    edges = np.array(scores["train_edges"])
    kept = np.flatnonzero(edges >= minimum)
    kept = kept[np.argsort(-edges[kept], kind="stable")]
    weights = np.array(scores["weights"])[kept]
    return weights / np.abs(weights).sum(axis=1, keepdims=True), [scores["relation_names"][r] for r in kept], edges[kept]


def figure_weights(scores: dict, out: Path, shown: int = 30) -> None:
    """How the largest relations weight the positions."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    from cleangat.distmult_vectors import similar_order

    share, names, _ = relation_shares(scores)
    share, names = share[:shown], names[:shown]
    rows, columns = similar_order(share.T), similar_order(share)
    units = share.shape[1]
    limit = 4.0
    fig, ax = plt.subplots(figsize=(13, 6.6))
    image = ax.imshow(np.clip(share[rows][:, columns] * units, -limit, limit), aspect="auto", interpolation="nearest", vmin=-limit, vmax=limit,
                      cmap=LinearSegmentedColormap.from_list("poles", [BLUE, "#f0f0f0", ORANGE]))
    ax.set_yticks(range(len(rows)), [names[r] for r in rows], fontsize=8)
    ax.set_xticks([])
    ax.set_xlabel(f"the {units} positions, ones weighted alike side by side", fontsize=9, color=MUTED)
    ax.tick_params(length=0, colors=MUTED)
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.02, pad=0.01)
    bar.set_label("weight, in multiples of the relation's average size", fontsize=9, color=MUTED)
    bar.outline.set_visible(False)
    _title(ax, f"How the {len(names)} largest relations weight each position")
    _save(fig, out)


def position_page(scores: dict, concepts: dict) -> str:
    """Every position in a row: what it carries, who uses it and what is at its two ends."""
    share, names, _ = relation_shares(scores)
    lost, own = np.array(scores["bases"]["positions"][0]["removed"]), concepts["sets"]["units"]
    lines = ["# DistMult's positions, one by one", "",
             "*Generated by `python -m cleangat.distmult_vectors_page`. Supplement to [can DistMult's vectors be read?](distmult-vectors.md), which says what these numbers do and do not show.*", "",
             f"- **MRR lost**: without that position in any node's vector, of {scores['mrr']:.3f}. Rows are in this order.",
             "- **Relations**: the three relations (of those with 1,000 training edges) that put the largest share of their weight on it, with the sign of the weight and the share. An even spread is 0.4%.",
             "- **High** and **low** end: the three nodes furthest out, every vector at the same length. Which end is called high is arbitrary.",
             "- **Best node set**: the best match of its strongest nodes among the named node sets, over one node per near-duplicate family, with its agreement above chance (0 to 1).", "",
             "| Position | MRR lost | Relations | High end | Low end | Best node set |", "|---|---|---|---|---|---|"]
    clean = lambda text: text.replace("|", "/")
    for i in np.argsort(-lost, kind="stable"):
        top = np.argsort(-np.abs(share[:, i]), kind="stable")[:3]
        used = "; ".join(f"{names[r]} {'+' if share[r, i] > 0 else '−'}{abs(share[r, i]):.1%}" for r in top)
        ends = ["; ".join(clean(name[:45]) for name in concepts["examples"]["units"][end][i][:3]) for end in ("1", "-1")]
        best = own["one_per_family"]
        lines.append(f"| {i} | {lost[i]:.4f} | {clean(used)} | {ends[0]} | {ends[1]} | {clean(concepts['names'][best['concept'][i]])} ({best['kappa'][i]:.2f}) |")
    return "\n".join(lines) + "\n"


LABELLED = (("autoencoder", "channel", "Autoencoder\ndirections", ORANGE), ("autoencoder", "random_init", "Untrained\nautoencoder", GREY),
            ("distmult", "channel", "DistMult\npositions", GREEN), ("distmult", "rotated", "Rotated\nDistMult", GREY))  # the key's names (``cleangat.units``) for each kind of unit


def label_scores(records: list[dict], kinds: tuple = LABELLED) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    """Per kind of labelled unit: what each label explains beyond node type, its precision at the end it describes best, and whether it is a lipid unit.

    A label with no rule has precision 0. ``records`` are ``cleangat.score``'s, each with the ``lipid`` share ``distmult_vectors_run label-lipids`` adds.
    """
    out = {}
    for model, kind, _, _ in kinds:
        mine = [r for r in records if (r["model"], r["kind"]) == (model, kind)]
        if not mine:
            raise ValueError(f"No labelled unit of kind {model} {kind}")
        ends = [[end["precision_at_top"] for end in r["precision"].values() if end is not None and "precision_at_top" in end] for r in mine]
        out[model, kind] = {"added": np.array([r["added_r2"] for r in mine]), "precision": np.array([max(end, default=0.0) for end in ends]), "lipid": np.array([r["lipid"] > 0.5 for r in mine])}
    return out


def figure_labels(records: list[dict], out: Path, kinds: tuple = LABELLED, tops: tuple[float | None, float | None] = (None, None)) -> None:
    """Every labelled unit's score on the nodes its labeller did not see, by kind. ``kinds`` are another study's in the form of ``LABELLED``; ``tops`` fixes the top of each panel, so two studies can be drawn to one scale."""
    import matplotlib.pyplot as plt

    found = label_scores(records, kinds)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    for ax, top, measure, title in ((axes[0], tops[0], "added", "Share of the unit's variation the label explains beyond node type"), (axes[1], tops[1], "precision", "Share of the label's top picks that are in the unit's strongest 1%")):
        for x, (model, kind, _, colour) in enumerate(kinds):
            order = np.argsort(found[model, kind][measure])
            values, pink = found[model, kind][measure][order], found[model, kind]["lipid"][order]
            across = x + np.linspace(-0.4, 0.4, len(values))
            for chosen, shade in ((~pink, colour), (pink, PINK)):
                ax.scatter(across[chosen], values[chosen], s=13, color=shade, linewidth=0, alpha=0.85, zorder=3)
            middle = float(np.median(values))
            ax.plot([x - 0.36, x + 0.36], [middle, middle], color=INK, linewidth=2, zorder=4)
            ax.annotate(f"{middle:.2f}", (x + 0.36, middle), xytext=(3, -3), textcoords="offset points", fontsize=9, color=INK)
        ax.set_xticks(range(len(kinds)), [f"{label}\n({len(found[model, kind]['added'])})" for model, kind, label, _ in kinds], fontsize=9)
        ax.set_xlim(-0.5, len(kinds) - 0.3)
        ax.set_ylim(-0.02 if measure == "precision" else None, top)
        _style(ax)
        _title(ax, title)
    axes[0].set_xlabel(" \n", fontsize=8)  # room for the key
    lipid_key(fig)
    _save(fig, out)


def load_labels(folders: list[Path]) -> list[dict]:
    """The scored labels of one or more passes, each folder holding ``scores_fit.json`` and ``lipids.json``."""
    records = []
    for folder in folders:
        lipid = json.loads((folder / "lipids.json").read_text())
        records += [r | {"lipid": lipid[str(r["channel"])]} for r in json.loads((folder / "scores_fit.json").read_text())["units"]]
    return records


LABEL_PAGE = (("distmult", "channel", "DistMult positions"), ("distmult", "rotated", "Rotated DistMult"), ("autoencoder", "channel", "Autoencoder directions"),
              ("autoencoder", "random_init", "Directions of the untrained autoencoder"))


def labels_page(folders: list[Path], kinds: tuple = LABEL_PAGE, plain: tuple[str, str] = ("distmult", "position"), source: str = "`python -m cleangat.distmult_vectors_page`. Supplement to [reading DistMult's vectors](distmult-vectors.md)") -> str:
    """Every label in the labeller's words with its scores, best explained first within each kind. ``folders`` are the passes' key folders; labels are beside them.

    ``kinds`` are another study's in the form of ``LABEL_PAGE``, ``plain`` the key's name for its model's own units and what one is called, and ``source`` what wrote the page and the page it supplements.
    """
    rows = []
    for folder in folders:
        written = {int(path.stem[-3:]): json.loads(path.read_text()) for path in folder.with_name(folder.name.removesuffix("-key")).rglob("labels/batch*/L1_C*.json")}
        features = json.loads((folder / "key.json").read_text())["features"]
        rows += [(r, written[r["channel"]], features) for r in load_labels([folder]) if (r["model"], r["kind"]) in {kind[:2] for kind in kinds}]
    lines = [f"# The {len(rows)} blind labels", "",
             f"*Generated by {source}, which says how the units were drawn, labelled and",
             "scored. The text is the labellers' own.*", "",
             "A unit has a high end and a low end, and a label can describe either or both. Autoencoder directions are zero at most nodes, so they have a high end only.", "",
             "- **Explained**: the share of the unit's variation the label's rule explains beyond node type, on nodes the labeller did not see.",
             "- The percentage after a description is the share of the rule's top picks that are really in the unit's strongest 1% at that end. Guessing gives 1%.",
             "- **Lipid**: yes when more than half of the 200 strongest nodes at an end are lipid pathways or lipid chemicals.", ""]
    for model, kind, title in kinds:
        mine = sorted((row for row in rows if (row[0]["model"], row[0]["kind"]) == (model, kind)), key=lambda row: -row[0]["added_r2"])
        lines += [f"## {title}", "", "| Unit | Explained | Lipid | High end | Low end |", "|---|---|---|---|---|"]
        for record, label, features in mine:
            number = record["source_channel"]
            name = "mixture" if kind == "rotated" else f"{plain[1]} {number}" if model == plain[0] else f"direction {features['trained' if kind == 'channel' else 'untrained'][number]}"

            def end(which: str) -> str:
                if model != plain[0] and which == "negative":
                    return "none (zero there)"
                if not label.get(which):
                    return "no explanation found"
                precision = (record["precision"].get(which) or {}).get("precision_at_top")
                return " ".join(label[which]["text"].replace("|", "/").split()) + (f" ({precision:.0%})" if precision is not None else "")

            lines.append(f"| {name} | {record['added_r2']:.1%} | {'yes' if record['lipid'] > 0.5 else ''} | {end('positive')} | {end('negative')} |")
        lines.append("")
    return "\n".join(lines)


FIGURES = {
    "distmult-vectors-weights": lambda r, out: figure_weights(r["scores_seed0"], out),
    "distmult-vectors-basis": lambda r, out: figure_basis(r["scores_seed0"], out),
    "distmult-vectors-concentration": lambda r, out: figure_concentration(r["scores_seed0"], out),
    "distmult-vectors-positions": lambda r, out: figure_positions(r["scores_seed0"], r["concepts_distmult"], out),
    "distmult-vectors-concepts": figure_concepts,
    "distmult-vectors-seeds": lambda r, out: figure_seeds(r["agreement"], out),
    "distmult-vectors-sae-loss": figure_sae_loss,
    "distmult-vectors-sae-scores": figure_sae_scores,
    "distmult-vectors-sae-units": figure_sae_units,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Draw the figures of docs/pilot/distmult-vectors.md")
    parser.add_argument("--results-dir", type=Path, default=Path("data/distmult_vectors"))
    parser.add_argument("--which", choices=("clean", "leaky"), default="clean", help="the DistMult to draw")
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/pilot/figures"))
    parser.add_argument("--only", choices=FIGURES, nargs="*", default=None)
    parser.add_argument("--label-keys", type=Path, nargs="+", default=[Path("data/labels/distmult_clean-key"), Path("data/labels/distmult_clean2-key")],
                        help="each labelling pass's key folder, with scores_fit.json and lipids.json")
    parser.add_argument("--positions-page", type=Path, default=Path("docs/pilot/distmult-vectors-positions.md"))
    parser.add_argument("--labels-page", type=Path, default=Path("docs/pilot/distmult-vectors-labels.md"))
    args = parser.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")  # files only; no window

    results = load(args.results_dir, args.which)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    for name in args.only or FIGURES:
        FIGURES[name](results, args.figures_dir / f"{name}.png")
        print(f"wrote {args.figures_dir / name}.png", flush=True)
    figure_labels(load_labels(args.label_keys), args.figures_dir / "distmult-vectors-labels.png")
    args.labels_page.write_text(labels_page(args.label_keys))
    args.positions_page.write_text(position_page(results["scores_seed0"], results["concepts_distmult"]))
    print(f"wrote {args.positions_page}", flush=True)


if __name__ == "__main__":
    main()
