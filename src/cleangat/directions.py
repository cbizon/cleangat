"""What a layer's channels amount to, read without any labels.

A layer gives every node 256 numbers, but the channels move together. This
asks, for each layer of each model:

  - **how many independent directions** the channels amount to, and how the
    variation is spread over them (``spectrum``);
  - **what the leading directions are**: the nodes at each end of each;
  - **whether a channel is a special direction.** Three kinds of direction are
    compared: single channels, principal directions (the layer's own axes of
    greatest variation), and random blends of channels. If the channel basis
    is privileged, channels should be more selective than random blends
    (heavier tails: a few nodes far out, most near zero), and their strongest
    nodes more alike;
  - **whether channels line up with the principal directions** or are
    themselves mixtures of them (``alignment``).

Channels are standardised first, so a wide channel counts no more than a
narrow one. Everything is computed over all nodes; no label is involved, so
there is no held-out half to protect.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from cleangat.features import GraphFacts, build_graph_facts
from cleangat.pilot_report import GRID, INK, MUTED, _strip, _style, likeness, top_nodes, type_matched

VARIANTS = {
    "plain, trained": ("plain", "checkpoint_epoch_0005"),
    "plain, untrained": ("plain", "random_init_seed_0"),
    "residual, trained": ("residual_layernorm", "checkpoint_epoch_0012"),
    "residual, untrained": ("residual_layernorm", "random_init_seed_0"),
}
KIND_COLOURS = {"channel": "#257de0", "principal": "#f47230", "blend": "#00b894"}
KIND_LABELS = {"channel": "Single\nchannel", "principal": "Principal\ndirection", "blend": "Random\nblend"}


def standardise(values: np.ndarray) -> np.ndarray:
    """(channels, nodes) float32 with each channel at mean 0 and standard deviation 1. A channel that never varies is an error."""
    z = np.asarray(values, dtype=np.float32).copy()
    z -= z.mean(axis=1, keepdims=True)
    std = z.std(axis=1, keepdims=True)
    if (std == 0).any():
        raise ValueError(f"{int((std == 0).sum())} channels never vary")
    z /= std
    return z


def spectrum(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (largest first) and eigenvectors (columns) of the channels' correlation matrix."""
    correlation = (z @ z.T).astype(np.float64) / z.shape[1]
    values, vectors = np.linalg.eigh(correlation)
    return values[::-1], vectors[:, ::-1]


def participation_ratio(eigenvalues: np.ndarray) -> float:
    """How many equally important directions the variation is worth: (sum of eigenvalues)^2 / sum of squares.

    256 channels that are all independent give 256; 256 copies of one channel give 1.
    """
    return float(eigenvalues.sum() ** 2 / (eigenvalues**2).sum())


def excess_kurtosis(units: np.ndarray) -> np.ndarray:
    """Per row: how heavy its tails are over nodes. 0 for a bell curve; large when a few nodes sit far out and the rest near zero."""
    centred = units - units.mean(axis=1, keepdims=True)
    variance = (centred**2).mean(axis=1)
    return (centred**4).mean(axis=1) / variance**2 - 3.0


def alignment(weights: np.ndarray, eigenvalues: np.ndarray, eigenvectors: np.ndarray) -> np.ndarray:
    """For each direction (a row of weights over standardised channels), the share of its variation in its single largest principal direction.

    1 means the direction *is* a principal direction; a direction spread
    evenly over many scores low. A single channel is the weight vector with
    one 1 in it.
    """
    share = (weights @ eigenvectors) ** 2 * eigenvalues
    return share.max(axis=1) / share.sum(axis=1)


def random_blends(count: int, channels: int, rng: np.random.Generator) -> np.ndarray:
    """Unit weight vectors drawn uniformly at random: the same construction as the labelling run's rotated units."""
    weights = rng.standard_normal((count, channels))
    return weights / np.linalg.norm(weights, axis=1, keepdims=True)


def end_summary(nodes: np.ndarray, facts: GraphFacts) -> dict:
    """What a set of nodes is, in a line: its commonest type and source with their shares, and three names from across it."""
    table = facts.nodes
    type_name, type_count = Counter(table.type_names[t] for t in table.primary_type[nodes]).most_common(1)[0]
    source, source_count = Counter(table.prefixes[nodes]).most_common(1)[0]
    picks = [nodes[0], nodes[len(nodes) // 3], nodes[2 * len(nodes) // 3]]
    return {"type": type_name, "type_share": type_count / len(nodes), "source": str(source), "source_share": source_count / len(nodes),
            "examples": [str(table.names[n])[:60] for n in picks]}


def analyse_layer(values: np.ndarray, facts: GraphFacts, text: np.ndarray, rng: np.random.Generator,
                  leading: int = 10, sampled: int = 48, ends: int = 2000, listed: int = 200) -> dict:
    """Everything this module reports about one layer of one model."""
    z = standardise(values)
    channels = z.shape[0]
    eigenvalues, eigenvectors = spectrum(z)
    blends = random_blends(sampled, channels, rng)
    chosen = np.sort(rng.choice(channels, min(sampled, channels), replace=False))
    weights = {"channel": np.eye(channels)[chosen], "principal": eigenvectors[:, :leading].T, "blend": blends}
    every_node = np.arange(z.shape[1])
    types = facts.nodes.primary_type

    kinds = {}
    for kind, w in weights.items():
        units = (w.astype(np.float32) @ z).astype(np.float64)
        rows = []
        for unit in units:
            for sign in (1, -1):
                top = top_nodes(unit, every_node, sign, listed)
                matched = type_matched(top, every_node, types, rng)
                rows.append({"top": likeness(top, facts, text), "type_matched": likeness(matched, facts, text)})
        kinds[kind] = {
            "kurtosis": excess_kurtosis(units).tolist(),
            # all 256 channels for the channel row, since it costs nothing
            "alignment": alignment(np.eye(channels) if kind == "channel" else w, eigenvalues, eigenvectors).tolist(),
            "likeness": rows,
        }

    described = []
    for k in range(leading):
        unit = eigenvectors[:, k].astype(np.float32) @ z
        order = np.argsort(-unit)
        described.append({"share": float(eigenvalues[k] / eigenvalues.sum()), "high": end_summary(order[:ends], facts),
                          "low": end_summary(order[::-1][:ends], facts)})
    return {"eigenvalues": eigenvalues.tolist(), "effective_directions": participation_ratio(eigenvalues), "kinds": kinds, "leading": described}


def compute(inputs_dir: Path, activations_dir: Path, layers: tuple[int, ...] = (1, 2, 3), seed: int = 0, **options) -> dict:
    facts = build_graph_facts(inputs_dir)
    text = np.load(inputs_dir / "text_embeddings.npy", mmap_mode="r")
    out: dict = {}
    for variant, (run, sub) in VARIANTS.items():
        for layer in layers:
            values = np.load(activations_dir / run / sub / f"layer_{layer}.npy")
            out.setdefault(variant, {})[str(layer)] = analyse_layer(values, facts, text, np.random.default_rng([seed, layer]), **options)
            print(f"{variant}, layer {layer}: {out[variant][str(layer)]['effective_directions']:.1f} effective directions", flush=True)
    return out


# --------------------------------------------------------------------------- figures and page


def figure_spectrum(result: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    styles = {"plain, trained": ("#257de0", "-"), "plain, untrained": ("#257de0", "--"),
              "residual, trained": ("#f47230", "-"), "residual, untrained": ("#f47230", "--")}
    layers = sorted(next(iter(result.values())))
    fig, axes = plt.subplots(1, len(layers), figsize=(5 * len(layers), 4.6), sharey=True)
    for ax, layer in zip(np.atleast_1d(axes), layers):
        for variant, (colour, dash) in styles.items():
            values = np.array(result[variant][layer]["eigenvalues"])
            ax.plot(np.arange(1, len(values) + 1), np.cumsum(values) / values.sum(), color=colour, linestyle=dash, linewidth=2, label=variant)
        ax.set_xscale("log")
        ax.set_xlabel("number of directions, largest first (log scale)", fontsize=9, color=MUTED)
        ax.set_title(f"Layer {layer}", fontsize=11, color=INK, loc="left")
        _style(ax, "both")
    np.atleast_1d(axes)[0].set_ylabel("share of the layer's variation they hold", fontsize=9, color=MUTED)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("How quickly a few directions account for a layer. Solid is trained, dashed is untrained.", fontsize=11, color=MUTED, x=0.05, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def _kind_figure(result: dict, out: Path, value, title: str, log: bool, floor: float | None = None) -> None:
    """A grid, layers down and model variants across, of one number per direction for the three kinds of direction."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    layers = sorted(next(iter(result.values())))
    fig, axes = plt.subplots(len(layers), len(VARIANTS), figsize=(4.2 * len(VARIANTS), 3.6 * len(layers)), sharey=True, squeeze=False)
    for row, layer in enumerate(layers):
        for column, variant in enumerate(VARIANTS):
            groups = []
            for kind, label in KIND_LABELS.items():
                numbers = [v if floor is None else max(v, floor) for v in value(result[variant][layer]["kinds"][kind])]
                groups.append((label, numbers, KIND_COLOURS[kind]))
            _strip(axes[row, column], groups, rng, log)
            axes[row, column].set_title(f"{variant}, layer {layer}", fontsize=10, color=INK, loc="left")
    fig.suptitle(title, fontsize=11, color=MUTED, x=0.03, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)


def _text_gain(kind: dict) -> list[float]:
    """Per pole: text similarity among its strongest 200, minus the same for random nodes of the same types."""
    return [r["top"]["cosine"] - r["type_matched"]["cosine"] for r in kind["likeness"]]


def page(result: dict) -> str:
    layers = sorted(next(iter(result.values())))
    variants = list(VARIANTS)

    def grid(title: str, cell) -> list[str]:
        lines = [f"**{title}**", "", "| Layer | " + " | ".join(v.capitalize() for v in variants) + " |", "|---|" + "---|" * len(variants)]
        lines += [f"| {layer} | " + " | ".join(cell(result[v][layer]) for v in variants) + " |" for layer in layers]
        return lines + [""]

    def three(kind_value) -> callable:
        return lambda r: " / ".join(f"{np.median(kind_value(r['kinds'][k])):.2f}" for k in KIND_LABELS)

    lines = [
        "# What a layer's 256 channels amount to", "",
        "*Generated by `python -m cleangat.directions`. Supplement to [where-we-are.md](../where-we-are.md). No labels are",
        "involved: this reads the model's activations directly.*", "",
        "## The question", "",
        "The project asks whether individual channels are interpretable. That presumes a channel is a meaningful thing to look at.",
        "A layer has 256 channels, but if they mostly move together, the layer is really doing far fewer than 256 things, and a",
        "single channel is just one view of them.", "",
        "## What was run", "",
        "For each of four models (plain and residual, each trained and untrained) and each of three layers:", "",
        "1. Standardise every channel, so wide channels count no more than narrow ones.",
        "2. Find the layer's **principal directions**: the combination of channels along which nodes vary most, then the next",
        "   most, and so on. This is principal component analysis of the 256 channels over all 316,952 nodes.",
        "3. Count how many directions the variation is really spread over.",
        "4. Compare three kinds of direction: 48 single channels, the 10 leading principal directions, and 48 random blends of",
        "   channels (built the same way as the labelling run's fake units).", "",
        "## 1. How many directions", "",
        "\"Effective directions\" is how many equally important directions the layer's variation is worth: 256 if every channel",
        "were independent, 1 if all were copies of one.", "",
    ]
    lines += grid("Effective directions, of 256", lambda r: f"{r['effective_directions']:.0f}")
    lines += grid("Share of the layer's variation in its single largest direction", lambda r: f"{r['leading'][0]['share']:.0%}")
    lines += grid("Share in its five largest", lambda r: f"{sum(d['share'] for d in r['leading'][:5]):.0%}")
    lines += ["![How quickly a few directions account for a layer](figures/directions-spectrum.png)", "",
              "## 2. Is a channel a special direction?", "",
              "If channels are the natural units, a channel should look different from an arbitrary mix of channels. Two checks.", "",
              "**Selectivity.** A selective unit is near zero at most nodes and far out at a few. That shows as heavy tails, measured by",
              "excess kurtosis: 0 for a bell curve, larger for heavier tails. Each cell is the median for single channels / principal",
              "directions / random blends.", ""]
    lines += grid("Tail heaviness (median excess kurtosis): channel / principal / blend", three(lambda k: k["kurtosis"]))
    lines += ["![Tail heaviness by kind of direction](figures/directions-kurtosis.png)", "",
              "**Do the strongest nodes have something in common?** For each direction, take the 200 nodes where it is highest (and",
              "lowest) and measure how alike their text is, compared with 200 random nodes of the same types. Zero means no more",
              "alike than chance. Each cell is the median for single channels / principal directions / random blends.", ""]
    lines += grid("Text similarity of the strongest 200, above random nodes of the same types: channel / principal / blend", three(_text_gain))
    lines += ["![Likeness of the strongest nodes by kind of direction](figures/directions-likeness.png)", "",
              "## 3. Are channels lined up with the principal directions?", "",
              "For each channel, the share of its variation that lies in a single principal direction. Near 1 would mean the channel",
              "*is* that direction. Random blends give the level expected of an arbitrary direction. Each cell is the median for all",
              "256 channels / 48 random blends.", ""]
    lines += grid("Share of a direction's variation in its largest principal direction: channel / blend",
                  lambda r: f"{np.median(r['kinds']['channel']['alignment']):.0%} / {np.median(r['kinds']['blend']['alignment']):.0%}")
    lines += ["## 4. What the leading directions are", "",
              "For the two trained models, the five largest directions of each layer. Each end is described by the 2,000 nodes",
              "furthest out: their commonest node type and source vocabulary with the share they make up, and three names from",
              "across the 2,000.", ""]
    for variant in ("plain, trained", "residual, trained"):
        for layer in layers:
            lines += [f"**{variant.capitalize()}, layer {layer}**", "", "| Direction | Share of variation | End | Mostly | Examples |", "|---|---|---|---|---|"]
            for k, d in enumerate(result[variant][layer]["leading"][:5], 1):
                for end in ("high", "low"):
                    e = d[end]
                    lines.append(f"| {k} | {d['share']:.0%} | {end} | {e['type']} {e['type_share']:.0%}; {e['source']} {e['source_share']:.0%} | "
                                 + "; ".join(x.replace("|", "/") for x in e["examples"]) + " |")
            lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Label-free analysis of each layer's directions")
    parser.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
    parser.add_argument("--activations-dir", type=Path, default=Path("data/activations"))
    parser.add_argument("--output", type=Path, default=Path("data/directions.json"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs/pilot"))
    args = parser.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")  # files only; no window

    if args.output.exists():
        result = json.loads(args.output.read_text())
    else:
        result = compute(args.inputs_dir, args.activations_dir)
        args.output.write_text(json.dumps(result) + "\n")
    figures = args.docs_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    figure_spectrum(result, figures / "directions-spectrum.png")
    _kind_figure(result, figures / "directions-kurtosis.png", lambda k: k["kurtosis"],
                 "Tail heaviness of each direction (excess kurtosis, log scale; values below 0.1 shown at 0.1). Each dot is one direction.", True, 0.1)
    _kind_figure(result, figures / "directions-likeness.png", _text_gain,
                 "Text similarity among a direction's strongest 200 nodes, above random nodes of the same types. Each dot is one pole.", False)
    (args.docs_dir / "directions.md").write_text(page(result))
    print(f"wrote {args.docs_dir / 'directions.md'}", flush=True)


if __name__ == "__main__":
    main()
