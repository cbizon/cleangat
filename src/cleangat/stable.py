"""What training adds that a second seed also finds: a layer split into three parts, with no labels.

A unit's value at a node is built from the node's neighbours, so its
strongest nodes are a region of the graph and a label describes the region.
Much of that is there before training. This asks what is left when the unit
is defined as what is *stable across seeds and absent before training*.

For one layer of one trained run (the target), over all nodes:

  - **before**: the part of the layer a reference predicts linearly. The
    reference is the same layer of the untrained model; a stricter one adds
    node type, the text embedding and every other untrained layer.
  - **shared**: the part of what is left that the same layer of another run
    predicts, once the reference has been taken out of that run too. With the
    second seed as the other run this is what training reproducibly adds.
  - **own**: the rest. New with training, and specific to this run.

The three parts are orthogonal over nodes and add up to the layer, so their
variances add up to the layer's. Each part is itself a (channels, nodes)
array, so it has principal directions, an effective number of them, and
strongest nodes like any layer.

Channels are standardised. Everything is in-sample: the largest reference
has about 1,900 columns against 316,952 nodes.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.basis import fitted_covariance, r2, reference_gram
from cleangat.directions import end_summary, excess_kurtosis, participation_ratio, standardise
from cleangat.features import build_graph_facts
from cleangat.runs import RUNS

MODELS = ("plain", "residual")
LAYERS = (1, 2, 3)
PARTS = ("before", "shared", "own")
DESCRIBED = 8
CHUNK = 32768


def cross(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """x y' over nodes in float64, for (rows, nodes) float32 arrays, a block of nodes at a time."""
    out = np.zeros((x.shape[0], y.shape[0]))
    for start in range(0, x.shape[1], CHUNK):
        out += x[:, start:start + CHUNK].astype(np.float64) @ y[:, start:start + CHUNK].astype(np.float64).T
    return out


def fitted(targets: np.ndarray, predictors: np.ndarray) -> np.ndarray:
    """The least-squares fit of each target row from the predictor rows, over nodes. No intercept: rows are centred or the predictors span one.

    Least squares, not solve: a layer has far fewer independent directions
    than channels, so its channels are collinear.
    """
    coefficients = np.linalg.lstsq(cross(predictors, predictors), cross(predictors, targets), rcond=1e-10)[0]
    out = np.empty_like(targets)
    for start in range(0, targets.shape[1], CHUNK):
        out[:, start:start + CHUNK] = coefficients.T.astype(np.float32) @ predictors[:, start:start + CHUNK]
    return out


def split(target: np.ndarray, reference: np.ndarray, other: np.ndarray) -> dict[str, np.ndarray]:
    """``target`` as before + shared + own, each (channels, nodes). See the module docstring."""
    before = fitted(target, reference)
    new = target - before
    shared = fitted(new, other - fitted(other, reference))
    return {"before": before, "shared": shared, "own": new - shared}


def covariance(part: np.ndarray) -> np.ndarray:
    return cross(part, part) / part.shape[1]


def spectrum_of(part: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (largest first, floored at 0) and eigenvectors (columns) of a part's covariance over channels."""
    values, vectors = np.linalg.eigh(covariance(part))
    return np.clip(values[::-1], 0.0, None), vectors[:, ::-1]


def account(parts: dict[str, np.ndarray], floor: float = 0.01) -> dict:
    """Per part: its share of the layer's variation, how many equal directions that is worth, and how many are not small.

    ``above_floor`` counts the part's principal directions that each hold more
    than ``floor`` of the whole layer's variation.
    """
    total = sum(float((part.astype(np.float64) ** 2).sum()) for part in parts.values()) / next(iter(parts.values())).shape[1]
    out = {}
    for name, part in parts.items():
        values, _ = spectrum_of(part)
        out[name] = {"share": float(values.sum() / total), "effective_directions": participation_ratio(values) if values.sum() > 0 else 0.0,
                     "above_floor": int((values / total > floor).sum()), "largest": (values[:16] / total).tolist()}
    return out


def describe(parts: dict[str, np.ndarray], types: np.ndarray, text, grams: dict, facts, count: int = DESCRIBED, ends: int = 2000) -> list[dict]:
    """The largest directions of the shared part: size, how reproducible, what explains them and what is at each end.

    A direction is a combination of channels. ``reproduced`` is the share of
    that combination's *new* variation (shared + own) that the other run
    predicts: 1 if the combination reads out only shared structure. ``type_r2`` and ``type_and_text_r2``
    are of the shared part along the direction.
    """
    shared, new = parts["shared"], parts["shared"] + parts["own"]
    total = sum(float((part.astype(np.float64) ** 2).sum()) for part in parts.values()) / shared.shape[1]
    values, vectors = spectrum_of(shared)
    weights = vectors[:, :count].T
    shared_cov = covariance(shared)
    new_variance = np.einsum("ij,jk,ik->i", weights, covariance(new), weights)
    by_type = r2(weights, fitted_covariance(shared, types, None, grams["type"]), shared_cov)
    by_text = r2(weights, fitted_covariance(shared, types, text, grams["type and text"]), shared_cov)
    units = weights.astype(np.float32) @ shared
    tails = excess_kurtosis(units.astype(np.float64))
    out = []
    for k, unit in enumerate(units):
        order = np.argsort(-unit)
        out.append({"share": float(values[k] / total), "reproduced": float(values[k] / new_variance[k]), "type_r2": float(by_type[k]),
                    "type_and_text_r2": float(by_text[k]), "kurtosis": float(tails[k]),
                    "high": end_summary(order[:ends], facts), "low": end_summary(order[::-1][:ends], facts)})
    return out


def strict_reference(types: np.ndarray, text, untrained: list[np.ndarray]) -> np.ndarray:
    """(columns, nodes) float32: an indicator per node type, the text embedding, and every untrained layer given."""
    indicators = np.zeros((int(types.max()) + 1, len(types)), dtype=np.float32)
    indicators[types, np.arange(len(types))] = 1.0
    return np.vstack([indicators, np.asarray(text, dtype=np.float32).T, *untrained])


def compute(inputs_dir: Path, activations_dir: Path) -> dict:
    facts = build_graph_facts(inputs_dir)
    types = np.asarray(facts.nodes.primary_type)
    text = np.load(inputs_dir / "text_embeddings.npy", mmap_mode="r")
    grams = {"type": reference_gram(types, None), "type and text": reference_gram(types, text)}

    def load(run: str, layer: int) -> np.ndarray:
        folder, sub = RUNS[run]
        return standardise(np.load(activations_dir / folder / sub / f"layer_{layer}.npy"))

    result: dict = {"layers": []}
    for model in MODELS:
        strict = strict_reference(types, text, [load(f"{model}, untrained", layer) for layer in (0, *LAYERS)])
        for layer in LAYERS:
            first, second, untrained = (load(f"{model}, {which}", layer) for which in ("first seed", "second seed", "untrained"))
            parts = split(first, untrained, second)
            row = {"model": model, "layer": layer, "first from second": account(parts),
                   "directions": describe(parts, types, text, grams, facts)}
            del parts
            row["second from first"] = account(split(second, untrained, first))
            row["strict"] = account(split(first, strict, second))
            other_model = next(m for m in MODELS if m != model)
            for name, run in (("other architecture", f"{other_model}, first seed"), ("no text", f"{model}, no text")):
                row[name] = account(split(first, untrained, load(run, layer)))
            result["layers"].append(row)
            print(f"{model}, layer {layer}: " + ", ".join(f"{p} {row['first from second'][p]['share']:.0%}" for p in PARTS), flush=True)
    return result


# --------------------------------------------------------------------------- page


def figure_parts(result: dict, out: Path) -> None:
    """Each layer's variation as three stacked parts, for the first seed with the second as the other run."""
    import matplotlib.pyplot as plt

    from cleangat.pilot_report import INK, MUTED, _style

    colours = {"before": "#b8c2cc", "shared": "#257de0", "own": "#f47230"}
    names = {"before": "Predicted by the untrained layer", "shared": "New, and predicted by the second seed", "own": "New, and specific to this seed"}
    fig, ax = plt.subplots(figsize=(9, 4.2))
    labels = []
    for i, row in enumerate(result["layers"]):
        bottom = 0.0
        for part in PARTS:
            share = row["first from second"][part]["share"]
            ax.bar(i, share, bottom=bottom, color=colours[part], edgecolor="white", width=0.7, label=names[part] if i == 0 else None)
            ax.text(i, bottom + share / 2, f"{share:.0%}", ha="center", va="center", fontsize=9, color=INK)
            bottom += share
        labels.append(f"{row['model'].capitalize()}\nlayer {row['layer']}")
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    ax.set_ylabel("share of the layer's variation", fontsize=9, color=MUTED)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    _style(ax, "y")
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def page(result: dict) -> str:
    def cells(a: dict) -> str:
        return " | ".join(f"{a[p]['share']:.0%}" for p in PARTS)

    lines = [
        "# What does training add that a second seed also finds?", "",
        "*Generated by `python -m cleangat.stable`. Supplement to [where-we-are.md](../where-we-are.md). No labels are involved.*", "",
        "What these tables show and do not show is written up in [what \"already clean\" can mean](clean.md).", "",
        "## The question", "",
        "- A unit's value at a node is built from the node's neighbours, so a unit's strongest nodes are a region of the graph.",
        "  Much of that structure is in the layer before any training, and a label describes it as readily there.",
        "- A channel has no counterpart in a second training run ([runs](runs.md)).",
        "- So define the thing to describe as what is **shared across seeds and absent before training**, and count it first.", "",
        "## What was run", "",
        "Each layer of a trained run is split, over all 316,952 nodes, into three parts that add up to the layer:", "",
        "- **Before**: what the same layer of the untrained model predicts linearly.",
        "- **Shared**: what the second seed's layer predicts of the remainder, after the untrained layer is taken out of it too.",
        "- **Own**: the rest. New with training, and specific to this run.", "",
        "The parts are uncorrelated over nodes, so their shares of the layer's variation add to 100%.", "",
        "## 1. How much of a layer is in each part", "",
        "| Model | Layer | Target | Before | Shared | Own |", "|---|---|---|---|---|---|",
    ]
    for row in result["layers"]:
        for target, key in (("First seed", "first from second"), ("Second seed", "second from first")):
            lines.append(f"| {row['model'].capitalize()} | {row['layer']} | {target} | {cells(row[key])} |")
    lines += ["", "![The three parts of each layer](figures/stable-parts.png)", "",
              "## 2. How many directions the shared part amounts to", "",
              "For the first seed. A part is itself a set of 256 columns over nodes, so it has principal directions.", "",
              "- **Effective directions**: how many equally important directions the part's variation is worth.",
              "- **Above 1%**: how many of the part's directions each hold more than 1% of the *whole layer's* variation.",
              "- **Largest**: the share of the whole layer's variation in the part's largest direction.", "",
              "| Model | Layer | Part | Share of the layer | Effective directions | Above 1% | Largest |", "|---|---|---|---|---|---|---|"]
    for row in result["layers"]:
        for part in PARTS:
            a = row["first from second"][part]
            lines.append(f"| {row['model'].capitalize()} | {row['layer']} | {part.capitalize()} | {a['share']:.0%} | {a['effective_directions']:.0f} | "
                         f"{a['above_floor']} | {a['largest'][0]:.1%} |")
    lines += ["", "## 3. Does the answer depend on what counts as \"before\", or on which run is the other one?", "",
              "For the first seed. Each row changes one thing from section 1.", "",
              "- **Stricter reference**: \"before\" is node type, the text embedding, the untrained input projection and all three",
              "  untrained layers together, not just the same untrained layer.",
              "- **Other architecture** and **no text**: the other run is the other architecture's first seed, or this",
              "  architecture trained without text. \"Shared\" is then what training adds that such a run also has.", "",
              "| Model | Layer | Reference for \"before\" | Other run | Before | Shared | Own |", "|---|---|---|---|---|---|---|"]
    for row in result["layers"]:
        for reference, other, key in (("Same untrained layer", "Second seed", "first from second"), ("Stricter", "Second seed", "strict"),
                                      ("Same untrained layer", "Other architecture", "other architecture"),
                                      ("Same untrained layer", "No text", "no text")):
            lines.append(f"| {row['model'].capitalize()} | {row['layer']} | {reference} | {other} | {cells(row[key])} |")
    lines += ["", "## 4. What the largest shared directions are", "",
              f"The {DESCRIBED} largest directions of the shared part of the first seed, per layer.", "",
              "- **Share**: of the whole layer's variation.",
              "- **Reproduced**: a direction is a combination of channels. Of that combination's new variation (shared and own), the",
              "  share the second seed predicts.",
              "- **Type** and **type and text**: R² of the direction against node type, and against node type with the text embedding.",
              "- **Tails**: excess kurtosis. 0 for a bell curve; large when a few nodes sit far out.",
              "- Each end is the 2,000 nodes furthest out: commonest node type and source with their shares, and three names.", ""]
    for row in result["layers"]:
        lines += [f"**{row['model'].capitalize()}, layer {row['layer']}**", "",
                  "| Direction | Share | Reproduced | Type | Type and text | Tails | End | Mostly | Examples |", "|---|---|---|---|---|---|---|---|---|"]
        for k, d in enumerate(row["directions"], 1):
            for end in ("high", "low"):
                e = d[end]
                lines.append(f"| {k} | {d['share']:.1%} | {d['reproduced']:.0%} | {d['type_r2']:.2f} | {d['type_and_text_r2']:.2f} | {d['kurtosis']:.1f} | {end} | "
                             f"{e['type']} {e['type_share']:.0%}; {e['source']} {e['source_share']:.0%} | "
                             + "; ".join(x.replace("|", "/") for x in e["examples"]) + " |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Split each trained layer into what was there before training, what a second seed shares, and the rest")
    parser.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
    parser.add_argument("--activations-dir", type=Path, default=Path("data/activations"))
    parser.add_argument("--output", type=Path, default=Path("data/stable.json"))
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
    figure_parts(result, figures / "stable-parts.png")
    (args.docs_dir / "stable.md").write_text(page(result))
    print(f"wrote {args.docs_dir / 'stable.md'}", flush=True)


if __name__ == "__main__":
    main()
