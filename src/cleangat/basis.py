"""Two label-free tests of "channels are a rotation of a few real directions".

**Spread across a basis.** Take a fixed linear reference: node type, or node
type plus the text embedding. Each direction in a layer has an R² against it.
Over any complete set of orthogonal directions, the variance-weighted mean of
that R² is the same number: it is a property of the layer, not of the basis.
What a basis can change is how unevenly the R² is spread over its members. The
principal directions spread it very unevenly. If channels are a generic
rotation they should spread it no more unevenly than a random orthogonal basis
does, and a channel's R² should follow from how much of each principal
direction it contains (``composition``).

**Shared subspace.** Individual principal directions are not well defined when
eigenvalues are close, so they can differ between two layers that span the
same thing. This compares subspaces instead: how well the leading directions
of one layer are predicted, linearly, by the leading directions of another,
against the best single direction, against the same number of random blends,
and against all 256 channels.

Channels are standardised. Everything is in-sample over all nodes: the largest
reference has about 800 columns against 316,952 nodes, so the optimism in R²
is about a quarter of a percent.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.directions import VARIANTS, random_blends, standardise
from cleangat.features import build_graph_facts

REFERENCES = ("type", "type and text")


# --------------------------------------------------------------------------- reference fits


def reference_design(types: np.ndarray, text: np.ndarray | None, chunk: int = 32768):
    """Yield the reference's columns in blocks of nodes: one indicator per node type, then the text embedding if given."""
    count = int(types.max()) + 1
    for start in range(0, len(types), chunk):
        block = types[start:start + chunk]
        indicators = np.zeros((len(block), count))
        indicators[np.arange(len(block)), block] = 1.0
        yield start, indicators if text is None else np.hstack([indicators, np.asarray(text[start:start + chunk], dtype=np.float64)])


def reference_gram(types: np.ndarray, text: np.ndarray | None) -> np.ndarray:
    """X'X for the reference, which is the same for every layer."""
    gram = None
    for _, block in reference_design(types, text):
        gram = block.T @ block if gram is None else gram + block.T @ block
    return gram


def fitted_covariance(z: np.ndarray, types: np.ndarray, text: np.ndarray | None, gram: np.ndarray) -> np.ndarray:
    """(channels, channels) covariance of the parts of the standardised channels that the reference fits.

    For a direction with weights w over the channels, its R² against the
    reference is w'Gw / w'Cw, with G this matrix and C the channels'
    correlation matrix.
    """
    cross = np.zeros((gram.shape[0], z.shape[0]))
    for start, block in reference_design(types, text):
        cross += block.T @ z[:, start:start + len(block)].T.astype(np.float64)
    coefficients = np.linalg.lstsq(gram, cross, rcond=None)[0]  # the indicators make the gram singular only if a type is empty
    return cross.T @ coefficients / z.shape[1]


def r2(weights: np.ndarray, fitted: np.ndarray, correlation: np.ndarray) -> np.ndarray:
    """R² against the reference of each direction (a row of weights over standardised channels)."""
    return np.einsum("ij,jk,ik->i", weights, fitted, weights) / np.einsum("ij,jk,ik->i", weights, correlation, weights)


def random_basis(channels: int, rng: np.random.Generator) -> np.ndarray:
    """A complete orthonormal basis drawn uniformly at random; its rows are directions."""
    q, r = np.linalg.qr(rng.standard_normal((channels, channels)))
    return (q * np.sign(np.diag(r))).T


def composition(eigenvalues: np.ndarray, eigenvectors: np.ndarray, principal_r2: np.ndarray) -> np.ndarray:
    """Each channel's R² as its make-up predicts it: the principal directions' R², weighted by the channel's variance in each.

    A standardised channel has variance 1, split over the principal directions
    as (its weight in the direction)² × the direction's eigenvalue. The
    prediction ignores how the fitted parts of different directions overlap.
    """
    return (eigenvectors**2 * eigenvalues) @ principal_r2


def spread(z: np.ndarray, types: np.ndarray, text: np.ndarray | None, gram: np.ndarray, rng: np.random.Generator, bases: int = 50) -> dict:
    """How one reference's R² is spread over the channels, the principal directions and random orthogonal bases."""
    correlation = (z @ z.T).astype(np.float64) / z.shape[1]
    fitted = fitted_covariance(z, types, text, gram)
    values, vectors = np.linalg.eigh(correlation)
    values, vectors = values[::-1], vectors[:, ::-1]
    channel = np.diag(fitted).copy()
    principal = r2(vectors.T, fitted, correlation)
    predicted = composition(values, vectors, principal)
    random_sd = np.array([r2(random_basis(len(values), rng), fitted, correlation).std() for _ in range(bases)])
    return {
        "layer_r2": float(channel.mean()),  # = trace(G) / channels, the same in every basis once weighted by variance
        "principal_weighted_r2": float((values * principal).sum() / values.sum()),
        "channel_sd": float(channel.std()),
        "principal_sd": float(np.sqrt((values * (principal - channel.mean()) ** 2).sum() / values.sum())),
        "random_basis_sd": float(random_sd.mean()),
        "random_basis_sd_range": [float(random_sd.min()), float(random_sd.max())],
        "channel_sd_above": float((random_sd < channel.std()).mean()),  # share of random bases the channels are more uneven than
        "predicted_correlation": float(np.corrcoef(predicted, channel)[0, 1]),
        "predicted_error": float(np.abs(predicted - channel).mean()),
        "channel": channel.tolist(),
        "predicted": predicted.tolist(),
    }


# --------------------------------------------------------------------------- shared subspace


def leading(correlation: np.ndarray, count: int) -> np.ndarray:
    """The ``count`` largest principal directions of a correlation matrix, as rows of weights."""
    values, vectors = np.linalg.eigh(correlation)
    return vectors[:, ::-1][:, :count].T


def predicted_share(targets: np.ndarray, predictors: np.ndarray, target_corr: np.ndarray, predictor_corr: np.ndarray, cross: np.ndarray) -> np.ndarray:
    """R² of each target direction from the predictor directions jointly.

    ``cross`` is the (predictor channels, target channels) correlation matrix
    of the two layers over the same nodes.
    """
    within = predictors @ predictor_corr @ predictors.T
    between = predictors @ cross @ targets.T  # (predictors, targets)
    # least squares, not solve: a layer has far fewer independent directions than channels, so all of them are collinear
    explained = np.einsum("pt,pt->t", between, np.linalg.lstsq(within, between, rcond=1e-10)[0])
    return explained / np.einsum("ij,jk,ik->i", targets, target_corr, targets)


def best_single(targets: np.ndarray, predictors: np.ndarray, target_corr: np.ndarray, predictor_corr: np.ndarray, cross: np.ndarray) -> np.ndarray:
    """For each target direction, the squared correlation with the single predictor direction that matches it best."""
    between = predictors @ cross @ targets.T
    scale = np.outer(np.einsum("ij,jk,ik->i", predictors, predictor_corr, predictors), np.einsum("ij,jk,ik->i", targets, target_corr, targets))
    return (between**2 / scale).max(axis=0)


def overlap(z_target: np.ndarray, z_predictor: np.ndarray, rng: np.random.Generator, sizes: tuple[int, ...] = (4, 16), draws: int = 20) -> dict:
    """How well one layer's leading directions are predicted by another's, over the same nodes."""
    nodes = z_target.shape[1]
    target_corr = (z_target @ z_target.T).astype(np.float64) / nodes
    predictor_corr = (z_predictor @ z_predictor.T).astype(np.float64) / nodes
    cross = (z_predictor @ z_target.T).astype(np.float64) / nodes
    channels = z_predictor.shape[0]
    out = {}
    for k in sizes:
        targets, predictors = leading(target_corr, k), leading(predictor_corr, k)
        arguments = (target_corr, predictor_corr, cross)
        null = np.mean([predicted_share(targets, random_blends(k, channels, rng), *arguments) for _ in range(draws)], axis=0)
        out[str(k)] = {
            "best_single": float(np.median(best_single(targets, predictors, *arguments))),
            "subspace": float(np.median(predicted_share(targets, predictors, *arguments))),
            "random_blends": float(np.median(null)),
            "all_channels": float(np.median(predicted_share(targets, np.eye(channels), *arguments))),
        }
    return out


# --------------------------------------------------------------------------- run


def pairs() -> list[tuple[str, tuple[str, int], tuple[str, int]]]:
    """(what the comparison is, target (variant, layer), predictor (variant, layer))."""
    out = []
    for variant in VARIANTS:
        out += [("next layer from the one before", (variant, later), (variant, earlier)) for earlier, later in ((1, 2), (2, 3), (1, 3))]
    for model in ("plain", "residual"):
        out += [("trained from untrained", (f"{model}, trained", layer), (f"{model}, untrained", layer)) for layer in (1, 2, 3)]
    out += [("plain from residual", ("plain, trained", layer), ("residual, trained", layer)) for layer in (1, 2, 3)]
    return out


def compute(inputs_dir: Path, activations_dir: Path, seed: int = 0) -> dict:
    facts = build_graph_facts(inputs_dir)
    types = np.asarray(facts.nodes.primary_type)
    text = np.load(inputs_dir / "text_embeddings.npy", mmap_mode="r")
    grams = {"type": reference_gram(types, None), "type and text": reference_gram(types, text)}

    def load(variant: str, layer: int) -> np.ndarray:
        run, sub = VARIANTS[variant]
        return standardise(np.load(activations_dir / run / sub / f"layer_{layer}.npy"))

    result: dict = {"spread": {}, "overlap": []}
    for variant in VARIANTS:
        for layer in (1, 2, 3):
            z = load(variant, layer)
            rng = np.random.default_rng([seed, layer])
            result["spread"].setdefault(variant, {})[str(layer)] = {
                name: spread(z, types, None if name == "type" else text, grams[name], rng) for name in REFERENCES}
            print(f"spread: {variant}, layer {layer}", flush=True)
    for what, target, predictor in pairs():
        scores = overlap(load(*target), load(*predictor), np.random.default_rng([seed, target[1], predictor[1]]))
        result["overlap"].append({"what": what, "target": list(target), "predictor": list(predictor), "sizes": scores})
        print(f"overlap: {target} from {predictor}", flush=True)
    return result


# --------------------------------------------------------------------------- page


def figure_composition(result: dict, out: Path) -> None:
    """Each channel's R² against type and text, as measured, against what its make-up of principal directions predicts."""
    import matplotlib.pyplot as plt

    from cleangat.pilot_report import INK, MUTED, _style

    variants = [v for v in VARIANTS if v.endswith("trained") and not v.endswith("untrained")]
    fig, axes = plt.subplots(len(variants), 3, figsize=(12, 4 * len(variants)), sharex=True, sharey=True, squeeze=False)
    for row, variant in enumerate(variants):
        for column, layer in enumerate(("1", "2", "3")):
            cell = result["spread"][variant][layer]["type and text"]
            ax = axes[row, column]
            ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, zorder=1)
            ax.scatter(cell["predicted"], cell["channel"], s=14, color="#257de0", alpha=0.6, edgecolor="white", linewidth=0.4, zorder=3)
            ax.set_title(f"{variant.capitalize()}, layer {layer}", fontsize=10, color=INK, loc="left")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            if row == len(variants) - 1:
                ax.set_xlabel("R² predicted from the channel's make-up", fontsize=9, color=MUTED)
            if column == 0:
                ax.set_ylabel("R² measured", fontsize=9, color=MUTED)
            _style(ax, "both")
    fig.suptitle("Each dot is one channel. R² is against node type and the text embedding. On the line, the channel is what its mix of principal directions predicts.",
                 fontsize=10, color=MUTED, x=0.05, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def page(result: dict) -> str:
    variants = list(VARIANTS)
    lines = [
        "# Are channels a rotation of a few real directions?", "",
        "*Generated by `python -m cleangat.basis`. Supplement to [where-we-are.md](../where-we-are.md). No labels are involved.*", "",
        "Two tests. The first asks whether the channel basis spreads explainability any differently from a random rotation.",
        "The second asks whether layers share a subspace even where their individual principal directions differ.", "",
        "## 1. How explainability is spread over a basis", "",
        "Take a fixed linear reference and score every direction's R² against it. Averaged over a complete orthogonal basis,",
        "weighted by variance, the answer is the same whatever the basis. So \"do channels explain better than blends on",
        "average\" has no content for a linear reference. What can differ is how unevenly the R² is spread.", "",
    ]
    for name in REFERENCES:
        lines += [f"**Reference: node {name}.** Spread is the standard deviation of R² across the members of a basis.", "",
                  "| Model | Layer | R² of the layer | Spread, principal directions | Spread, channels | Spread, random bases (range of 50) |",
                  "|---|---|---|---|---|---|"]
        for variant in variants:
            for layer in ("1", "2", "3"):
                c = result["spread"][variant][layer][name]
                low, high = c["random_basis_sd_range"]
                lines.append(f"| {variant.capitalize()} | {layer} | {c['layer_r2']:.2f} | {c['principal_sd']:.3f} | {c['channel_sd']:.3f} | "
                             f"{c['random_basis_sd']:.3f} ({low:.3f} to {high:.3f}) |")
        lines.append("")
    lines += ["**Does a channel's make-up predict its R²?** A channel's variance splits over the principal directions. Weighting",
              "each direction's R² by that split gives a prediction for the channel. Reference: node type and text.", "",
              "| Model | Layer | Correlation of predicted with measured, over 256 channels | Mean absolute error |", "|---|---|---|---|"]
    for variant in variants:
        for layer in ("1", "2", "3"):
            c = result["spread"][variant][layer]["type and text"]
            lines.append(f"| {variant.capitalize()} | {layer} | {c['predicted_correlation']:.2f} | {c['predicted_error']:.3f} |")
    lines += ["", "![Measured against predicted R² per channel](figures/basis-composition.png)", "",
              "## 2. Do layers share a subspace?", "",
              "Each row predicts the leading principal directions of one layer from another layer, over the same nodes. Each cell",
              "is the median R² over the target's leading directions.", "",
              "- **Best single**: the one leading direction of the other layer that matches best.",
              "- **Subspace**: the other layer's leading directions together.",
              "- **Random blends**: the same number of random blends of the other layer's channels.",
              "- **All channels**: everything in the other layer; the ceiling.", ""]
    for what in dict.fromkeys(row["what"] for row in result["overlap"]):
        for k in ("4", "16"):
            lines += [f"**{what.capitalize()}, leading {k} directions**", "",
                      "| Target | Predicted from | Best single | Subspace | Random blends | All channels |", "|---|---|---|---|---|---|"]
            for row in result["overlap"]:
                if row["what"] != what:
                    continue
                s = row["sizes"][k]
                lines.append(f"| {row['target'][0].capitalize()}, layer {row['target'][1]} | {row['predictor'][0].capitalize()}, layer {row['predictor'][1]} | "
                             f"{s['best_single']:.2f} | {s['subspace']:.2f} | {s['random_blends']:.2f} | {s['all_channels']:.2f} |")
            lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Label-free tests of whether channels are a rotation of a few directions")
    parser.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
    parser.add_argument("--activations-dir", type=Path, default=Path("data/activations"))
    parser.add_argument("--output", type=Path, default=Path("data/basis.json"))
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
    figure_composition(result, figures / "basis-composition.png")
    (args.docs_dir / "basis.md").write_text(page(result))
    print(f"wrote {args.docs_dir / 'basis.md'}", flush=True)


if __name__ == "__main__":
    main()
