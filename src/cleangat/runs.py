"""What further training runs share with the first two: a second seed, and node features with no text in them.

Label-free, over all nodes, from each run's unit activations.

**A second seed.** Two runs that differ only in their random seed start from
different weights. If they end up spanning the same subspace layer by layer,
but their channels do not pair up, then the subspace is what training finds
and the channel basis is where each run happened to land. Channel pairing is
judged against a random orthogonal basis of the other run's layer: an
arbitrary basis of the right space, which is what "the channels carry
nothing beyond the space" predicts.

**No text.** Runs trained on fixed random node features in place of the text
embeddings (``cleangat.random_features``). How many directions their layers
have, how much of them node type and the real text still explain (the text
can only get in through the graph), what their largest directions are, and
how much of the with-text models' layers they can predict.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.basis import best_single, fitted_covariance, overlap, predicted_share, random_basis, reference_gram
from cleangat.directions import end_summary, participation_ratio, spectrum, standardise
from cleangat.features import build_graph_facts

RUNS = {
    "plain, first seed": ("plain", "checkpoint_epoch_0005"),
    "plain, second seed": ("plain_seed1", "checkpoint_epoch_0005"),
    "plain, untrained": ("plain", "random_init_seed_0"),
    "plain, no text": ("plain_random_text", "checkpoint_epoch_0003"),
    "plain, no text, untrained": ("plain_random_text", "random_init_seed_0"),
    "residual, first seed": ("residual_layernorm", "checkpoint_epoch_0012"),
    "residual, second seed": ("residual_layernorm_seed1", "checkpoint_epoch_0012"),
    "residual, untrained": ("residual_layernorm", "random_init_seed_0"),
    "residual, no text": ("residual_layernorm_random_text", "checkpoint_epoch_0002"),
    "residual, no text, untrained": ("residual_layernorm_random_text", "random_init_seed_0"),
}
LAYERS = (1, 2, 3)
TOP = 16


def comparisons() -> list[tuple[str, str, str]]:
    """(what the comparison is, target run, predictor run); each is made layer by layer."""
    out = []
    for model in ("plain", "residual"):
        out += [
            ("the first seed from the second", f"{model}, first seed", f"{model}, second seed"),
            ("with text from without", f"{model}, first seed", f"{model}, no text"),
            ("without text from with", f"{model}, no text", f"{model}, first seed"),
            ("no text: trained from untrained", f"{model}, no text", f"{model}, no text, untrained"),
        ]
    return out


def channel_match(z_target: np.ndarray, z_predictor: np.ndarray, rng: np.random.Generator, draws: int = 5) -> dict:
    """Whether the target's channels pair up with the predictor's channels, or only with the predictor's space.

    For each target channel: the squared correlation with the predictor
    channel that matches it best; the same against a random orthogonal basis
    of the predictor's layer; and its R² from all the predictor's channels
    together. Medians over target channels.
    """
    nodes, channels = z_target.shape[1], z_target.shape[0]
    target_corr = (z_target @ z_target.T).astype(np.float64) / nodes
    predictor_corr = (z_predictor @ z_predictor.T).astype(np.float64) / nodes
    cross = (z_predictor @ z_target.T).astype(np.float64) / nodes
    identity = np.eye(channels)
    arguments = (target_corr, predictor_corr, cross)
    random = np.mean([np.median(best_single(identity, random_basis(channels, rng), *arguments)) for _ in range(draws)])
    return {"best_channel": float(np.median(best_single(identity, identity, *arguments))), "best_random_direction": float(random),
            "all_channels": float(np.median(predicted_share(identity, identity, *arguments)))}


def describe(z: np.ndarray, types: np.ndarray, text, grams: dict, facts, leading: int = 3, ends: int = 2000) -> dict:
    """One layer of one run: how many directions, how much type and the real text explain, and what its largest directions are."""
    values, vectors = spectrum(z)
    out = {"effective_directions": participation_ratio(values), "top_share": float(values[:TOP].sum() / values.sum()),
           "type_r2": float(np.diag(fitted_covariance(z, types, None, grams["type"])).mean()),
           "type_and_text_r2": float(np.diag(fitted_covariance(z, types, text, grams["type and text"])).mean()), "leading": []}
    for k in range(leading):
        unit = vectors[:, k].astype(np.float32) @ z
        order = np.argsort(-unit)
        out["leading"].append({"share": float(values[k] / values.sum()), "high": end_summary(order[:ends], facts), "low": end_summary(order[::-1][:ends], facts)})
    return out


def compute(inputs_dir: Path, activations_dir: Path, seed: int = 0) -> dict:
    facts = build_graph_facts(inputs_dir)
    types = np.asarray(facts.nodes.primary_type)
    text = np.load(inputs_dir / "text_embeddings.npy", mmap_mode="r")  # always the real text: the reference, not the model's input
    grams = {"type": reference_gram(types, None), "type and text": reference_gram(types, text)}

    def load(run: str, layer: int) -> np.ndarray:
        folder, sub = RUNS[run]
        return standardise(np.load(activations_dir / folder / sub / f"layer_{layer}.npy"))

    result: dict = {"layers": {}, "comparisons": []}
    for run in RUNS:
        result["layers"][run] = {str(layer): describe(load(run, layer), types, text, grams, facts) for layer in LAYERS}
        print(f"described {run}", flush=True)
    for what, target, predictor in comparisons():
        for layer in LAYERS:
            z_target, z_predictor = load(target, layer), load(predictor, layer)
            rng = np.random.default_rng([seed, layer])
            result["comparisons"].append({"what": what, "target": target, "predictor": predictor, "layer": layer,
                                          "directions": overlap(z_target, z_predictor, rng, sizes=(TOP,)),
                                          "channels": channel_match(z_target, z_predictor, rng)})
        print(f"compared {target} from {predictor}", flush=True)
    return result


def page(result: dict) -> str:
    lines = [
        "# A second seed, and training without text", "",
        "*Generated by `python -m cleangat.runs`. Supplement to [where-we-are.md](../where-we-are.md). No labels are involved.*", "",
        "## 1. What each run's layers look like", "",
        "- **Effective directions**: how many equally important directions the layer's variation is worth, of 256.",
        f"- **In the {TOP} largest**: the share of the layer's variation in its {TOP} largest principal directions.",
        "- **Type** and **type and text**: how much of the layer node type explains, and node type with the real text embedding.",
        "  For the no-text runs the model never saw the text, so anything the text adds reached the layer through the graph.", "",
        f"| Run | Layer | Effective directions | In the {TOP} largest | Type | Type and text |", "|---|---|---|---|---|---|",
    ]
    for run, layers in result["layers"].items():
        for layer, d in layers.items():
            lines.append(f"| {run.capitalize()} | {layer} | {d['effective_directions']:.0f} | {d['top_share']:.0%} | {d['type_r2']:.2f} | {d['type_and_text_r2']:.2f} |")
    lines += ["", "## 2. Do two runs share a subspace, and do their channels pair up?", "",
              "Each row predicts one run's layer from the same layer of another run, over the same nodes. Medians.", "",
              f"- **Directions, best single**: for each of the target's {TOP} largest directions, the best single one of the other run's {TOP} largest.",
              f"- **Directions, together**: the other run's {TOP} largest directions jointly.",
              f"- **Directions, random blends**: {TOP} random blends of the other run's channels.",
              "- **Channel, best channel**: for each target channel, the other run's best-matching channel.",
              "- **Channel, best random direction**: the same against a random orthogonal basis of the other run's layer. If the",
              "  channels pair up no better than this, the runs share a space and not a basis.",
              "- **Channel, from all channels**: how much of a target channel the other run's whole layer predicts.", ""]
    for what in dict.fromkeys(row["what"] for row in result["comparisons"]):
        lines += [f"**{what.capitalize()}**", "",
                  "| Target | Predicted from | Layer | Directions, best single | Directions, together | Directions, random blends | "
                  "Channel, best channel | Channel, best random direction | Channel, from all channels |", "|---|---|---|---|---|---|---|---|---|"]
        for row in result["comparisons"]:
            if row["what"] != what:
                continue
            d, c = row["directions"][str(TOP)], row["channels"]
            lines.append(f"| {row['target'].capitalize()} | {row['predictor'].capitalize()} | {row['layer']} | {d['best_single']:.2f} | {d['subspace']:.2f} | "
                         f"{d['random_blends']:.2f} | {c['best_channel']:.2f} | {c['best_random_direction']:.2f} | {c['all_channels']:.2f} |")
        lines.append("")
    lines += ["## 3. The largest directions of the no-text runs", "",
              "Each end is described by the 2,000 nodes furthest out: their commonest node type and source vocabulary with the",
              "share they make up, and three names from across the 2,000.", ""]
    for run in (r for r in result["layers"] if "no text" in r and "untrained" not in r):
        for layer, d in result["layers"][run].items():
            lines += [f"**{run.capitalize()}, layer {layer}**", "", "| Direction | Share of variation | End | Mostly | Examples |", "|---|---|---|---|---|"]
            for k, direction in enumerate(d["leading"], 1):
                for end in ("high", "low"):
                    e = direction[end]
                    lines.append(f"| {k} | {direction['share']:.0%} | {end} | {e['type']} {e['type_share']:.0%}; {e['source']} {e['source_share']:.0%} | "
                                 + "; ".join(x.replace("|", "/") for x in e["examples"]) + " |")
            lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="What a second seed and no-text runs share with the first two runs")
    parser.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
    parser.add_argument("--activations-dir", type=Path, default=Path("data/activations"))
    parser.add_argument("--output", type=Path, default=Path("data/runs_compared.json"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs/pilot"))
    args = parser.parse_args(argv)
    if args.output.exists():
        result = json.loads(args.output.read_text())
    else:
        result = compute(args.inputs_dir, args.activations_dir)
        args.output.write_text(json.dumps(result) + "\n")
    (args.docs_dir / "runs.md").write_text(page(result))
    print(f"wrote {args.docs_dir / 'runs.md'}", flush=True)


if __name__ == "__main__":
    main()
