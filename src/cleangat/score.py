"""Score written labels: on held-out nodes, and by replacing the units in the model.

Two tests per label, each against node type, which labels get for free:

1. **Held-out fit.** The label's prediction (per-type intercepts plus its
   fitted terms, fitted on the fitting half) against the unit's real values
   on the other half, which the labeller never saw. Reported next to what
   node type alone gives there.

2. **Replacement.** The unit is overwritten at every node with the label's
   prediction and the model rescored (``replace``). Modes, all read against
   mean-ablation:
     - ``mean``: a constant, the unit switched off;
     - ``type``: the per-type means, the free part of every label;
     - ``label``: the label's prediction;
   by KL, loss and MRR recovery. Single units are small (results in
   docs/replacement-first-look.md), so KL recovery is the per-unit measure,
   and the layer test below is the one with power.

3. **Together.** Every labelled unit of a layer replaced at once, in each
   mode, with the layer's other units left alone.
"""

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from cleangat.features import GraphFacts, build_graph_facts
from cleangat.graph_data import load_inputs
from cleangat.replace import DEFAULT_LOSS_TRIPLES, DEFAULT_RANK_TRIPLES, Harness, build_harness, fit_mask, layer_replacements, unit_sweep
from cleangat.dossier import selection_accuracy, strongest_mask
from cleangat.rules import evaluate, predict, terms, type_design


def load_labels(labels_dir: Path) -> list[dict]:
    """Every label file, sorted by unit; a label naming a different unit than its file is an error."""
    labels = []
    for path in sorted(labels_dir.glob("L*_C*.json")):
        label = json.loads(path.read_text())
        layer, channel = int(path.stem[1]), int(path.stem.split("_C")[1])
        if (label.get("layer"), label.get("channel")) != (layer, channel):
            raise ValueError(f"{path.name} labels unit {label.get('layer')}:{label.get('channel')}")
        labels.append(label)
    return labels


def type_values(facts: GraphFacts, z: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """The per-type fit every label starts from."""
    design = type_design(facts, fit)
    coef, *_ = np.linalg.lstsq(design[fit], z[fit], rcond=None)
    return design @ coef


def label_precision(label: dict, facts: GraphFacts, z: np.ndarray, fit: np.ndarray, coefficients: dict) -> dict:
    """Each pole's precision and recall, beside its fit.

    A label can add almost no R^2 and still name the right nodes, when node
    type already supplies the pole's mean and the rule supplies the ordering
    within it. Two labellers found poles like that at 33-37% precision with
    under 0.01 added R^2, so a score read from loss or R^2 alone would call
    them node type and be wrong.
    """
    out = {}
    for pole, sign in (("positive", 1), ("negative", -1)):
        if not label.get(pole):
            continue
        high, base = strongest_mask(fit, z, sign)
        parts = [evaluate(t, facts) for t in terms(label[pole])]
        weights = [coefficients.get(f"{pole}[{i}]", 0.0) for i in range(len(parts))]
        flagged = np.any([p != 0 for p in parts], axis=0)
        contribution = sum(w * v for w, v in zip(weights, parts)) * sign
        out[pole] = {"base_rate": base, **selection_accuracy(fit, high, flagged, contribution)}
    return out


def held_out_scores(
    labels: list[dict], facts: GraphFacts, activations_dir: Path, fit: np.ndarray,
    sink: Callable[[int, int, str, np.ndarray], None] | None = None,
) -> list[dict]:
    """Held-out R^2 for each label.

    ``sink(layer, channel, mode, values)`` receives the label's prediction
    (mode ``label``) and the per-type fit (mode ``type``) for each unit, so a
    caller can write them straight into replacement matrices. Holding them
    all would take ~5 MB a unit, too much for 768 units in an ASHE pod.
    """
    records = []
    for label in labels:
        layer, channel = label["layer"], label["channel"]
        z = np.asarray(np.load(activations_dir / f"layer_{layer}.npy", mmap_mode="r")[channel], dtype=np.float64)
        p = predict(label, facts, z, fit)
        if sink is not None:
            sink(layer, channel, "label", p.values)
            sink(layer, channel, "type", type_values(facts, z, fit))
        records.append({
            "layer": layer, "channel": channel,
            "precision": label_precision(label, facts, z, fit, p.coefficients),
            "verdict": label.get("verdict"), "pole_verdicts": label.get("pole_verdicts"), "confidence": label.get("confidence"),
            "held_out_r2": p.held_out_r2, "type_only_r2": p.type_only_r2, "added_r2": p.held_out_r2 - p.type_only_r2,
            "held_out_correlation": p.held_out_correlation, "coefficients": p.coefficients,
        })
    return records


def replacement_matrices(harness: Harness, mean: dict) -> tuple[dict[str, dict[int, torch.Tensor]], Callable]:
    """(nodes, channels) per layer and mode, starting as the unit's own values, and a sink that fills them."""
    out: dict[str, dict[int, torch.Tensor]] = {"mean": mean, "type": {}, "label": {}}
    for layer in range(1, harness.states.num_layers + 1):
        for mode in ("type", "label"):
            out[mode][layer] = harness.states.z[layer].clone()

    def sink(layer: int, channel: int, mode: str, values: np.ndarray) -> None:
        matrix = out[mode][layer]
        matrix[:, channel] = torch.as_tensor(values, dtype=matrix.dtype, device=matrix.device)

    return out, sink


def layer_together(harness: Harness, units: list[tuple[int, int]], matrices: dict) -> dict[str, dict]:
    """Each layer's labelled units replaced at once in every mode, the rest untouched."""
    out = {}
    for layer in range(1, harness.states.num_layers + 1):
        channels = sorted(c for lay, c in units if lay == layer)
        if not channels:
            continue
        index = torch.as_tensor(channels, device=harness.device)
        modes = {}
        for mode, by_layer in matrices.items():
            z = harness.states.z[layer].clone()
            z[:, index] = by_layer[layer][:, index]
            modes[mode] = z
        result = layer_replacements(harness, layer, modes)
        out[str(layer)] = {"channels": channels, **{m: {k: v for k, v in r.items() if not k.startswith("per_relation")} for m, r in result.items()}}
    return out


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--activations-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-replacement", action="store_true", help="held-out fit only")


def main(argv: list[str] | None = None) -> None:
    from cleangat.train import pick_device

    parser = argparse.ArgumentParser(description="Score labels by held-out fit and by replacing their units")
    add_arguments(parser)
    args = parser.parse_args(argv)

    started = time.time()
    labels = load_labels(args.labels_dir)
    if not labels:
        raise SystemExit(f"No labels in {args.labels_dir}")
    facts = build_graph_facts(args.inputs_dir)
    fit = fit_mask(facts.nodes.num_nodes, args.seed)
    out = {"checkpoint": str(args.checkpoint), "seed": args.seed}
    if args.no_replacement:
        out["units"] = held_out_scores(labels, facts, args.activations_dir, fit)
    else:
        device = pick_device(args.device)
        harness, baselines, info = build_harness(
            load_inputs(args.inputs_dir), args.checkpoint, device, args.seed, DEFAULT_LOSS_TRIPLES, DEFAULT_RANK_TRIPLES, 2_000_000
        )
        out["reference"] = {k: info["reference"][k] for k in ("loss", "mrr")}
        matrices, sink = replacement_matrices(harness, baselines["mean"])
        out["units"] = held_out_scores(labels, facts, args.activations_dir, fit, sink)
        print(f"held-out fit for {len(labels)} labels ({time.time() - started:.0f}s)", flush=True)
        units = [(r["layer"], r["channel"]) for r in out["units"]]
        by_unit = {(r["layer"], r["channel"]): r for r in out["units"]}
        for i, record in enumerate(unit_sweep(harness, units, matrices)):
            by_unit[(record["layer"], record["channel"])]["replacement"] = {
                mode: {k: v for k, v in values.items() if k != "per_relation_mrr"} for mode, values in record["modes"].items()
            }
            if i % 16 == 0:
                print(f"{i + 1}/{len(units)} units replaced ({time.time() - started:.0f}s)", flush=True)
        out["layers_together"] = layer_together(harness, units, matrices)
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.output} ({time.time() - started:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
