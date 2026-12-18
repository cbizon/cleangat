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
from pathlib import Path

import numpy as np
import torch

from cleangat.features import GraphFacts, build_graph_facts
from cleangat.graph_data import load_inputs
from cleangat.replace import DEFAULT_LOSS_TRIPLES, DEFAULT_RANK_TRIPLES, Harness, build_harness, fit_mask, layer_replacements, unit_sweep
from cleangat.rules import predict, type_design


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


def held_out_scores(labels: list[dict], facts: GraphFacts, activations_dir: Path, fit: np.ndarray) -> tuple[list[dict], dict]:
    """Held-out R^2 for each label, and the label and type predictions for the replacement test."""
    records, predictions = [], {}
    for label in labels:
        layer, channel = label["layer"], label["channel"]
        z = np.asarray(np.load(activations_dir / f"layer_{layer}.npy", mmap_mode="r")[channel], dtype=np.float64)
        p = predict(label, facts, z, fit)
        predictions[(layer, channel)] = {"label": p.values, "type": type_values(facts, z, fit)}
        records.append({
            "layer": layer, "channel": channel,
            "verdict": label.get("verdict"), "pole_verdicts": label.get("pole_verdicts"), "confidence": label.get("confidence"),
            "held_out_r2": p.held_out_r2, "type_only_r2": p.type_only_r2, "added_r2": p.held_out_r2 - p.type_only_r2,
            "held_out_correlation": p.held_out_correlation, "coefficients": p.coefficients,
        })
    return records, predictions


def replacement_matrices(harness: Harness, predictions: dict, mean: dict) -> dict[str, dict[int, torch.Tensor]]:
    """(nodes, channels) per layer and mode; unlabelled channels keep their own values."""
    out: dict[str, dict[int, torch.Tensor]] = {"mean": mean, "type": {}, "label": {}}
    for layer in range(1, harness.states.num_layers + 1):
        for mode in ("type", "label"):
            matrix = harness.states.z[layer].clone()
            for (lay, channel), values in predictions.items():
                if lay == layer:
                    matrix[:, channel] = torch.as_tensor(values[mode], dtype=matrix.dtype, device=matrix.device)
            out[mode][layer] = matrix
    return out


def layer_together(harness: Harness, predictions: dict, matrices: dict) -> dict[str, dict]:
    """Each layer's labelled units replaced at once in every mode, the rest untouched."""
    out = {}
    for layer in range(1, harness.states.num_layers + 1):
        channels = sorted(c for lay, c in predictions if lay == layer)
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


def main(argv: list[str] | None = None) -> None:
    from cleangat.train import pick_device

    parser = argparse.ArgumentParser(description="Score labels by held-out fit and by replacing their units")
    parser.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--activations-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-replacement", action="store_true", help="held-out fit only")
    args = parser.parse_args(argv)

    started = time.time()
    labels = load_labels(args.labels_dir)
    if not labels:
        raise SystemExit(f"No labels in {args.labels_dir}")
    facts = build_graph_facts(args.inputs_dir)
    fit = fit_mask(facts.nodes.num_nodes, args.seed)
    records, predictions = held_out_scores(labels, facts, args.activations_dir, fit)
    print(f"held-out fit for {len(records)} labels ({time.time() - started:.0f}s)", flush=True)
    out = {"checkpoint": str(args.checkpoint), "seed": args.seed, "units": records}

    if not args.no_replacement:
        device = pick_device(args.device)
        harness, baselines, info = build_harness(
            load_inputs(args.inputs_dir), args.checkpoint, device, args.seed, DEFAULT_LOSS_TRIPLES, DEFAULT_RANK_TRIPLES, 2_000_000
        )
        out["reference"] = {k: info["reference"][k] for k in ("loss", "mrr")}
        matrices = replacement_matrices(harness, predictions, baselines["mean"])
        by_unit = {(r["layer"], r["channel"]): r for r in records}
        for i, record in enumerate(unit_sweep(harness, list(predictions), matrices)):
            by_unit[(record["layer"], record["channel"])]["replacement"] = {
                mode: {k: v for k, v in values.items() if k != "per_relation_mrr"} for mode, values in record["modes"].items()
            }
            print(f"{i + 1}/{len(predictions)} units replaced ({time.time() - started:.0f}s)", flush=True)
        out["layers_together"] = layer_together(harness, predictions, matrices)
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.output} ({time.time() - started:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
