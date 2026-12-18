"""Assemble the files the labelling dashboard reads, from the experiment's outputs.

Three files per build, all JSON lists of flat rows (nested values as JSON text):

- ``units.json``: every unit of every run, labelled or not. From the
  per-unit replacement sweep (how much switching it off costs, how much
  node type recovers) and the top-node lists (how type-pure and how
  block-like each pole is). Labelled units also carry their verdict and
  scores.
- ``labels.json``: one row per labelled unit: the label's text and rules,
  verdicts, the labeller's evidence, its held-out and replacement scores,
  and an excerpt of its dossier (strongest families per pole, type mix).
- ``layers.json``: one row per run and layer: whole-layer replacement,
  weak-activation flattening, and all labelled units replaced together.

Inputs are read where the pipeline writes them, under ``data/``; a missing
one is an error, except that runs without labels or scores yet get none.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.families import effective_families, family_labels
from cleangat.features import load_node_table

RUNS = {"residual_layernorm": "checkpoint_epoch_0012", "plain": "checkpoint_epoch_0005"}
FAMILIES_SHOWN = 25  # as many as a dossier keeps


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _num(value) -> float | None:
    """JSON has no NaN: a ratio that is undefined becomes null."""
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else float(value)


def pole_shape(top_index: np.ndarray, nodes, text: np.ndarray) -> dict:
    """Type purity and family count of one pole's top-node list."""
    types = nodes.primary_type[top_index]
    counts = np.bincount(types, minlength=len(nodes.type_names))
    labels = family_labels(top_index, text, nodes.categories, nodes.names)
    return {
        "top_type": nodes.type_names[int(np.argmax(counts))],
        "purity": float(counts.max() / len(top_index)),
        "families": round(effective_families(labels), 1),
    }


def unit_rows(run: str, data_dir: Path, nodes, text: np.ndarray, scores: dict | None) -> list[dict]:
    checkpoint = RUNS[run]
    sweep = {(r["layer"], r["channel"]): r["modes"] for r in _read_jsonl(data_dir / "replacement" / run / checkpoint / "units.jsonl")}
    top = np.load(data_dir / "activations" / run / checkpoint / "top_nodes.npz")
    scored = {(u["layer"], u["channel"]): u for u in (scores or {}).get("units", [])}
    rows = []
    for (layer, channel), modes in sorted(sweep.items()):
        positive = pole_shape(top[f"layer_{layer}_top_index"][channel], nodes, text)
        negative = pole_shape(top[f"layer_{layer}_bottom_index"][channel], nodes, text)
        row = {
            "key": f"{run}/{layer}:{channel}", "run": run, "layer": layer, "channel": channel, "unit": f"{layer}:{channel}",
            "ablation_kl": modes["mean"]["kl"],
            "ablation_loss_delta": modes["mean"]["loss_delta"],
            "ablation_loss_se": modes["mean"]["loss_delta_se"],
            "category_recovered_kl": _num(modes["category"]["recovered_kl"]),
            "pos_top_type": positive["top_type"], "pos_purity": positive["purity"], "pos_families": positive["families"],
            "neg_top_type": negative["top_type"], "neg_purity": negative["purity"], "neg_families": negative["families"],
            "labelled": (layer, channel) in scored,
        }
        if (layer, channel) in scored:
            s = scored[(layer, channel)]
            row.update({
                "verdict": s["verdict"], "added_r2": s["added_r2"], "held_out_r2": s["held_out_r2"], "type_only_r2": s["type_only_r2"],
                "label_recovered_kl": _num(s["replacement"]["label"]["recovered_kl"]) if "replacement" in s else None,
                "type_recovered_kl": _num(s["replacement"]["type"]["recovered_kl"]) if "replacement" in s else None,
            })
        rows.append(row)
    return rows


def label_rows(run: str, data_dir: Path, scores: dict) -> list[dict]:
    labels_dir = data_dir / "labels" / run
    rows = []
    for unit in scores["units"]:
        layer, channel = unit["layer"], unit["channel"]
        stem = f"L{layer}_C{channel:03d}"
        label = json.loads((labels_dir / "labels" / f"{stem}.json").read_text())
        dossier = json.loads((labels_dir / "dossiers" / f"{stem}.json").read_text())
        replacement = unit.get("replacement", {})
        row = {
            "key": f"{run}/{layer}:{channel}", "run": run, "layer": layer, "channel": channel, "unit": f"{layer}:{channel}",
            "summary": label.get("summary", ""), "verdict": label.get("verdict"),
            "pole_verdicts": json.dumps(label.get("pole_verdicts")), "confidence": label.get("confidence"),
            "evidence": label.get("evidence", ""),
            "held_out_r2": unit["held_out_r2"], "type_only_r2": unit["type_only_r2"], "added_r2": unit["added_r2"],
            "label_recovered_kl": _num(replacement.get("label", {}).get("recovered_kl")),
            "type_recovered_kl": _num(replacement.get("type", {}).get("recovered_kl")),
            "label_recovered_mrr": _num(replacement.get("label", {}).get("recovered_mrr")),
            "ablation_kl": _num(replacement.get("mean", {}).get("kl")),
            "distribution": json.dumps(dossier["distribution"]["quantiles"]),
        }
        for pole in ("positive", "negative"):
            part = label.get(pole)
            row[f"{pole}_text"] = part["text"] if part else None
            row[f"{pole}_rule"] = json.dumps(part["rule"]) if part else None
            d = dossier[pole]
            row[f"{pole}_families"] = json.dumps([
                {k: f[k] for k in ("name", "type", "value", "family_size", "id")} for f in d["families"][:FAMILIES_SHOWN]
            ])
            row[f"{pole}_num_families"] = d["num_families"]
            row[f"{pole}_type_mix"] = json.dumps(d["type_mix"][:5])
        rows.append(row)
    return rows


def layer_rows(run: str, data_dir: Path, scores: dict | None) -> list[dict]:
    base = data_dir / "replacement" / run / RUNS[run]
    whole = json.loads((base / "layers.json").read_text())
    weak = json.loads((base / "weak.json").read_text())
    reference = json.loads((base / "reference.json").read_text())["reference"]
    together = (scores or {}).get("layers_together", {})
    rows = []
    for layer in sorted(whole, key=int):
        w = {round(r["fraction"], 3): r for r in weak[layer]}
        row = {
            "key": f"{run}/{layer}", "run": run, "layer": int(layer),
            "reference_loss": reference["loss"], "reference_mrr": reference["mrr"],
            "ablated_loss": whole[layer]["mean"]["loss"], "ablated_mrr": whole[layer]["mean"]["mrr"],
            "category_loss": whole[layer]["category"]["loss"], "category_mrr": whole[layer]["category"]["mrr"],
            "category_recovered_loss": _num(whole[layer]["category"]["recovered"]),
            "category_recovered_mrr": _num(whole[layer]["category"].get("recovered_mrr")),
            "weak_0.9_loss": w[0.9]["loss"], "weak_0.9_mrr": w[0.9]["mrr"],
            "weak_0.922_loss": w[0.922]["loss"], "weak_0.922_mrr": w[0.922]["mrr"],
        }
        if layer in together:
            t = together[layer]
            row.update({
                "labelled_units": len(t["channels"]),
                "together_ablation_kl": t["mean"]["kl"],
                "together_type_recovered_kl": _num(t["type"]["recovered_kl"]),
                "together_label_recovered_kl": _num(t["label"]["recovered_kl"]),
                "together_type_recovered_loss": _num(t["type"]["recovered"]),
                "together_label_recovered_loss": _num(t["label"]["recovered"]),
                "together_type_recovered_mrr": _num(t["type"]["recovered_mrr"]),
                "together_label_recovered_mrr": _num(t["label"]["recovered_mrr"]),
            })
        rows.append(row)
    return rows


def build(data_dir: Path, inputs_dir: Path, out_dir: Path) -> dict[str, int]:
    nodes = load_node_table(inputs_dir)
    text = np.load(inputs_dir / "text_embeddings.npy", mmap_mode="r")
    units, labels, layers = [], [], []
    for run in RUNS:
        scores_path = data_dir / "labels" / run / "scores.json"
        scores = json.loads(scores_path.read_text()) if scores_path.exists() else None
        units += unit_rows(run, data_dir, nodes, text, scores)
        layers += layer_rows(run, data_dir, scores)
        if scores:
            labels += label_rows(run, data_dir, scores)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("units", units), ("labels", labels), ("layers", layers)):
        (out_dir / f"{name}.json").write_text(json.dumps(rows) + "\n")
    return {"units": len(units), "labels": len(labels), "layers": len(layers)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the labelling dashboard's data files")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/dashboard"))
    args = parser.parse_args(argv)
    print(json.dumps(build(args.data_dir, args.inputs_dir, args.out_dir)))


if __name__ == "__main__":
    main()
