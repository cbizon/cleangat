"""Edges as instances: which directions of a layer serve which relations.

A unit's value at a node is built from the node's neighbours, so describing a
unit by its strongest nodes describes a region of the graph. An edge to be
predicted is a different kind of instance: its relation type is a label from
outside the model. So ask of a direction not "which nodes" but "which
relations get worse without it".

Three things are reported.

  - **Every relation, large directions against small** (``removal_rows``).
    The removal test in ``cleangat.rotate`` flattened each layer's 16 largest
    principal directions, then the other 240. Its result files hold the loss
    and MRR per relation; this tabulates all of them, not seven.
  - **The last layer in finer pieces** (``subspace_removals``). The decoder
    reads the last layer directly, so a piece of it can be removed and the
    validation edges re-scored without running the GAT. Pieces: bands of
    principal directions, and the three parts of ``cleangat.stable`` (there
    before training; new and shared with the second seed; new and the run's
    own).
  - **One unit at a time, in three bases** (``single_units``): channels,
    principal directions, random orthogonal bases. If the channel basis is
    "clean" with respect to relations, a channel should matter to fewer
    relations, and a relation rest on fewer channels, than for a random basis
    of the same layer.

Removing means giving every node the mean along the removed directions, as in
``rotate.without_subspace``. Everything is scored on the same validation
edges as the replacement and rotation tests.
"""

import argparse
import dataclasses
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cleangat.replace import DEFAULT_LOSS_TRIPLES, DEFAULT_RANK_TRIPLES, EvalResult, EvalSet, build_eval_set, compare, evaluate_embeddings
from cleangat.rotate import principal_axes, random_rotation

MODELS = {"plain": ("plain", "checkpoint_epoch_0005"), "residual": ("residual_layernorm", "checkpoint_epoch_0012")}
BANDS = ((1, 4), (5, 16), (17, 64), (65, 256))
BASES = ("channels", "principal directions", "random basis")
MIN_LOSS_EDGES = 300
MIN_RANK_QUERIES = 60


# --------------------------------------------------------------------------- the rotation test's result files


def lean(top: float, rest: float) -> float:
    """Of the damage the two removals do separately, the share done by removing the largest directions. NaN if neither does any."""
    top, rest = max(top, 0.0), max(rest, 0.0)
    return float("nan") if top + rest == 0 else top / (top + rest)


def removal_rows(result: dict) -> list[dict]:
    """One row per relation and layer from a ``cleangat.rotate`` result: what the relation loses without each part of the layer."""
    reference = result["reference"]
    rows = []
    for relation, loss in reference["per_relation_loss"].items():
        for layer, removals in result["removals"].items():
            lost = {name: removals[f"remove_{name}"]["per_relation_loss"][relation] - loss for name in ("top", "rest", "all")}
            row = {"relation": int(relation), "layer": int(layer), "loss": loss, **{f"loss_without_{k}": v for k, v in lost.items()},
                   "lean": lean(lost["top"], lost["rest"])}
            if relation in reference["per_relation_mrr"]:
                mrr = reference["per_relation_mrr"][relation]
                row |= {"mrr": mrr, **{f"mrr_lost_without_{name}": mrr - removals[f"remove_{name}"]["per_relation_mrr"][relation]
                                       for name in ("top", "rest", "all")}}
            rows.append(row)
    return rows


# --------------------------------------------------------------------------- the last layer, decoder only


def last_layer(folder: Path, layers: int, residual: bool, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The last layer's units ``z`` (nodes, channels) and what the final embedding adds to ELU(z): the running state, or nothing.

    For a model without a residual connection the saved final embeddings must
    be ELU(z); anything else means the files are not from the same pass.
    """
    z = torch.from_numpy(np.ascontiguousarray(np.load(folder / f"layer_{layers}.npy").T)).to(device)
    base = torch.from_numpy(np.load(folder / "final_embeddings.npy")).to(device) - F.elu(z)
    if not residual:
        if float(base.abs().max()) > 1e-3:
            raise ValueError(f"final embeddings in {folder} are not ELU of the last layer")
        base = torch.zeros_like(base)
    return z, base


def along(z: torch.Tensor, axes: torch.Tensor) -> torch.Tensor:
    """The variation of ``z`` along ``axes`` (rows, orthonormal): what ``rotate.without_subspace`` takes away."""
    return ((z - z.mean(dim=0, keepdim=True)) @ axes.T) @ axes


def per_relation_change(reference: EvalResult, other: EvalResult, relations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean change in loss on each relation's edges, and its standard error over those edges (paired)."""
    delta = other.example_loss - reference.example_loss
    index = np.searchsorted(relations, reference.loss_relation)
    count = np.bincount(index, minlength=len(relations))
    mean = np.bincount(index, weights=delta, minlength=len(relations)) / count
    variance = np.bincount(index, weights=(delta - mean[index]) ** 2, minlength=len(relations)) / np.maximum(count - 1, 1)
    return mean, np.sqrt(variance / count)


def loss_only(eval_set: EvalSet) -> EvalSet:
    """The same loss edges with no ranking queries, for the many single-unit runs."""
    return dataclasses.replace(eval_set, rank_src=eval_set.rank_src[:0], rank_rel=eval_set.rank_rel[:0], rank_dst=eval_set.rank_dst[:0],
                               candidates=eval_set.candidates[:0], rival=eval_set.rival[:0], tiebreak=eval_set.tiebreak[:0])


@torch.no_grad()
def single_units(model, z: torch.Tensor, base: torch.Tensor, eval_set: EvalSet, axes: torch.Tensor, relations: np.ndarray) -> dict[str, np.ndarray]:
    """Each row of ``axes`` removed on its own: change in loss per relation (units, relations), its standard error, and overall."""
    light = loss_only(eval_set)
    reference = evaluate_embeddings(model, base + F.elu(z), light)
    centred = z - z.mean(dim=0, keepdim=True)
    delta, error, overall = [], [], []
    for axis in axes:
        result = evaluate_embeddings(model, base + F.elu(z - torch.outer(centred @ axis, axis)), light)
        mean, se = per_relation_change(reference, result, relations)
        delta.append(mean)
        error.append(se)
        overall.append(result.loss - reference.loss)
    return {"delta": np.array(delta), "se": np.array(error), "overall": np.array(overall)}


def effective_count(weights: np.ndarray) -> np.ndarray:
    """Per row of non-negative weights: how many equal entries they are worth, (sum)^2 / sum of squares."""
    return weights.sum(axis=1) ** 2 / (weights**2).sum(axis=1)


def variance_count(z: torch.Tensor, axes: torch.Tensor) -> float:
    """How many equal units the layer's variation is worth when shared out over ``axes`` (rows, orthonormal).

    The yardstick for ``units_per_relation``: a basis whose units differ in
    size concentrates everything on the large ones, whatever they are for.
    """
    variance = ((z - z.mean(dim=0, keepdim=True)) @ axes.T).var(dim=0).double().cpu().numpy()
    return float(effective_count(variance[None])[0])


def selectivity(delta: np.ndarray, se: np.ndarray) -> dict:
    """How concentrated single-unit effects are, both ways round. ``delta`` and ``se`` are (units, relations).

    ``units_per_relation``: for a relation, how many equal units its
    sensitivity is worth. ``relations_per_unit``: each relation's sensitivity
    is first shared out over units so every relation counts the same, then
    for a unit, how many equal relations its share is worth. Medians.
    ``clear`` is the share of (unit, relation) cells more than 3 standard
    errors from zero: how much of the table is signal at all.
    """
    size = np.abs(delta)
    shared_out = size / size.sum(axis=0, keepdims=True)
    return {"units_per_relation": float(np.median(effective_count(size.T))), "relations_per_unit": float(np.median(effective_count(shared_out))),
            "clear": float((size > 3 * se).mean()), "largest_share": float(np.median(shared_out.max(axis=0)))}


@torch.no_grad()
def subspace_removals(model, z: torch.Tensor, base: torch.Tensor, eval_set: EvalSet, reference: EvalResult, pieces: dict[str, torch.Tensor]) -> dict:
    """Each piece (a (nodes, channels) component of ``z``) taken away in turn, scored in full, with its share of the layer's variation."""
    total = float(((z - z.mean(dim=0, keepdim=True)) ** 2).sum())
    out = {}
    for name, piece in pieces.items():
        result = evaluate_embeddings(model, base + F.elu(z - piece), eval_set)
        out[name] = {"variance_share": float((piece**2).sum()) / total, **compare(reference, result), **result.summary()}
    return out


def relation_facts(inputs, eval_set: EvalSet, names: list[str], types: np.ndarray, type_names: list[str]) -> dict[int, dict]:
    """Per relation: its name, training edges, validation edges scored, and the commonest subject and object type among training edges."""
    train = inputs.triples["train"]
    loss_count, rank_count = Counter(eval_set.loss_rel.tolist()), Counter(eval_set.rank_rel.tolist())
    out = {}
    for relation in np.unique(train.rel):
        chosen = train.rel == relation

        def commonest(nodes: np.ndarray) -> str:
            return type_names[int(np.bincount(types[nodes]).argmax())]

        out[int(relation)] = {"name": names[relation], "train_edges": int(chosen.sum()), "loss_edges": loss_count[int(relation)],
                              "rank_queries": 2 * rank_count[int(relation)], "subject": commonest(train.src[chosen]), "object": commonest(train.dst[chosen])}
    return out


def compute(model_name: str, inputs_dir: Path, runs_dir: Path, activations_dir: Path, device: torch.device, seed: int = 0, draws: int = 3) -> tuple[dict, dict]:
    """Everything this module measures on one model's last layer: a JSON-ready summary and the single-unit tables as arrays."""
    from cleangat.extract import load_model
    from cleangat.features import load_node_table, load_relation_names
    from cleangat.graph_data import KnownTriples, RelationPools, load_inputs
    from cleangat.runs import RUNS
    from cleangat.stable import split

    inputs = load_inputs(inputs_dir)
    folder, checkpoint = MODELS[model_name]
    model, _ = load_model(runs_dir / folder / f"{checkpoint}.pt", device)
    pools = RelationPools.from_train(inputs.triples["train"], inputs.num_relations)
    known = KnownTriples.from_triples(list(inputs.triples.values()), inputs.num_nodes, inputs.num_relations)
    eval_set = build_eval_set(inputs.triples["valid"], pools, known, seed, DEFAULT_LOSS_TRIPLES, DEFAULT_RANK_TRIPLES)
    layers = model.config.layers
    z, base = last_layer(activations_dir / folder / checkpoint, layers, model.config.residual, device)
    reference = evaluate_embeddings(model, base + F.elu(z), eval_set)
    nodes = load_node_table(inputs_dir)
    result = {"model": model_name, "layer": layers, "seed": seed, "reference": reference.summary(),
              "relations": relation_facts(inputs, eval_set, load_relation_names(inputs_dir), np.asarray(nodes.primary_type), nodes.type_names)}
    print(f"{model_name}: reference loss {reference.loss:.4f} mrr {reference.mrr:.4f}", flush=True)

    axes = principal_axes(z)
    pieces = {f"principal {low} to {high}": along(z, axes[low - 1:high]) for low, high in BANDS}

    def other_layer(run: str) -> np.ndarray:
        from cleangat.directions import standardise

        run_folder, sub = RUNS[f"{model_name}, {run}"]
        return standardise(np.load(activations_dir / run_folder / sub / f"layer_{layers}.npy"))

    centred = (z - z.mean(dim=0, keepdim=True)).T.cpu().numpy()
    for name, part in split(np.ascontiguousarray(centred), other_layer("untrained"), other_layer("second seed")).items():
        pieces[name] = torch.from_numpy(np.ascontiguousarray(part.T)).to(device)
    del centred
    result["removals"] = subspace_removals(model, z, base, eval_set, reference, pieces)
    del pieces
    print(f"{model_name}: " + ", ".join(f"{name} {r['mrr_delta']:+.3f}" for name, r in result["removals"].items()), flush=True)

    relations = np.unique(eval_set.loss_rel)
    generator = torch.Generator().manual_seed(seed)
    bases = {"channels": [torch.eye(z.shape[1], dtype=z.dtype, device=device)], "principal directions": [axes],
             "random basis": [random_rotation(z.shape[1], generator, z.dtype).to(device) for _ in range(draws)]}
    kept = np.array([result["relations"][int(r)]["loss_edges"] >= MIN_LOSS_EDGES for r in relations])
    arrays: dict = {"relations": relations}
    result["single_units"] = {}
    for basis, matrices in bases.items():
        cells = []
        for draw, matrix in enumerate(matrices):
            table = single_units(model, z, base, eval_set, matrix, relations)
            arrays |= {f"{basis}/{draw}/{key}": value for key, value in table.items()}
            cells.append({**selectivity(table["delta"][:, kept], table["se"][:, kept]), "units_by_variance": variance_count(z, matrix),
                          "median_overall": float(np.median(table["overall"])), "sum_overall": float(table["overall"].sum())})
        result["single_units"][basis] = cells
        print(f"{model_name}: {basis} " + "; ".join(f"{c['units_per_relation']:.1f} units per relation, {c['relations_per_unit']:.1f} relations per unit"
                                                      for c in cells), flush=True)
    return result, arrays


# --------------------------------------------------------------------------- page


def kept_relations(facts: dict, minimum_loss_edges: int = MIN_LOSS_EDGES) -> list[str]:
    """Relation ids (as the JSON's string keys) with enough validation edges to read, commonest first."""
    return sorted((r for r, f in facts.items() if f["loss_edges"] >= minimum_loss_edges), key=lambda r: -facts[r]["train_edges"])


def figure_lean(rotation: dict[str, dict], facts: dict, out: Path) -> None:
    """Every relation with enough edges: loss added without the 16 largest directions against loss added without the other 240."""
    import matplotlib.pyplot as plt

    from cleangat.pilot_report import INK, MUTED, _style

    kept = set(kept_relations(facts))
    fig, axes = plt.subplots(len(rotation), 3, figsize=(12, 4 * len(rotation)), squeeze=False)
    for row, (model, result) in enumerate(rotation.items()):
        rows = [r for r in removal_rows(result) if str(r["relation"]) in kept]
        limit = max(max(r["loss_without_top"], r["loss_without_rest"]) for r in rows) * 1.05
        for column, layer in enumerate((1, 2, 3)):
            ax = axes[row, column]
            chosen = [r for r in rows if r["layer"] == layer]
            ax.plot([0, limit], [0, limit], color=MUTED, linewidth=1, zorder=1)
            ax.scatter([r["loss_without_rest"] for r in chosen], [r["loss_without_top"] for r in chosen],
                       s=[8 + 60 * np.sqrt(facts[str(r["relation"])]["train_edges"] / 868315) for r in chosen],
                       c=[r.get("mrr", 0.0) for r in chosen], cmap="viridis", vmin=0, vmax=1, alpha=0.8, edgecolor="white", linewidth=0.4, zorder=3)
            ax.set_xlim(0, limit)
            ax.set_ylim(0, limit)
            ax.set_title(f"{model.capitalize()} model, layer {layer}", fontsize=10, color=INK, loc="left")
            if row == len(rotation) - 1:
                ax.set_xlabel("loss added without the other 240", fontsize=9, color=MUTED)
            if column == 0:
                ax.set_ylabel("loss added without the 16 largest", fontsize=9, color=MUTED)
            _style(ax, "both")
    fig.suptitle("Each dot is a relation; size is its number of edges, colour its MRR as trained (yellow is high). Above the line it leans on the 16 largest directions.",
                 fontsize=10, color=MUTED, x=0.05, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def page(rotation: dict[str, dict], last: dict[str, dict]) -> str:
    facts = next(iter(last.values()))["relations"]
    kept = kept_relations(facts)
    ranked = [r for r in kept if facts[r]["rank_queries"] >= MIN_RANK_QUERIES]
    lines = [
        "# Edges as instances: which directions serve which relations?", "",
        "*Generated by `python -m cleangat.relations`. Supplement to [where-we-are.md](../where-we-are.md). No labels are involved.*", "",
        "What these tables show and do not show is written up in [what \"already clean\" can mean](clean.md).", "",
        "## The question", "",
        "- A unit's value at a node is built from the node's neighbours. Its strongest nodes are a region of the graph, and a",
        "  label of the unit describes the region.",
        "- An edge to be predicted is a different kind of instance, and its relation type is a label from outside the model.",
        "- So ask of a direction which relations get worse without it. \"Clean\" then has a testable meaning: a unit serves",
        "  few relations, and a relation rests on few units, more than in an arbitrary basis of the same layer.", "",
        "Removing a direction means giving every node the mean along it. Loss is the validation loss on a relation's edges",
        f"and their corruptions. Relations with fewer than {MIN_LOSS_EDGES} such edges are left out ({len(kept)} of {len(facts)} are kept).", "",
        "## 1. Every relation: the 16 largest directions against the other 240", "",
        "From the removal test's result files ([rotation](rotation.md)), which reported seven relations. Each cell is the loss",
        "added at layers 1 / 2 / 3. \"Destroyed\" flattens the whole layer.", "",
    ]
    for model, result in rotation.items():
        by_key = {(str(r["relation"]), r["layer"]): r for r in removal_rows(result)}
        lines += [f"**{model.capitalize()} model**", "",
                  "| Relation | Subject to object | Training edges | MRR as trained | Loss as trained | Without the 16 largest | Without the other 240 | Destroyed |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in kept:
            f, cells = facts[r], [by_key[(r, layer)] for layer in (1, 2, 3)]
            mrr = f"{cells[0]['mrr']:.2f}" if "mrr" in cells[0] else "n/a"
            lines.append(f"| {f['name']} | {f['subject']} to {f['object']} | {f['train_edges']:,} | {mrr} | {cells[0]['loss']:.2f} | "
                         + " | ".join(" / ".join(f"{c[f'loss_without_{part}']:.2f}" for c in cells) for part in ("top", "rest", "all")) + " |")
        lines.append("")
    lines += ["![Loss added without each part of a layer, per relation](figures/relations-lean.png)", "",
              "## 2. The last layer in finer pieces", "",
              "The decoder reads the last layer directly, so a piece of it can be removed and the validation edges re-scored",
              "without running the GAT. Two ways of cutting the layer into pieces that add up to it:", "",
              "- **Bands of principal directions**, largest first.",
              "- **The three parts of [stable](stable.md)**: what the untrained layer predicts; what is new and the second seed",
              "  also predicts; what is new and this run's own.", "",
              "| Model | Piece removed | Share of the layer's variation | Change in MRR | Change in loss |", "|---|---|---|---|---|"]
    for model, result in last.items():
        lines += [f"| {model.capitalize()} | {name.capitalize()} | {r['variance_share']:.0%} | {r['mrr_delta']:+.3f} | {r['loss_delta']:+.3f} |"
                  for name, r in result["removals"].items()]
    lines += ["", f"**Per relation: MRR lost when a piece of the last layer is removed.** Relations with at least {MIN_RANK_QUERIES} ranking queries.", ""]
    for model, result in last.items():
        pieces = list(result["removals"])
        lines += [f"*{model.capitalize()} model*", "", "| Relation | MRR as trained | " + " | ".join(p.capitalize() for p in pieces) + " |",
                  "|---|---|" + "---|" * len(pieces)]
        for r in ranked:
            mrr = result["reference"]["per_relation_mrr"][r]
            lines.append(f"| {facts[r]['name']} | {mrr:.2f} | " + " | ".join(f"{mrr - result['removals'][p]['per_relation_mrr'][r]:.2f}" for p in pieces) + " |")
        lines.append("")
    lines += ["## 3. One unit at a time: is the channel basis cleaner than a random one?", "",
              "Each of the last layer's 256 units is removed on its own, in three bases, and the loss per relation recorded.", "",
              "- **Units by variance**: how many equally large units the layer's variation is worth in this basis, of 256. A basis",
              "  with uneven units concentrates everything on the large ones, so this is the yardstick for the next column.",
              "- **Units per relation**: how many equally important units a relation's sensitivity is worth, of 256. Median over relations.",
              "- **Relations per unit**: how many equally important relations a unit's effect is worth, after giving every relation",
              f"  the same total. Of {len(kept)}. Median over units.",
              "- **Largest unit's share**: the share of a relation's total sensitivity in its single most important unit. Median.",
              "- **Clear cells**: the share of (unit, relation) pairs whose change in loss is more than 3 standard errors from zero.",
              "- **Median unit**: the change in overall loss from removing one unit.", "",
              "| Model | Basis | Units by variance | Units per relation | Relations per unit | Largest unit's share | Clear cells | Median unit |",
              "|---|---|---|---|---|---|---|---|"]
    for model, result in last.items():
        for basis in BASES:
            for draw, c in enumerate(result["single_units"][basis], 1):
                name = basis.capitalize() + (f", draw {draw}" if len(result["single_units"][basis]) > 1 else "")
                lines.append(f"| {model.capitalize()} | {name} | {c['units_by_variance']:.0f} | {c['units_per_relation']:.0f} | {c['relations_per_unit']:.1f} | {c['largest_share']:.1%} | "
                             f"{c['clear']:.0%} | {c['median_overall']:+.5f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    from cleangat.train import pick_device

    parser = argparse.ArgumentParser(description="Which directions of a layer serve which relations")
    parser.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
    parser.add_argument("--runs-dir", type=Path, default=Path("data/runs"))
    parser.add_argument("--activations-dir", type=Path, default=Path("data/activations"))
    parser.add_argument("--rotation-dir", type=Path, default=Path("data/rotation"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/relations"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs/pilot"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")  # files only; no window

    args.output_dir.mkdir(parents=True, exist_ok=True)
    last, rotation = {}, {}
    for model, (folder, checkpoint) in MODELS.items():
        rotation[model] = json.loads((args.rotation_dir / folder / f"{checkpoint}.json").read_text())
        output = args.output_dir / f"{model}.json"
        if not output.exists():
            result, arrays = compute(model, args.inputs_dir, args.runs_dir, args.activations_dir, pick_device(args.device))
            np.savez_compressed(args.output_dir / f"{model}_single_units.npz", **arrays)
            output.write_text(json.dumps(result) + "\n")
        last[model] = json.loads(output.read_text())
        if abs(last[model]["reference"]["mrr"] - rotation[model]["reference"]["mrr"]) > 5e-3:
            raise ValueError(f"{model}: the saved activations give MRR {last[model]['reference']['mrr']:.4f}, the rotation test's pass gave "
                             f"{rotation[model]['reference']['mrr']:.4f}; they are not the same model or validation edges")
    figures = args.docs_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    figure_lean(rotation, next(iter(last.values()))["relations"], figures / "relations-lean.png")
    (args.docs_dir / "relations.md").write_text(page(rotation, last))
    print(f"wrote {args.docs_dir / 'relations.md'}", flush=True)


if __name__ == "__main__":
    main()
