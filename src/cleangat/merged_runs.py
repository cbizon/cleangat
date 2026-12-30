"""What changes when the models are trained on the graph with identical nodes merged.

``cleangat.merge`` builds the graph with one node per distinct set of edges
(240,402 nodes for 316,952). Both architectures were trained on it with the
first runs' settings. This sets the two pairs of runs side by side:

  - **Scores.** The validation edges differ between the graphs, because the
    easy edges of merged nodes collapse. So besides each run's own score,
    both are scored on the edges whose two ends merging did not touch
    (``split_mrr``): the same population of edges in both graphs.
  - **Layers.** Effective directions, the share in the 16 largest, and how
    much node type and text explain, trained and untrained, on each graph.
  - **What leads.** The ends of the merged runs' largest directions.
  - **Relations.** The last-layer tests of ``cleangat.relations`` on the
    merged runs: bands of principal directions removed, and one unit at a
    time in three bases.

No labels are involved.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat import relations
from cleangat.runs import LAYERS, TOP

ORIGINAL = relations.MODELS
MERGED = {"plain": ("plain_merged", "checkpoint_epoch_0005"), "residual": ("residual_layernorm_merged", "checkpoint_epoch_0014")}
GRAPHS = ("original", "merged")
UNTRAINED = "random_init_seed_0"
MIN_QUERIES = relations.MIN_RANK_QUERIES


def untouched_nodes(merge_map: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which nodes merging left alone: a mask over the original nodes and one over the merged graph's nodes."""
    size = np.bincount(merge_map)
    return size[merge_map] == 1, size == 1


def split_mrr(reciprocal_rank: np.ndarray, src: np.ndarray, rel: np.ndarray, dst: np.ndarray, alone: np.ndarray) -> dict:
    """MRR over ranking triples, and separately over those with both ends untouched by merging and those with an end that merged.

    ``reciprocal_rank`` has two queries per triple, as ``EvalResult`` stores them.
    """
    per_triple = reciprocal_rank.reshape(-1, 2)
    kept = alone[src] & alone[dst]

    def mean(mask: np.ndarray) -> float | None:
        return float(per_triple[mask].mean()) if mask.any() else None

    by_relation = {}
    for relation in np.unique(rel):
        chosen = rel == relation
        by_relation[str(int(relation))] = {"mrr": mean(chosen), "queries": int(2 * chosen.sum()),
                                           "untouched_mrr": mean(chosen & kept), "untouched_queries": int(2 * (chosen & kept).sum())}
    return {"mrr": mean(np.ones(len(kept), dtype=bool)), "triples": int(len(kept)), "untouched_mrr": mean(kept), "untouched_triples": int(kept.sum()),
            "touched_mrr": mean(~kept), "per_relation": by_relation}


def best_epoch(metrics_path: Path) -> dict:
    """The epoch with the highest validation MRR in a run's metrics file, whichever way that file names the score."""
    rows = [json.loads(line) for line in metrics_path.read_text().splitlines() if line]
    scored = [(row["valid"]["mrr"] if "valid" in row else row["valid_mrr"], row["epoch"]) for row in rows if "valid" in row or "valid_mrr" in row]
    if not scored:
        raise ValueError(f"{metrics_path} has no validation scores")
    mrr, epoch = max(scored)
    return {"epoch": int(epoch), "valid_mrr": float(mrr), "epochs": len(rows)}


def scores(inputs_dir: Path, runs_dir: Path, activations_dir: Path, run: tuple[str, str], alone: np.ndarray, device, seed: int = 0) -> dict:
    """One run scored on its own graph's validation edges, from its saved final embeddings: no GAT pass."""
    import torch

    from cleangat.extract import load_model
    from cleangat.graph_data import KnownTriples, RelationPools, load_inputs
    from cleangat.replace import DEFAULT_LOSS_TRIPLES, DEFAULT_RANK_TRIPLES, build_eval_set, evaluate_embeddings

    folder, checkpoint = run
    inputs = load_inputs(inputs_dir)
    model, _ = load_model(runs_dir / folder / f"{checkpoint}.pt", device)
    pools = RelationPools.from_train(inputs.triples["train"], inputs.num_relations)
    known = KnownTriples.from_triples(list(inputs.triples.values()), inputs.num_nodes, inputs.num_relations)
    eval_set = build_eval_set(inputs.triples["valid"], pools, known, seed, DEFAULT_LOSS_TRIPLES, DEFAULT_RANK_TRIPLES)
    embeddings = torch.from_numpy(np.load(activations_dir / folder / checkpoint / "final_embeddings.npy")).to(device)
    result = evaluate_embeddings(model, embeddings, eval_set)
    return {**split_mrr(result.reciprocal_rank, eval_set.rank_src, eval_set.rank_rel, eval_set.rank_dst, alone),
            "training": best_epoch(runs_dir / folder / "metrics.jsonl")}


def compute(inputs_dir: Path, merged_inputs_dir: Path, runs_dir: Path, activations_dir: Path, relations_dir: Path, device) -> dict:
    from cleangat.basis import reference_gram
    from cleangat.directions import standardise
    from cleangat.features import build_graph_facts
    from cleangat.runs import describe

    alone = dict(zip(GRAPHS, untouched_nodes(np.load(merged_inputs_dir / "merge_map.npy"))))
    result: dict = {"scores": {}, "layers": {}, "relations": {}}
    for model in MERGED:
        result["scores"][model] = {"original": scores(inputs_dir, runs_dir, activations_dir, ORIGINAL[model], alone["original"], device),
                                   "merged": scores(merged_inputs_dir, runs_dir, activations_dir, MERGED[model], alone["merged"], device)}
        print(f"{model}: " + ", ".join(f"{g} {s['mrr']:.3f} (untouched {s['untouched_mrr']:.3f})" for g, s in result["scores"][model].items()), flush=True)

    facts = build_graph_facts(merged_inputs_dir)
    types = np.asarray(facts.nodes.primary_type)
    text = np.load(merged_inputs_dir / "text_embeddings.npy", mmap_mode="r")
    grams = {"type": reference_gram(types, None), "type and text": reference_gram(types, text)}
    for model, (folder, checkpoint) in MERGED.items():
        for weights, snapshot in (("trained", checkpoint), ("untrained", UNTRAINED)):
            result["layers"][f"{model}, {weights}"] = {
                str(layer): describe(standardise(np.load(activations_dir / folder / snapshot / f"layer_{layer}.npy")), types, text, grams, facts)
                for layer in LAYERS}
            print(f"described {model}, {weights}", flush=True)

    relations_dir.mkdir(parents=True, exist_ok=True)
    for model, run in MERGED.items():
        output = relations_dir / f"{model}.json"
        if not output.exists():
            summary, arrays = relations.compute(model, run, merged_inputs_dir, runs_dir, activations_dir, device)
            np.savez_compressed(relations_dir / f"{model}_single_units.npz", **arrays)
            output.write_text(json.dumps(summary) + "\n")
        result["relations"][model] = json.loads(output.read_text())
    return result


# --------------------------------------------------------------------------- page


def _number(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def page(result: dict, original_layers: dict, original_relations: dict[str, dict], merge_report: dict) -> str:
    names = [entry["name"] for entry in merge_report["relation_edges"]]
    edges = {entry["name"]: entry for entry in merge_report["relation_edges"]}
    lines = [
        "# Training on the graph with identical nodes merged", "",
        "*Generated by `python -m cleangat.merged_runs`. Supplement to [where-we-are.md](../where-we-are.md). No labels are involved.*", "",
        "## What was run", "",
        f"- The graph with one node per distinct set of edges ([merged graph](merged-graph.md)): {merge_report['nodes']:,} nodes for",
        f"  {merge_report['nodes_before']:,}.",
        "- Both architectures trained on it with the first runs' settings and seed, 20 epochs.",
        "- Activations extracted at each run's best validation epoch, and for an untrained model of each architecture.", "",
        "## 1. Scores", "",
        "The two graphs have different validation edges: most of the edges of merged nodes collapse. So each run is scored three ways.", "",
        "- **During training**: the best epoch's validation MRR as training reported it, on 20,000 validation triples.",
        "- **Own edges**: MRR on 5,000 ranking triples of the run's own graph, the set every intervention here is scored on.",
        "- **Untouched edges**: the same, over the triples whose two ends merging left alone. These are the same kind of edge in",
        "  both graphs, though not the same sample, and the candidates they are ranked against differ.",
        "- **Edges with a merged end**: the rest.", "",
        "| Model | Graph | Best epoch | During training | Own edges | Untouched edges | Edges with a merged end | Share of triples untouched |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for model, by_graph in result["scores"].items():
        for graph in GRAPHS:
            s = by_graph[graph]
            lines.append(f"| {model.capitalize()} | {graph.capitalize()} | {s['training']['epoch']} | {s['training']['valid_mrr']:.3f} | {s['mrr']:.3f} | "
                         f"{_number(s['untouched_mrr'], 3)} | {_number(s['touched_mrr'], 3)} | {s['untouched_triples'] / s['triples']:.0%} |")
    lines += ["", "## 2. Scores by relation", "",
              f"MRR on each graph's own ranking triples, for relations with at least {MIN_QUERIES} ranking queries in both graphs.",
              "\"Untouched\" is over triples whose two ends merging left alone; n/a where there are fewer than 20 such queries.", ""]
    for model, by_graph in result["scores"].items():
        first, second = by_graph["original"]["per_relation"], by_graph["merged"]["per_relation"]
        shared = [r for r in first if r in second and min(first[r]["queries"], second[r]["queries"]) >= MIN_QUERIES]
        shared.sort(key=lambda r: -edges[names[int(r)]]["before"])
        lines += [f"**{model.capitalize()} model**", "",
                  "| Relation | Edges before | Edges after | MRR, original | MRR, merged | Untouched, original | Untouched, merged |", "|---|---|---|---|---|---|---|"]
        for r in shared:
            entry = edges[names[int(r)]]

            def untouched(cell: dict) -> str:
                return _number(cell["untouched_mrr"] if cell["untouched_queries"] >= 20 else None)

            lines.append(f"| {names[int(r)]} | {entry['before']:,} | {entry['after']:,} | {first[r]['mrr']:.2f} | {second[r]['mrr']:.2f} | "
                         f"{untouched(first[r])} | {untouched(second[r])} |")
        lines.append("")
    lines += ["## 3. What the layers look like", "",
              "- **Effective directions**: how many equally important directions the layer's variation is worth, of 256.",
              f"- **In the {TOP} largest**: the share of the layer's variation in its {TOP} largest principal directions.",
              "- **Type** and **type and text**: how much of the layer node type explains, and node type with the text embedding.", "",
              f"| Model | Layer | Weights | Graph | Effective directions | In the {TOP} largest | Type | Type and text |", "|---|---|---|---|---|---|---|---|"]
    for model in MERGED:
        for layer in LAYERS:
            for weights, original_run in (("trained", f"{model}, first seed"), ("untrained", f"{model}, untrained")):
                for graph, d in (("original", original_layers[original_run][str(layer)]), ("merged", result["layers"][f"{model}, {weights}"][str(layer)])):
                    lines.append(f"| {model.capitalize()} | {layer} | {weights.capitalize()} | {graph.capitalize()} | {d['effective_directions']:.0f} | "
                                 f"{d['top_share']:.0%} | {d['type_r2']:.2f} | {d['type_and_text_r2']:.2f} |")
    lines += ["", "## 4. The largest directions of the runs on the merged graph", "",
              "Each end is described by the 2,000 nodes furthest out: their commonest node type and source vocabulary with the",
              "share they make up, and three names from across the 2,000. A merged node carries its first member's name.", ""]
    for model in MERGED:
        for layer, d in result["layers"][f"{model}, trained"].items():
            lines += [f"**{model.capitalize()}, merged graph, layer {layer}**", "", "| Direction | Share of variation | End | Mostly | Examples |", "|---|---|---|---|---|"]
            for k, direction in enumerate(d["leading"], 1):
                for end in ("high", "low"):
                    e = direction[end]
                    lines.append(f"| {k} | {direction['share']:.0%} | {end} | {e['type']} {e['type_share']:.0%}; {e['source']} {e['source_share']:.0%} | "
                                 + "; ".join(x.replace("|", "/") for x in e["examples"]) + " |")
            lines.append("")
    lines += ["## 5. The last layer and the relations", "",
              "The tests of [relations](relations.md), on each graph. First, a band of the last layer's principal directions removed.", "",
              "| Model | Graph | Band removed | Share of the layer's variation | Change in MRR |", "|---|---|---|---|---|"]
    for model in MERGED:
        for graph, source in (("original", original_relations[model]), ("merged", result["relations"][model])):
            lines += [f"| {model.capitalize()} | {graph.capitalize()} | {name.removeprefix('principal ')} | {r['variance_share']:.0%} | {r['mrr_delta']:+.3f} |"
                      for name, r in source["removals"].items() if name.startswith("principal")]
    lines += ["", "Then one unit removed at a time, edges grouped by relation. Columns as in [relations](relations.md); the random basis",
              "is the mean of its draws.", "",
              "| Model | Graph | Basis | Relations | Units by variance | Units per relation | Relations per unit |", "|---|---|---|---|---|---|---|"]
    for model in MERGED:
        for graph, source in (("original", original_relations[model]), ("merged", result["relations"][model])):
            for basis in relations.BASES:
                cells = source["single_units"][basis]
                by_label = [c["labels"]["relation"] for c in cells]
                lines.append(f"| {model.capitalize()} | {graph.capitalize()} | {basis.capitalize()} | {len(source['groups']['relation'])} | "
                             f"{np.mean([c['units_by_variance'] for c in cells]):.0f} | {np.mean([c['units_per_group'] for c in by_label]):.0f} | "
                             f"{np.mean([c['groups_per_unit'] for c in by_label]):.1f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    from cleangat.train import pick_device

    parser = argparse.ArgumentParser(description="Compare the runs on the merged graph with the first runs")
    parser.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
    parser.add_argument("--merged-inputs-dir", type=Path, default=Path("data/gat_inputs_merged_duplicates"))
    parser.add_argument("--runs-dir", type=Path, default=Path("data/runs"))
    parser.add_argument("--activations-dir", type=Path, default=Path("data/activations"))
    parser.add_argument("--original-layers", type=Path, default=Path("data/runs_compared.json"))
    parser.add_argument("--original-relations-dir", type=Path, default=Path("data/relations"))
    parser.add_argument("--relations-dir", type=Path, default=Path("data/relations_merged"))
    parser.add_argument("--output", type=Path, default=Path("data/merged_runs.json"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs/pilot"))
    parser.add_argument("--device", default="cpu", help="cpu by default: the principal directions need float64, which MPS lacks")
    args = parser.parse_args(argv)
    if args.output.exists():
        result = json.loads(args.output.read_text())
    else:
        result = compute(args.inputs_dir, args.merged_inputs_dir, args.runs_dir, args.activations_dir, args.relations_dir, pick_device(args.device))
        args.output.write_text(json.dumps(result) + "\n")
    original_relations = {model: json.loads((args.original_relations_dir / f"{model}.json").read_text()) for model in MERGED}
    text = page(result, json.loads(args.original_layers.read_text())["layers"], original_relations,
                json.loads((args.merged_inputs_dir / "merge_report.json").read_text()))
    (args.docs_dir / "merged-runs.md").write_text(text)
    print(f"wrote {args.docs_dir / 'merged-runs.md'}", flush=True)


if __name__ == "__main__":
    main()
