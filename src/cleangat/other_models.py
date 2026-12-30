"""Is the dependence of prediction on node likeness the GAT's? Other models, read the same way.

Every model in ``MODELS`` was ranked by ``cleangat.evaluate`` on every edge of
a held-out split with the same seed, so all of them face the same candidates
(``compute`` checks this). From those per-edge ranks this module takes, for
each model:

  - MRR and hits at 1 and 10, averaged over edges and over relations, with
    and without the lipid relations;
  - whether a relation's MRR follows its share of held-out edges with a twin
    in training, or its size (rank correlations, as in ``relation_scores``);
  - MRR against the overlap of an edge's closest look-alike (as in
    ``no_twins``), and on the edges with no twin and no stand-in at all;
  - MRR per relation, to see what one model gets that another does not.

``compute`` needs the rank files, which stay on the cluster; it writes a small
JSON. ``page`` and the figures are made from that JSON.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.evaluate import MIN_RELATION_TRIPLES, supported_relations
from cleangat.graph_data import load_inputs
from cleangat.no_twins import by_overlap, load_ranks
from cleangat.relation_scores import LIPID_RELATIONS, LOW_MRR, TWIN_OVERLAP, rank_correlation, relation_twin_shares, twin_overlaps

# ``runs``: directories under the runs directory; with more than one, the one with the best logged validation MRR is used.
# ``ranks``: the rank file in the run directory, by split.
MODELS = {
    "plain": {"title": "GAT, plain", "inputs": "text + categories", "neighbours": "attention, 3 layers",
              "runs": ["plain"], "ranks": "{split}_ranks_epoch_0005"},
    "residual_layernorm": {"title": "GAT, residual + LayerNorm", "inputs": "text + categories", "neighbours": "attention, 3 layers",
                           "runs": ["residual_layernorm"], "ranks": "{split}_ranks_epoch_0012"},
    "rgcn": {"title": "R-GCN, residual + LayerNorm", "inputs": "text + categories", "neighbours": "mean per type, 3 layers",
             "runs": ["rgcn_residual_layernorm"], "ranks": "{split}_ranks_best"},
    "features_mlp": {"title": "Scorer alone", "inputs": "text + categories", "neighbours": "none",
                     "runs": ["features_mlp"], "ranks": "{split}_ranks_best"},
    "node2vec_mlp": {"title": "node2vec + scorer", "inputs": "node2vec vector", "neighbours": "none at prediction",
                     "runs": ["node2vec_mlp"], "ranks": "{split}_ranks_best"},
    "rotate": {"title": "RotatE", "inputs": "none (free vector)", "neighbours": "none",
               "runs": ["rotate_lr0.001", "rotate_lr0.01"], "ranks": "{split}_ranks_best"},
    "distmult": {"title": "DistMult", "inputs": "none (free vector)", "neighbours": "none",
                 "runs": ["distmult_lr0.001", "distmult_lr0.01"], "ranks": "{split}_ranks_best"},
    "mlp": {"title": "Free vectors + scorer", "inputs": "none (free vector)", "neighbours": "none",
            "runs": ["mlp_lr0.001", "mlp_lr0.01"], "ranks": "{split}_ranks_best"},
}
REFERENCE = "residual_layernorm"
MEASURES = {"mrr": "MRR", "hits_at_1": "Hits@1", "hits_at_10": "Hits@10"}
# The relation-level questions use the relations expected to have 20 edges in a sample of this many, as relation_scores does.
RELATION_SAMPLE = 20_000


def measures(ranks: np.ndarray, rel: np.ndarray, min_triples: int = MIN_RELATION_TRIPLES) -> dict:
    """MRR and hits of a set of edges, averaged over edges and over relations; ``ranks`` is (T, 2).

    A relation counts in the relation average when it has ``min_triples`` of
    these edges; ``per_relation_mrr`` holds those relations.
    """
    if not len(rel):
        return {"edges": 0, "relations": 0, "edge": dict.fromkeys(MEASURES), "relation": dict.fromkeys(MEASURES), "per_relation_mrr": {}}
    values = {"mrr": (1.0 / ranks).mean(axis=1), "hits_at_1": (ranks <= 1).mean(axis=1), "hits_at_10": (ranks <= 10).mean(axis=1)}
    relations, inverse, counts = np.unique(rel, return_inverse=True, return_counts=True)
    enough = counts >= min_triples
    per_relation = {name: np.bincount(inverse, weights=value) / counts for name, value in values.items()}
    return {
        "edges": int(len(rel)),
        "relations": int(enough.sum()),
        "edge": {name: float(value.mean()) for name, value in values.items()},
        "relation": {name: float(value[enough].mean()) if enough.any() else None for name, value in per_relation.items()},
        "per_relation_mrr": {str(r): float(v) for r, v in zip(relations[enough], per_relation["mrr"][enough])},
    }


def training_log(run_dir: Path) -> dict:
    """What a run's log says about its length, its cost and its best epoch by validation MRR."""
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    top = max(rows, key=lambda row: row["valid"]["mrr"])
    return {"epoch": top["epoch"], "epochs": len(rows), "valid_mrr": top["valid"]["mrr"],
            "seconds_per_epoch": float(np.median([row["seconds"] for row in rows]))}


def chosen_run(runs_dir: Path, runs: list[str]) -> tuple[str, dict]:
    """Of several runs of one model, the one with the best logged validation MRR, and every run's log summary."""
    logs = {run: training_log(runs_dir / run) for run in runs}
    return max(logs, key=lambda run: logs[run]["valid_mrr"]), logs


def likeness_sample(train, held_out, num_nodes: int, num_relations: int, seed: int = 0, sample: int = 60_000, twin_edges: int = 300):
    """The relations with enough held-out edges and their twin shares, and a sample of held-out edges with each one's best stand-in overlap.

    One random stream in a fixed order, so anything scored on the same split
    with the same seed is binned on exactly the same edges and overlaps.
    """
    rng = np.random.default_rng(seed)
    counts = np.bincount(held_out.rel, minlength=num_relations)
    supported = supported_relations(counts, RELATION_SAMPLE)
    shares = relation_twin_shares(train, held_out, supported, num_nodes, rng, twin_edges)
    sampled = np.sort(rng.choice(len(held_out), size=min(sample, len(held_out)), replace=False))
    overlap = twin_overlaps(train, held_out.take(sampled), num_nodes, rng)
    return supported, shares, sampled, overlap


def lookup_curve(inputs_dir: Path, lookup_dir: Path, split: str, reference: dict | None = None, seed: int = 0, sample: int = 60_000) -> dict:
    """The similarity lookup on the sample and overlap bins the models' curves use, so it can be drawn beside them.

    ``lookup_dir`` holds the lookup's ``ranks.npz`` and ``summary.json`` for
    ``split``; the setting used is the one with the best edge-averaged MRR
    there. ``reference`` is a model's rank file for the same split: its curve
    is returned too, as a check that the sample is the one the models' own
    curves were made from.
    """
    from cleangat.similarity_report import VARIANTS, chosen_setting, load_baseline

    inputs = load_inputs(inputs_dir)
    train, held_out = inputs.triples["train"], inputs.triples[split]
    summary, base = load_baseline(lookup_dir)
    for name in ("src", "rel", "dst"):
        if not np.array_equal(base[name], getattr(held_out, name)):
            raise ValueError(f"The lookup was not ranked on every {split} edge: {name} differs")
    variant, k = chosen_setting(summary)
    _, _, sampled, overlap = likeness_sample(train, held_out, inputs.num_nodes, inputs.num_relations, seed, sample)
    ranks = base["rank"][:, :, VARIANTS.index(variant), k]
    out = {"split": split, "variant": variant, "threshold": float(summary["grid"][k]), "sampled": int(len(sampled)),
           "mrr": float((1.0 / ranks).mean()), "curve": by_overlap(overlap, (1.0 / ranks[sampled]).mean(axis=1)),
           "no_stand_in": float((1.0 / ranks[sampled][overlap == 0]).mean())}
    if reference is not None:
        if not np.array_equal(reference["rivals"], base["rivals"]):
            raise ValueError("The lookup and the reference model were not ranked against the same candidates")
        out["reference_curve"] = by_overlap(overlap, (1.0 / reference["ranks"][sampled]).mean(axis=1))
    return out


def compute(inputs_dir: Path, runs_dir: Path, split: str, models: dict = MODELS, seed: int = 0, sample: int = 60_000, twin_edges: int = 300) -> dict:
    inputs = load_inputs(inputs_dir)
    names = [entry["name"] for entry in json.loads((inputs_dir / "edge_types.json").read_text())]
    train, held_out = inputs.triples["train"], inputs.triples[split]
    lipid = np.array([names.index(name) for name in LIPID_RELATIONS])
    not_lipid = ~np.isin(held_out.rel, lipid)

    out = {"split": split, "edges": len(held_out), "train_edges": len(train), "nodes": inputs.num_nodes, "lipid_share": float(1 - not_lipid.mean()), "models": {}, "tuning": {}}
    ranks = {}
    rivals = None
    for key, model in models.items():
        run, out["tuning"][key] = chosen_run(runs_dir, model["runs"])
        stem = runs_dir / run / model["ranks"].format(split=split)
        saved = load_ranks(stem.with_suffix(".npz"))
        for name, expected in (("src", held_out.src), ("rel", held_out.rel), ("dst", held_out.dst), ("rivals", rivals)):
            if expected is not None and not np.array_equal(saved[name], expected):
                raise ValueError(f"{key} was not ranked on every {split} edge against the same candidates as the others: {name} differs")
        rivals = saved["rivals"]
        ranks[key] = saved["ranks"]
        epoch = json.loads(stem.with_suffix(".json").read_text())["epoch"]
        if epoch != out["tuning"][key][run]["epoch"]:
            raise ValueError(f"{key}: ranked at epoch {epoch}, but the best epoch of {run} by its validation log is {out['tuning'][key][run]['epoch']}")
        out["models"][key] = {
            "run": run,
            "epoch": epoch,
            "all": measures(ranks[key], held_out.rel),
            "without_lipid": measures(ranks[key][not_lipid], held_out.rel[not_lipid]),
        }
    out["rivals"] = float(rivals.mean())

    # Relations: does MRR follow the share of held-out edges with a twin, or the relation's size?
    counts = np.bincount(held_out.rel, minlength=inputs.num_relations)
    supported, shares, sampled, overlap = likeness_sample(train, held_out, inputs.num_nodes, inputs.num_relations, seed, sample, twin_edges)
    train_counts = np.bincount(train.rel, minlength=inputs.num_relations)
    out["relations"] = [
        {"id": int(r), "name": names[r], "lipid": names[r] in LIPID_RELATIONS, "train_edges": int(train_counts[r]), "held_out_edges": int(counts[r]),
         "twin_share": share, "rivals": float(rivals[held_out.rel == r].mean()),
         "mrr": {key: out["models"][key]["all"]["per_relation_mrr"][str(r)] for key in models}}
        for r, share in zip(supported, shares)
    ]
    twins = np.array([r["twin_share"] for r in out["relations"]])
    size = np.array([r["train_edges"] for r in out["relations"]])
    rest = np.array([not r["lipid"] for r in out["relations"]])
    for key in models:
        mrr = np.array([r["mrr"][key] for r in out["relations"]])
        out["models"][key]["correlation"] = {
            "twins": rank_correlation(twins, mrr), "size": rank_correlation(size, mrr),
            "twins_without_lipid": rank_correlation(twins[rest], mrr[rest]), "size_without_lipid": rank_correlation(size[rest], mrr[rest]),
        }
        out["models"][key]["median_relation"] = float(np.median(mrr))
        out["models"][key]["relations_below_low"] = int((mrr < LOW_MRR).sum())

    # Edges: MRR against the overlap of the closest look-alike in training.
    edges = held_out.take(sampled)
    groups = {"twin": overlap >= TWIN_OVERLAP, "no_twin": overlap < TWIN_OVERLAP, "no_stand_in": overlap == 0,
              "no_twin_without_lipid": (overlap < TWIN_OVERLAP) & not_lipid[sampled]}
    out["sampled"] = int(len(sampled))
    out["group_share"] = {group: float(mask.mean()) for group, mask in groups.items()}
    reference = (1.0 / ranks[REFERENCE][sampled]).mean(axis=1) if REFERENCE in ranks else None
    for key in models:
        reciprocal = (1.0 / ranks[key][sampled]).mean(axis=1)
        out["models"][key]["curve"] = by_overlap(overlap, reciprocal)
        out["models"][key]["groups"] = {group: measures(ranks[key][sampled][mask], edges.rel[mask]) for group, mask in groups.items()}
        if reference is not None:
            # do two models get the same edges right, among the edges likeness does not explain?
            mask = groups["no_twin"]
            out["models"][key]["agreement_with_reference"] = {"all": rank_correlation(reciprocal, reference), "no_twin": rank_correlation(reciprocal[mask], reference[mask])}
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Read every model's ranks against node likeness")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("compute", help="from the rank files, where they are; writes a small JSON per split")
    one.add_argument("--inputs-dir", type=Path, required=True)
    one.add_argument("--runs-dir", type=Path, required=True)
    one.add_argument("--splits", nargs="+", default=["test", "valid"], choices=["valid", "test"])
    one.add_argument("--output-dir", type=Path, required=True)
    one.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS), help="leave a model out when its run did not finish")
    three = commands.add_parser("lookup", help="the similarity lookup on the same sample and overlap bins as the models")
    three.add_argument("--inputs-dir", type=Path, required=True)
    three.add_argument("--lookup-dir", type=Path, required=True, help="the lookup's ranks.npz and summary.json for the split")
    three.add_argument("--split", default="valid", choices=["valid", "test"])
    three.add_argument("--reference-ranks", type=Path, help="a model's rank file for the same split, to check the sample against")
    three.add_argument("--output", type=Path, required=True)
    two = commands.add_parser("page", help="the page and figures, from the JSON")
    two.add_argument("--results-dir", type=Path, default=Path("data/other_models"))
    two.add_argument("--docs-dir", type=Path, default=Path("docs/pilot"))
    args = parser.parse_args(argv)
    if args.command == "compute":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for split in args.splits:
            (args.output_dir / f"{split}.json").write_text(json.dumps(compute(args.inputs_dir, args.runs_dir, split, models={key: MODELS[key] for key in args.models})) + "\n")
            print(f"wrote {args.output_dir / f'{split}.json'}", flush=True)
    elif args.command == "lookup":
        reference = load_ranks(args.reference_ranks) if args.reference_ranks else None
        args.output.write_text(json.dumps(lookup_curve(args.inputs_dir, args.lookup_dir, args.split, reference)) + "\n")
        print(f"wrote {args.output}", flush=True)
    else:
        from cleangat.other_models_page import write

        write(args.results_dir, args.docs_dir)


if __name__ == "__main__":
    main()
