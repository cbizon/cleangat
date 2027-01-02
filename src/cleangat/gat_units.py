"""The blind labelling study of a GAT's last layer, behind docs/pilot/gat-units.md.

It repeats ``distmult_vectors_run``'s study of DistMult on one layer of a GAT,
with the layer's channels where DistMult's positions were. One subcommand per step:

  - ``blind``    the blind store for ``label-tool``: channels, random mixtures of them, directions of a sparse autoencoder
                 trained on the layer (``cleangat.sae --layer``) and of the same autoencoder before training; and, mixed in,
                 units of the DistMult study to be labelled again
  - ``score``    every label on the nodes its labeller did not see, and what the scores add up to
  - ``rewrite``  the model scored with labelled autoencoder directions replaced by what their labels predict
  - ``figure``   the scores drawn as the DistMult study's were, and every label listed in its labeller's words

**What a unit is.** The layer's values are ``z``: after LayerNorm and before the
ELU, as ``cleangat.extract`` writes them. Channels are scaled and nodes brought
to length 1 exactly as DistMult's positions were (``sae.layer_vectors``,
``sae.unit_length``), so a channel here is what a position was there.

**Labelling again.** A labeller is a model, and this study's is not the DistMult
study's. So some of that study's units go into the same batches, looking like
any other unit, and their new scores are set beside the old ones: if the two
labellers score alike on the same units, the two studies can be compared.

**The pilot.** The first batches hold a fixed number of each kind, so that many
can be labelled and scored before the rest is started.

**Putting labels into the model.** The scorer reads ``h = h_before + ELU(z)``.
``h_before`` is the final vectors minus ``ELU(z)``, so a changed ``z`` needs no
pass through the graph.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from torch.nn import functional as F

from cleangat import distmult_vectors as dv
from cleangat import distmult_vectors_run as dv_run
from cleangat.distmult_vectors_page import BLUE, GREY, ORANGE, figure_labels, label_scores, labels_page, load_labels
from cleangat.sae import encode, layer_vectors, load_sae, unit_length
from cleangat.units import Unit, materialise, write_key

AUTOENCODER, GAT, RECHECK = "gat_autoencoder", "gat", "distmult_recheck"  # the key's model names
LABELLED = ((AUTOENCODER, "channel", "Autoencoder\ndirections", ORANGE), (AUTOENCODER, "random_init", "Untrained\nautoencoder", GREY),
            (GAT, "channel", "GAT\nchannels", BLUE), (GAT, "rotated", "Rotated\nGAT", GREY))
LABEL_PAGE = ((GAT, "channel", "GAT channels"), (GAT, "rotated", "Rotated GAT"), (AUTOENCODER, "channel", "Autoencoder directions"), (AUTOENCODER, "random_init", "Directions of the untrained autoencoder"))
PAIRS = (((AUTOENCODER, "channel"), (AUTOENCODER, "random_init")), ((GAT, "channel"), (GAT, "rotated")))  # each kind and its control
DISTMULT_KINDS = (("autoencoder", "channel"), ("autoencoder", "random_init"), ("distmult", "channel"), ("distmult", "rotated"))
WELL = 0.15  # a label explaining this much beyond node type is counted as describing its unit well
LIPID = 0.5


# --------------------------------------------------------------------------- the blind store


def deal(groups: list[list[Unit]], first: list[int], batch_size: int, rng: np.random.Generator) -> list[Unit]:
    """Give every unit a row and a batch. ``first[g]`` units of group g, drawn at random, fill the earliest batches.

    Rows are shuffled over all units, so a row says nothing about a unit's
    group or whether it is among the first. Within the first batches, and
    within the rest, units of all groups are shuffled together.
    """
    early, late = [], []
    for group, count in zip(groups, first, strict=True):
        if count > len(group):
            raise ValueError(f"{count} units wanted first from a group of {len(group)}")
        order = rng.permutation(len(group))
        early += [group[i] for i in order[:count]]
        late += [group[i] for i in order[count:]]
    ordered = [early[i] for i in rng.permutation(len(early))]
    start = -(-len(ordered) // batch_size)
    batches = [i // batch_size for i in range(len(ordered))] + [start + i // batch_size for i in range(len(late))]
    ordered += [late[i] for i in rng.permutation(len(late))]
    rows = rng.permutation(len(ordered))
    return [replace(unit, index=int(row), batch=batch) for unit, row, batch in zip(ordered, rows, batches)]


def earlier_units(key_folders: list[Path], per_kind: int, rng: np.random.Generator) -> list[dict]:
    """``per_kind`` units of each kind from earlier labelling passes, drawn at random: the pass, the unit's row there, and what it was."""
    found = {kind: [] for kind in DISTMULT_KINDS}
    for folder in key_folders:
        for unit in json.loads((folder / "key.json").read_text())["units"]:
            found[unit["model"], unit["kind"]].append({"pass": folder.name.removesuffix("-key"), "index": unit["index"], "model": unit["model"], "kind": unit["kind"]})
    return [units[i] for units in found.values() for i in np.sort(rng.choice(len(units), per_kind, replace=False))]


def blind(args: argparse.Namespace) -> None:
    """Write the blind store and its key.

    The key uses ``cleangat.units``' names. Model ``gat_autoencoder``: ``channel`` is
    a trained direction, ``random_init`` one of the untrained autoencoder. Model
    ``gat``: ``channel`` is a channel of the layer, ``rotated`` a random mixture.
    Model ``distmult_recheck``: a unit of an earlier pass, which the key's
    ``rechecks`` names by the unit's ``channel``. Directions are drawn from those
    active on at least ``min_active`` nodes.
    """
    if args.out_dir.resolve() in args.key.resolve().parents:
        raise SystemExit("the key must not be inside the blind store: labellers read that directory")
    rng = np.random.default_rng(args.seed)
    x = unit_length(layer_vectors(args.layer))[0]
    folders = {name: args.work_dir / name for name in ("trained", "untrained", "channels", "rechecks")}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    groups, features = [], {}
    for name, path, kind in (("trained", args.sae, "channel"), ("untrained", args.untrained_sae, "random_init")):
        code = encode(load_sae(path)[0], x)[0].tocsc()
        eligible = np.flatnonzero(np.diff(code.indptr) >= args.min_active)
        print(f"{name}: {len(eligible)} of {code.shape[1]} directions are active on at least {args.min_active} nodes", flush=True)
        features[name] = np.sort(rng.choice(eligible, args.per_kind, replace=False))
        np.save(folders[name] / "layer_1.npy", code[:, features[name]].toarray().T.astype(np.float32))
        groups.append([Unit(1, -1, kind, AUTOENCODER, channel=i) for i in range(args.per_kind)])
    np.save(folders["channels"] / "layer_1.npy", x.numpy().T)
    groups.append([Unit(1, -1, "channel", GAT, channel=int(c)) for c in np.sort(rng.choice(x.shape[1], args.per_kind, replace=False))])
    groups.append([Unit(1, -1, "rotated", GAT, seed=int(rng.integers(2**31))) for _ in range(args.per_kind)])
    first = [args.pilot_per_kind] * 4

    rechecks = earlier_units(args.recheck, args.recheck_per_kind, rng) if args.recheck else []
    if rechecks:
        stores = {folder.name.removesuffix("-key"): np.load(folder.with_name(folder.name.removesuffix("-key")) / "blind" / "layer_1.npy", mmap_mode="r") for folder in args.recheck}
        rows = np.stack([np.asarray(stores[unit["pass"]][unit["index"]]) for unit in rechecks])
        if rows.shape[1] != len(x):
            raise ValueError(f"the earlier passes have {rows.shape[1]} nodes and this layer {len(x)}")
        np.save(folders["rechecks"] / "layer_1.npy", rows)
        for kind in DISTMULT_KINDS:
            groups.append([Unit(1, -1, "channel", RECHECK, channel=i) for i, unit in enumerate(rechecks) if (unit["model"], unit["kind"]) == kind])
            first.append(args.recheck_pilot_per_kind)
    units = deal(groups, first, args.batch_size, rng)
    models = {AUTOENCODER: folders["trained"], GAT: folders["channels"]} | ({RECHECK: folders["rechecks"]} if rechecks else {})
    units = materialise(units, models, {AUTOENCODER: folders["untrained"]}, args.out_dir)
    pilot = -(-sum(first) // args.batch_size)
    write_key(args.key, units, {"seed": args.seed, "layer": str(args.layer), "sae": str(args.sae), "untrained_sae": str(args.untrained_sae),
                                "features": {k: v.tolist() for k, v in features.items()}, "rechecks": rechecks, "pilot_batches": pilot})
    print(f"{len(units)} units in {max(u.batch for u in units) + 1} batches, the first {pilot} the pilot", flush=True)


# --------------------------------------------------------------------------- scores


def gather_labels(folder: Path) -> list[dict]:
    """Every label under ``folder``, one subfolder a batch. A unit labelled twice is an error."""
    from cleangat.score import load_labels as labels_in

    labels = [label for batch in sorted(p for p in folder.iterdir() if p.is_dir()) for label in labels_in(batch)]
    units = [(label["layer"], label["channel"]) for label in labels]
    twice = sorted({unit for unit in units if units.count(unit) > 1})
    if twice:
        raise ValueError(f"units labelled more than once under {folder}: {twice}")
    return labels


def higher(first: np.ndarray, second: np.ndarray) -> float:
    """The chance that a value drawn from ``first`` is above one drawn from ``second``, ties counting half."""
    first, second = np.asarray(first, dtype=np.float64)[:, None], np.asarray(second, dtype=np.float64)[None, :]
    return float((first > second).mean() + 0.5 * (first == second).mean())


def kinds_compared(records: list[dict], seed: int = 0) -> dict:
    """Each kind against its control on both measures: medians, a 95% interval on their difference, and how many are described well. With the lipid units left out too."""
    from cleangat.score import median_difference

    found, out = label_scores(records, LABELLED), {}
    for first, second in PAIRS:
        for which in ("all", "without lipid units"):
            keep = {kind: np.ones(len(found[kind]["added"]), bool) if which == "all" else ~found[kind]["lipid"] for kind in (first, second)}
            row = {"units": [int(keep[first].sum()), int(keep[second].sum())], "lipid_units": [int(found[first]["lipid"].sum()), int(found[second]["lipid"].sum())]}
            if min(row["units"]):
                for measure in ("added", "precision"):
                    a, b = found[first][measure][keep[first]], found[second][measure][keep[second]]
                    row[measure] = median_difference(a, b, np.random.default_rng(seed)) | {"first_higher": higher(a, b)}
                row["well"] = [int((found[kind]["added"][keep[kind]] > WELL).sum()) for kind in (first, second)]
            out.setdefault(f"{first[0]} {first[1]} against {second[0]} {second[1]}", {})[which] = row
    return out


def guesses(records: list[dict]) -> dict:
    """Of each kind, how many units their labellers took for a trained model's own."""
    out = {}
    for model, kind, _, _ in LABELLED:
        mine = [r for r in records if (r["model"], r["kind"]) == (model, kind)]
        out[f"{model} {kind}"] = {"units": len(mine), "called_real": sum(bool((r.get("guess") or {}).get("real")) for r in mine)}
    return out


def best_precision(record: dict) -> float:
    """A label's precision at the end it describes best; 0 without a rule."""
    return max((end["precision_at_top"] for end in record["precision"].values() if end is not None and "precision_at_top" in end), default=0.0)


def paired_difference(new: np.ndarray, old: np.ndarray, rng: np.random.Generator, draws: int = 2000) -> dict:
    """Median of ``new`` minus ``old`` over the same units, with a 95% bootstrap interval over units, and how the two rank the units."""
    new, old = np.asarray(new, dtype=np.float64), np.asarray(old, dtype=np.float64)
    difference = new - old
    low, high = np.quantile(np.median(difference[rng.integers(0, len(difference), (draws, len(difference)))], axis=1), [0.025, 0.975])
    return {"units": len(new), "new_median": float(np.median(new)), "old_median": float(np.median(old)), "median_difference": float(np.median(difference)), "interval": [float(low), float(high)],
            "new_higher": int((difference > 0).sum()), "old_higher": int((difference < 0).sum()), "rank_correlation": float(stats.spearmanr(new, old).statistic)}


def labellers_compared(records: list[dict], rechecks: list[dict], passes_dir: Path, seed: int = 0) -> dict:
    """The earlier study's units that were labelled again: this labeller's scores beside the earlier labeller's, unit by unit and summed up."""
    earlier = {}
    for name in sorted({unit["pass"] for unit in rechecks}):
        earlier |= {(name, r["channel"]): r for r in json.loads((passes_dir / f"{name}-key" / "scores_fit.json").read_text())["units"]}
    rows = []
    for record in records:
        if record["model"] != RECHECK:
            continue
        unit = rechecks[record["source_channel"]]
        old = earlier[unit["pass"], unit["index"]]
        rows.append({**unit, "row": record["channel"], "added": [record["added_r2"], old["added_r2"]], "precision": [best_precision(record), best_precision(old)]})
    out = {"units": rows}
    if rows:
        for measure in ("added", "precision"):
            new, old = (np.array([row[measure][i] for row in rows]) for i in (0, 1))
            out[measure] = paired_difference(new, old, np.random.default_rng(seed))
            autoencoder = np.array([row["model"] == "autoencoder" for row in rows])
            for name, chosen in (("autoencoder", autoencoder), ("distmult", ~autoencoder)):
                if chosen.sum() > 2:
                    out[measure][name] = paired_difference(new[chosen], old[chosen], np.random.default_rng(seed))
    return out


def score(args: argparse.Namespace) -> None:
    """Score every label written so far on the nodes its labeller did not see, as ``cleangat.score`` does with ``--no-replacement --no-text-probe``, and sum up."""
    from cleangat.features import build_graph_facts
    from cleangat.replace import fit_mask
    from cleangat.score import held_out_scores
    from cleangat.units import load_key

    labels = gather_labels(args.labels_dir)
    if not labels:
        raise SystemExit(f"No labels under {args.labels_dir}")
    facts = build_graph_facts(args.inputs_dir)
    records, _, _ = held_out_scores(labels, facts, args.blind_dir, fit_mask(facts.nodes.num_nodes, 0), key=load_key(args.key_dir / "key.json"))
    dv_run.write({"note": "cleangat.gat_units score; labels of the blind store, held-out fit only", "units": records}, args.key_dir / "scores_fit.json")
    if not (args.key_dir / "lipids.json").exists():
        dv_run.label_lipids(argparse.Namespace(inputs_dir=args.inputs_dir, blind_dir=args.blind_dir, output=args.key_dir / "lipids.json"))
    records = load_labels([args.key_dir])
    key = json.loads((args.key_dir / "key.json").read_text())
    ours = [r for r in records if r["model"] != RECHECK]
    summary = {"labelled": len(records), "kinds": kinds_compared(ours), "guesses": guesses(ours), "labellers": labellers_compared(records, key["rechecks"], args.passes_dir)}
    dv_run.write(summary, args.key_dir / "summary.json")
    for name, row in summary["kinds"].items():
        for which, found in row.items():
            if "added" in found:
                print(f"{name}, {which} ({found['units']}): explained {found['added']['first_median']:.3f} against {found['added']['second_median']:.3f}, difference interval {found['added']['interval']}; "
                      f"precision {found['precision']['first_median']:.2f} against {found['precision']['second_median']:.2f}; above {WELL}: {found['well']}", flush=True)


# --------------------------------------------------------------------------- labels in place of directions


def before_last_layer(final: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """What the model adds the last layer to: the final vectors are this plus ELU(z)."""
    return final - F.elu(z)


def rewrite(args: argparse.Namespace) -> None:
    """Score the model with labelled autoencoder directions replaced by what their labels predict.

    The layer's values at every node are the autoencoder's rebuild, put back on
    the layer's own scale. In it the labelled directions' amounts are swapped,
    all at once, for each of ``distmult_vectors_run.swapped_amounts``'
    replacements, and the model's score is read from the result.
    """
    from cleangat.features import build_graph_facts
    from cleangat.graph_data import load_inputs
    from cleangat.replace import fit_mask

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = saved["model_config"]
    if config["scorer"] != "distmult" or not config["residual"]:
        raise ValueError(f"{args.checkpoint} is not a residual model scored by a product: scorer {config['scorer']}, residual {config['residual']}")
    weights = saved["model_state"]["rel_emb.weight"].float()
    held_out, _, _ = dv_run.eval_sets(load_inputs(args.inputs_dir), args.rank_triples)
    facts = build_graph_facts(args.inputs_dir)
    z, final = torch.from_numpy(np.load(args.layer)).float().T, torch.from_numpy(np.load(args.final)).float()
    scale = z.square().mean(dim=0).sqrt()
    x, length = unit_length(layer_vectors(args.layer))
    before = before_last_layer(final, z)

    def scored(values: torch.Tensor) -> dict:
        """The model's score with these in place of the layer's scaled values."""
        return dv.score_vectors(before + F.elu(values * length * scale), weights, held_out).summary()

    sae, _ = load_sae(args.sae)
    code, rebuilt = encode(sae, x)
    amounts = {name: [] for name in dv_run.SWAPS}
    chosen = dv_run.swapped_amounts(code.tocsc(), json.loads((args.key_dir / "key.json").read_text()), AUTOENCODER, args.labels_dir, facts, fit_mask(facts.nodes.num_nodes, 0), amounts)
    directions = sae.decoder.detach()[torch.as_tensor(chosen)]
    rest = rebuilt - torch.as_tensor(np.stack(amounts["as rebuilt"], axis=1), dtype=torch.float32) @ directions
    result = {"directions": chosen, "of": int(sae.decoder.shape[0]), "original": dv.score_vectors(final, weights, held_out).summary(), "layer_as_extracted": scored(x),
              "layer_removed": dv.score_vectors(before, weights, held_out).summary(), "swapped": {}}
    print(f"original: MRR {result['original']['mrr']:.4f}; from the layer's values {result['layer_as_extracted']['mrr']:.4f}; without the layer {result['layer_removed']['mrr']:.4f}", flush=True)
    for name, columns in amounts.items():
        result["swapped"][name] = scored(rest + torch.as_tensor(np.stack(columns, axis=1), dtype=torch.float32) @ directions)
        print(f"{name}: MRR {result['swapped'][name]['mrr']:.4f}, loss {result['swapped'][name]['loss']:.4f}", flush=True)
    dv_run.write(result, args.output)


# --------------------------------------------------------------------------- how well the autoencoder rebuilds the layer


def rebuilt_share(args: argparse.Namespace) -> None:
    """The share of the layer's variation over nodes that each autoencoder rebuilds, beside keeping each node's k largest channels or principal directions."""
    x = unit_length(layer_vectors(args.layer))[0]
    spread = float((x - x.mean(dim=0)).square().sum())
    result = {}
    for path in args.saes:
        sae, saved = load_sae(path)
        code, rebuilt = encode(sae, x)
        active = np.diff(code.tocsc().indptr)
        rebuilds = {"sae": rebuilt, "largest channels": dv_run.few_positions(x, sae.k), "principal, each node's own": dv_run.few_directions(x, sae.k, True)}
        result[path.stem] = {"config": saved["config"], "rebuilt": {name: 1 - float((x - y).square().sum()) / spread for name, y in rebuilds.items()},
                             "alive": int((active > 0).sum()), "active_on_500": int((active >= 500).sum()), "median_active_nodes": float(np.median(active))}
        print(path.stem, result[path.stem]["rebuilt"], result[path.stem]["alive"], result[path.stem]["active_on_500"], flush=True)
    dv_run.write(result, args.output)


# --------------------------------------------------------------------------- the figure


def figure(args: argparse.Namespace) -> None:
    """The scores drawn as ``distmult_vectors_page`` draws DistMult's, to the same scale when that study's key folders are given."""
    import matplotlib

    matplotlib.use("Agg")  # files only; no window
    records = [r for r in load_labels([args.key_dir]) if r["model"] != RECHECK]
    tops = (None, None)
    if args.same_scale_as:
        both = records + load_labels(args.same_scale_as)
        tops = (1.05 * max(r["added_r2"] for r in both), 1.05 * max(best_precision(r) for r in both))
    figure_labels(records, args.output, LABELLED, tops)
    print(f"wrote {args.output}", flush=True)
    if args.labels_page is not None:
        args.labels_page.write_text(labels_page([args.key_dir], LABEL_PAGE, (GAT, "channel"), "`python -m cleangat.gat_units figure`. Supplement to [reading a GAT's last layer](gat-units.md)"))
        print(f"wrote {args.labels_page}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("blind")
    sub.set_defaults(run=blind)
    sub.add_argument("--layer", type=Path, required=True, help="the layer's values from cleangat.extract, (channels, nodes)")
    for name in ("sae", "untrained-sae", "work-dir", "out-dir", "key"):
        sub.add_argument(f"--{name}", type=Path, required=True)
    sub.add_argument("--recheck", type=Path, nargs="*", default=[], help="key folders of earlier passes (NAME-key, beside NAME/blind) to take units from")
    sub.add_argument("--per-kind", type=int, default=100)
    sub.add_argument("--pilot-per-kind", type=int, default=30)
    sub.add_argument("--recheck-per-kind", type=int, default=10)
    sub.add_argument("--recheck-pilot-per-kind", type=int, default=4)
    sub.add_argument("--min-active", type=int, default=500)
    sub.add_argument("--batch-size", type=int, default=8)
    sub.add_argument("--seed", type=int, default=0)
    sub = commands.add_parser("score")
    sub.set_defaults(run=score)
    sub.add_argument("--inputs-dir", type=Path, required=True)
    sub.add_argument("--blind-dir", type=Path, required=True)
    sub.add_argument("--labels-dir", type=Path, required=True, help="one subfolder of labels a batch")
    sub.add_argument("--key-dir", type=Path, required=True, help="holds key.json; scores_fit.json, lipids.json and summary.json are written here")
    sub.add_argument("--passes-dir", type=Path, required=True, help="holds the earlier passes' NAME-key folders")
    sub = commands.add_parser("rewrite")
    sub.set_defaults(run=rewrite)
    sub.add_argument("--inputs-dir", type=Path, required=True)
    sub.add_argument("--checkpoint", type=Path, required=True, help="the GAT's checkpoint, for its relation weights")
    sub.add_argument("--layer", type=Path, required=True)
    sub.add_argument("--final", type=Path, required=True, help="final_embeddings.npy of the same extraction")
    sub.add_argument("--sae", type=Path, required=True)
    sub.add_argument("--key-dir", type=Path, required=True)
    sub.add_argument("--labels-dir", type=Path, required=True)
    sub.add_argument("--rank-triples", type=int, default=dv_run.RANK_TRIPLES)
    sub.add_argument("--output", type=Path, required=True)
    sub = commands.add_parser("rebuilt")
    sub.set_defaults(run=rebuilt_share)
    sub.add_argument("--layer", type=Path, required=True)
    sub.add_argument("--saes", type=Path, nargs="+", required=True)
    sub.add_argument("--output", type=Path, required=True)
    sub = commands.add_parser("figure")
    sub.set_defaults(run=figure)
    sub.add_argument("--key-dir", type=Path, required=True)
    sub.add_argument("--same-scale-as", type=Path, nargs="*", default=[], help="the DistMult study's key folders")
    sub.add_argument("--labels-page", type=Path, default=None, help="also list every label in its labeller's words here; the labels are read from beside the key folder")
    sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_flush_denormal(True)
    args.run(args)


if __name__ == "__main__":
    main()
