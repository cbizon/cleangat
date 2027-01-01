"""The measurements behind docs/pilot/distmult-vectors.md. One subcommand per job; each writes one small result file.

  - ``families``   near-duplicate families, and one node of each to stand for it
  - ``scores``     DistMult's score taken apart by position, by a random basis and by principal directions; the model with its axes rotated
  - ``agreement``  the positions of runs from different seeds paired up
  - ``concepts``   which node sets the units line up with: DistMult's positions, their controls, and the GAT's channels on the same footing
  - ``sae``        the same questions asked of one sparse autoencoder's features
  - ``sae-agreement``  autoencoder features of different runs paired up
  - ``blind``      a small blind store for labelling: features, positions and a control for each, in the layout of ``cleangat.units``
  - ``label-rewrite``  the model scored with labelled autoencoder directions replaced by what their labels predict
  - ``label-lipids``  how much of each unit in a blind store is lipids, for marking them in the plots

``cleangat.distmult_vectors_page`` draws from the result files.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cleangat import distmult_vectors as dv
from cleangat.graph_data import KnownTriples, RelationPools, Triples, load_inputs
from cleangat.relations import MIN_LOSS_EDGES as MIN_GROUP_EDGES
from cleangat.replace import EvalSet, build_eval_set

RANK_TRIPLES = 20_000
BLOCKS = (2, 4, 8, 16, 32, 64, 128, 256)
DRAWS = 3
PER_RELATION = 100
MIN_PROFILE_EDGES = 1_000
STRONGEST = 200


def jsonable(value):
    """Arrays as lists, numbers rounded to six significant digits."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(f"{float(value):.6g}")
    return value.item() if isinstance(value, np.generic) else value


def write(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(result)) + "\n")
    print(f"wrote {path}", flush=True)


def spread_over_relations(triples: Triples, per_relation: int, rng: np.random.Generator) -> Triples:
    """Up to ``per_relation`` triples of every relation, drawn at random."""
    order = rng.permutation(len(triples))
    by_relation = order[np.argsort(triples.rel[order], kind="stable")]
    relation = triples.rel[by_relation]
    first = np.r_[0, np.flatnonzero(np.diff(relation)) + 1]
    position = np.arange(len(relation)) - np.repeat(first, np.diff(np.r_[first, len(relation)]))
    return triples.take(by_relation[position < per_relation])


def eval_sets(inputs, rank_triples: int) -> tuple[EvalSet, EvalSet, EvalSet]:
    """The fixed validation edges, training edges spread over relations for ordering units without looking at validation, and test edges.

    The loss edges are the ones the replacement, rotation and relation tests used.
    """
    pools = RelationPools.from_train(inputs.triples["train"], inputs.num_relations)
    known = KnownTriples.from_triples(list(inputs.triples.values()), inputs.num_nodes, inputs.num_relations)
    seen = spread_over_relations(inputs.triples["train"], PER_RELATION, np.random.default_rng(1))
    return (build_eval_set(inputs.triples["valid"], pools, known, 0, num_rank_triples=rank_triples),
            build_eval_set(seen, pools, known, 1, num_loss_triples=1, num_rank_triples=len(seen), num_candidates=100),
            build_eval_set(inputs.triples["test"], pools, known, 0, num_loss_triples=1, num_rank_triples=rank_triples))


def bases(nodes: torch.Tensor, draws: int = DRAWS) -> dict[str, list[torch.Tensor]]:
    from cleangat.rotate import principal_axes, random_rotation

    size, generator = nodes.shape[1], torch.Generator().manual_seed(0)
    return {"positions": [torch.eye(size)], "random": [random_rotation(size, generator, torch.float32) for _ in range(draws)], "principal": [principal_axes(nodes)]}


# --------------------------------------------------------------------------- families


def families(args: argparse.Namespace) -> None:
    from cleangat.twins import redundant_nodes, twin_families

    inputs = load_inputs(args.inputs_dir)
    train = inputs.triples["train"]
    found = twin_families(train, inputs.num_nodes)
    degree = np.bincount(np.concatenate([train.src, train.dst]), minlength=inputs.num_nodes)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "families.npy", found)
    np.save(args.output_dir / "representatives.npy", np.setdiff1d(np.arange(inputs.num_nodes), redundant_nodes(found, degree)))
    print(f"{len(np.unique(found)):,} families of {inputs.num_nodes:,} nodes, the largest of {np.bincount(found).max():,}", flush=True)


# --------------------------------------------------------------------------- scores


def rotations_of(nodes: torch.Tensor, weights: torch.Tensor, raw: tuple[torch.Tensor, torch.Tensor], eval_set: EvalSet, draws: int = DRAWS) -> list[dict]:
    """MRR of the model with its node vectors rotated and its relation weights left alone, by how many positions are mixed at a time."""
    size, generator, rng = nodes.shape[1], torch.Generator().manual_seed(0), np.random.default_rng(0)
    rows = []
    for block in [b for b in BLOCKS if b <= size]:
        for grouping in ("at random", "alike"):
            for _ in range(draws):
                order = rng.permutation(size) if grouping == "at random" else dv.similar_order(weights.numpy())
                rotated = nodes @ dv.block_rotation(size, block, order, generator).T
                rows.append({"block": block, "grouping": grouping, "scale": "equal", "mrr": dv.score_vectors(rotated, weights, eval_set).mrr})
    whole = dv.block_rotation(size, size, np.arange(size), generator)
    rows.append({"block": size, "grouping": "at random", "scale": "as trained", "mrr": dv.score_vectors(raw[0] @ whole.T, raw[1], eval_set).mrr})
    return rows


def unit_measures(nodes: torch.Tensor, weights: torch.Tensor, directions: torch.Tensor, eval_set: EvalSet, groups: dict, amounts=None) -> dict:
    """How concentrated predictions and relations are on units, and how selective units are for relations."""
    from cleangat.relations import grouped_change, selectivity

    relation, margin = dv.margins(nodes, weights, directions, eval_set, amounts)
    found = dv.concentration(relation, margin)
    change = dv.loss_changes(nodes, weights, directions, eval_set, amounts)
    # a sparse feature that none of the edges' nodes have changes nothing, and has no selectivity
    used = np.abs(change).sum(axis=1) > 0
    out = {"per_prediction": np.quantile(found["per_prediction"], np.linspace(0, 1, 101)), "largest": np.quantile(found["largest"], np.linspace(0, 1, 101)),
           "relations": found["relations"], "per_relation": found["per_relation"], "mean_margin": margin.mean(axis=0, dtype=np.float64), "units_used": int(used.sum()), "labels": {}}
    for label, (number, names) in groups.items():
        delta, error = grouped_change(change[used], number, len(names))
        some = np.abs(delta).sum(axis=1) > 0
        out["labels"][label] = selectivity(delta[some], error[some])
    return out


def scores(args: argparse.Namespace) -> None:
    from cleangat.features import load_node_table, load_relation_names
    from cleangat.node_concepts import shuffled_within
    from cleangat.relations import edge_groups

    inputs, table, names = load_inputs(args.inputs_dir), load_node_table(args.inputs_dir), load_relation_names(args.inputs_dir)
    held_out, seen, _ = eval_sets(inputs, args.rank_triples)
    raw = dv.load_vectors(args.checkpoint)
    nodes, weights = dv.normalise(*raw)
    types = np.asarray(table.primary_type)
    groups = edge_groups(held_out, names, types, table.type_names, MIN_GROUP_EDGES)
    reference = dv.score_vectors(nodes, weights, held_out)
    rng = np.random.default_rng(0)
    untrained = dv.normalise(*dv.untrained_vectors(*nodes.shape[:1], len(weights), nodes.shape[1], 0))
    result = {"checkpoint": str(args.checkpoint), "mrr": reference.mrr, "loss": reference.loss, "queries": 2 * len(held_out.rank_src),
              "per_relation_mrr": reference.per_relation_mrr(), "scale": raw[0].square().mean(dim=0).sqrt().numpy(),
              "controls": {"untrained": dv.score_vectors(*untrained, held_out).mrr,
                           "nodes shuffled": dv.score_vectors(nodes[rng.permutation(len(nodes))], weights, held_out).mrr,
                           "nodes shuffled within type": dv.score_vectors(nodes[shuffled_within(types, rng)], weights, held_out).mrr},
              "weights_only": {part: dv.score_vectors(nodes, kept, held_out).mrr for part, kept in dv.weight_parts(weights).items()},
              "rotations": rotations_of(nodes, weights, raw, held_out), "bases": {}, "relation_names": names,
              "train_edges": np.bincount(inputs.triples["train"].rel, minlength=len(names)), "weights": weights.numpy()}
    for name, drawn in bases(nodes).items():
        cells = []
        for axes in drawn:
            relation, margin = dv.margins(nodes, weights, axes, seen)
            order = dv.relation_order(relation, margin, len(weights))
            overall = torch.as_tensor(np.argsort(-margin.mean(axis=0))).expand(len(weights), -1)
            passed = dv.unit_pass(nodes, weights, axes, held_out, orders={"relation": order, "overall": overall})
            if abs(passed["reciprocal"].mean() - reference.mrr) > 1e-3:
                raise ValueError(f"{name}: splitting the score over units changed the MRR to {passed['reciprocal'].mean():.4f} from {reference.mrr:.4f}")
            cells.append({"removed": reference.mrr - passed["removed"], "keep": passed["keep"], "kept": {k: v.mean(axis=0) for k, v in passed["kept"].items()},
                          **unit_measures(nodes, weights, axes, held_out, groups)})
            print(f"{name}: a prediction rests on {cells[-1]['per_prediction'][50]:.0f} units", flush=True)
        result["bases"][name] = cells
    result["untrained"] = unit_measures(*untrained, torch.eye(nodes.shape[1]), held_out, groups)
    write(result, args.output)


# --------------------------------------------------------------------------- agreement between seeds


def agreement(args: argparse.Namespace) -> None:
    from cleangat.rotate import random_rotation

    train = load_inputs(args.inputs_dir).triples["train"]
    runs = [dv.normalise(*dv.load_vectors(path)) for path in args.checkpoints]
    enough = np.bincount(train.rel, minlength=len(runs[0][1])) >= MIN_PROFILE_EDGES
    generator, rng = torch.Generator().manual_seed(0), np.random.default_rng(0)
    representatives = np.load(args.families_dir / "representatives.npy")
    pairs = []
    for i in range(len(runs)):
        for j in range(len(runs)):
            if i == j:
                continue
            (first, first_weights), (second, second_weights) = ((n.numpy(), w.numpy()[enough]) for n, w in (runs[i], runs[j]))
            turned = second @ random_rotation(second.shape[1], generator, torch.float32).numpy().T
            found, control = dv.matching(first, second), dv.matching(first, turned)
            fewer = dv.matching(first[representatives], second[representatives])
            pairs.append({"first": i, "second": j, "matched": found["matched"], "partner": found["partner"], "matched_random_basis": control["matched"],
                          "matched_representatives": fewer["matched"], "partner_representatives": fewer["partner"],
                          "predicted": dv.predicted_by(first, second), "predicted_shuffled": dv.predicted_by(first, second[rng.permutation(len(second))]),
                          "profile": dv.profile_agreement(first_weights, second_weights, found["partner"]),
                          "profile_unmatched": dv.profile_agreement(first_weights, second_weights, rng.permutation(found["partner"]))})
            print(f"runs {i} and {j}: median |correlation| {np.median(found['matched']):.2f}, random basis {np.median(control['matched']):.2f}", flush=True)
    write({"checkpoints": [str(p) for p in args.checkpoints], "relations": int(enough.sum()), "pairs": pairs}, args.output)


# --------------------------------------------------------------------------- concepts


def concept_measures(values, concepts, representatives: np.ndarray, block: np.ndarray, family: np.ndarray, types: np.ndarray) -> dict:
    """Best concept per unit over all nodes and over one node per family, and what each end's strongest nodes are."""
    from scipy import sparse

    from cleangat.node_concepts import best_matches, end_makeup, ranked_active, strongest

    is_sparse = sparse.issparse(values)
    one_percent = max(STRONGEST, len(types) // 100)
    ends = {}
    for sign in (1,) if is_sparse else (1, -1):
        ranked = ranked_active(values, one_percent) if is_sparse else strongest(values, one_percent, sign)
        ends[sign] = {"strongest": end_makeup(ranked[:, :STRONGEST], block, family, types), "one_percent": end_makeup(ranked, block, family, types), "examples": ranked[:, :5]}
    return {"all": best_matches(values, concepts), "one_per_family": best_matches(values, concepts, representatives), "ends": ends}


def concepts(args: argparse.Namespace) -> None:
    from cleangat.basis import random_basis, reference_gram, spread
    from cleangat.directions import analyse_layer, standardise
    from cleangat.features import build_graph_facts
    from cleangat.node_concepts import load_concepts, shuffled_within
    from cleangat.sae import unit_length

    family, representatives = (np.load(args.families_dir / f"{name}.npy") for name in ("families", "representatives"))
    known, table, block = load_concepts(args.inputs_dir, family)
    types, rng = np.asarray(table.primary_type), np.random.default_rng(0)
    if args.gat is not None:
        values = standardise(np.load(args.gat)).T
        principal = None
    else:
        nodes, weights = dv.normalise(*dv.load_vectors(args.checkpoint))
        if args.untrained:
            nodes, weights = dv.normalise(*dv.untrained_vectors(len(nodes), len(weights), nodes.shape[1], 0))
        # hubs have long vectors: at equal length a node's strongest positions say what it is like, not how connected it is
        values = unit_length(nodes)[0].numpy()
        principal = bases(torch.as_tensor(values), 1)["principal"][0].numpy()
    turn = random_basis(values.shape[1], rng).astype(np.float32)
    units = {"units": values, "random": values @ turn.T}
    if not args.untrained:
        units["shuffled within type"] = values[shuffled_within(types, rng)]
    if principal is not None and not args.untrained:
        units["principal"] = values @ principal.T
    result = {"source": str(args.gat or args.checkpoint), "untrained": args.untrained, "concepts": len(known.names), "by_kind": {k: int((known.kind == k).sum()) for k in np.unique(known.kind)},
              "names": known.names, "kinds": known.kind.tolist(), "sizes": known.size, "lipid_share": known.lipid_share, "block_share": float(block.mean()), "sets": {}}
    for name, columns in units.items():
        result["sets"][name] = concept_measures(np.ascontiguousarray(columns), known, representatives, block, family, types)
        print(f"{name}: median best kappa {np.median(result['sets'][name]['all']['kappa']):.3f}, one node per family {np.median(result['sets'][name]['one_per_family']['kappa']):.3f}", flush=True)
    facts, text = build_graph_facts(args.inputs_dir), np.load(args.inputs_dir / "text_embeddings.npy", mmap_mode="r")
    result["layer"] = analyse_layer(values.T, facts, text, np.random.default_rng([0, 3]))
    result["type_spread"] = spread(standardise(values.T), types, None, reference_gram(types, None), np.random.default_rng(0))
    result["examples"] = {name: {sign: [[str(table.names[n])[:80] for n in row] for row in end["examples"]] for sign, end in found["ends"].items()} for name, found in result["sets"].items()
                          if name in ("units", "principal")}
    write(result, args.output)


# --------------------------------------------------------------------------- sparse autoencoders


def few_positions(x: torch.Tensor, k: int) -> torch.Tensor:
    """Each row with only its k largest entries."""
    values, index = x.abs().topk(k, dim=1)
    return torch.zeros_like(x).scatter(1, index, x.gather(1, index))


def few_directions(x: torch.Tensor, k: int, adaptive: bool) -> torch.Tensor:
    """Each row rebuilt from the mean and k principal directions: the k largest overall, or each row's own k largest."""
    from cleangat.rotate import principal_axes

    axes, mean = principal_axes(x), x.mean(dim=0)
    along = (x - mean) @ axes.T
    along = few_positions(along, k) if adaptive else torch.cat([along[:, :k], torch.zeros_like(along[:, k:])], dim=1)
    return mean + along @ axes


def sae_measures(args: argparse.Namespace) -> None:
    from cleangat.features import load_node_table, load_relation_names
    from cleangat.node_concepts import load_concepts
    from cleangat.relations import edge_groups
    from cleangat.sae import encode, load_sae, unit_length

    inputs, table, names = load_inputs(args.inputs_dir), load_node_table(args.inputs_dir), load_relation_names(args.inputs_dir)
    held_out, _, test = eval_sets(inputs, args.rank_triples)
    sae, saved = load_sae(args.sae)
    nodes, weights = dv.normalise(*dv.load_vectors(Path(saved["settings"]["checkpoint"])))
    x, length = unit_length(nodes)
    code, rebuilt = encode(sae, x)
    types = np.asarray(table.primary_type)
    family, representatives = (np.load(args.families_dir / f"{name}.npy") for name in ("families", "representatives"))
    known, _, block = load_concepts(args.inputs_dir, family)

    def unexplained(y: torch.Tensor, rows: np.ndarray) -> float:
        own = x[torch.as_tensor(rows)]
        return float((own - y[torch.as_tensor(rows)]).square().sum() / (own - own.mean(dim=0)).square().sum())

    def mrrs(y: torch.Tensor) -> dict:
        """MRR of these vectors on the validation edges, on those that touch no lipid of the block, and on the test edges."""
        ranks = dv.score_vectors(y, weights, held_out).reciprocal_rank.reshape(-1, 2)
        return {"mrr": ranks.mean(), "mrr_off_lipids": ranks[~(block[held_out.rank_src] | block[held_out.rank_dst])].mean(), "mrr_test": dv.score_vectors(y, weights, test).mrr}

    every, k = np.arange(len(x)), sae.k
    rebuilds = {"sae": rebuilt, "largest positions": few_positions(x, k), "principal, fixed": few_directions(x, k, False), "principal, each node's own": few_directions(x, k, True)}
    result = {"sae": str(args.sae), "config": saved["config"], "settings": saved["settings"], "log": saved["log"], **mrrs(nodes),
              "rebuilds": {name: {**mrrs(y * length), "unexplained": unexplained(y, every), "unexplained_one_per_family": unexplained(y, representatives),
                                  "unexplained_lipid": unexplained(y, np.flatnonzero(block)), "unexplained_other": unexplained(y, np.flatnonzero(~block))} for name, y in rebuilds.items()}}
    del rebuilds
    active = np.asarray((code > 0).sum(axis=0)).ravel()
    lipid = np.asarray((code[block] > 0).sum(axis=0)).ravel()
    result |= {"active_nodes": active, "active_lipid": lipid, "active_per_node": float(active.sum() / len(x))}
    groups = edge_groups(held_out, names, types, table.type_names, MIN_GROUP_EDGES)
    result["units"] = unit_measures(nodes, weights, sae.decoder.detach(), held_out, groups, code.multiply(length.numpy()).tocsr().astype(np.float32))
    result["sets"] = {"units": concept_measures(code.tocsc(), known, representatives, block, family, types)}
    alive = active > 0
    kappa = {which: np.median(result["sets"]["units"][which]["kappa"][alive]) for which in ("all", "one_per_family")}
    result["concepts"], result["concept_names"], result["concept_kinds"] = len(known.names), known.names, known.kind.tolist()
    result["examples"] = [[str(table.names[n])[:80] for n in row if n >= 0] for row in result["sets"]["units"]["ends"][1]["examples"]]
    print(f"MRR {result['rebuilds']['sae']['mrr']:.3f} of {result['mrr']:.3f}; {int(alive.sum())} features alive; median best kappa {kappa}", flush=True)
    write(result, args.output)


def sae_agreement(args: argparse.Namespace) -> None:
    from cleangat.sae import encode, load_sae, unit_length

    codes = []
    for path in args.saes:
        sae, saved = load_sae(path)
        codes.append(encode(sae, unit_length(dv.normalise(*dv.load_vectors(Path(saved["settings"]["checkpoint"])))[0])[0])[0].tocsc())
    representatives = np.load(args.families_dir / "representatives.npy")
    pairs = []
    for j in range(1, len(codes)):
        found, fewer = dv.matching(codes[0], codes[j]), dv.matching(codes[0].tocsr()[representatives], codes[j].tocsr()[representatives])
        alive = np.diff(codes[0].indptr) > 0
        pairs.append({"second": str(args.saes[j]), "matched": found["matched"][alive], "best": found["best"][alive], "matched_representatives": fewer["matched"][alive], "active_nodes": np.diff(codes[0].indptr)[alive]})
        print(f"{args.saes[0].stem} and {args.saes[j].stem}: median |correlation| {np.median(pairs[-1]['matched']):.2f}", flush=True)
    write({"first": str(args.saes[0]), "pairs": pairs}, args.output)


def blind(args: argparse.Namespace) -> None:
    """Units for ``label-tool``: ``per_kind`` each of trained and untrained autoencoder features, positions, and random directions.

    The key uses ``cleangat.units``' names. Model ``autoencoder``: ``channel`` is
    a trained feature, ``random_init`` one of an untrained autoencoder. Model
    ``distmult``: ``channel`` is a position, ``rotated`` a random direction.
    Features are drawn from those active on at least ``min_active`` nodes.
    ``--exclude-key`` is the key of an earlier store made from the same vectors
    and autoencoders: what was drawn for it is not drawn again.
    """
    from dataclasses import replace

    from cleangat.sae import encode, load_sae, unit_length
    from cleangat.units import Unit, _deal, materialise, write_key

    if args.out_dir.resolve() in args.key.resolve().parents:
        raise SystemExit("the key must not be inside the blind store: labellers read that directory")
    rng = np.random.default_rng(args.seed)
    x = unit_length(dv.normalise(*dv.load_vectors(args.checkpoint))[0])[0]
    drawn = {"trained": [], "untrained": [], "positions": []}
    if args.exclude_key is not None:
        earlier = json.loads(args.exclude_key.read_text())
        drawn = {**earlier["features"], "positions": [u["channel"] for u in earlier["units"] if (u["model"], u["kind"]) == ("distmult", "channel")]}
    directories, chosen, source = {}, [], {}
    for name, path in (("trained", args.sae), ("untrained", args.untrained_sae)):
        sae, _ = load_sae(path)
        code = encode(sae, x)[0].tocsc()
        eligible = np.setdiff1d(np.flatnonzero(np.diff(code.indptr) >= args.min_active), drawn[name])
        source[name] = np.sort(rng.choice(eligible, args.per_kind, replace=False))
        directories[name] = args.work_dir / name
        directories[name].mkdir(parents=True, exist_ok=True)
        np.save(directories[name] / "layer_1.npy", code[:, source[name]].toarray().T.astype(np.float32))
        chosen += [Unit(1, -1, "channel" if name == "trained" else "random_init", "autoencoder", channel=i) for i in range(args.per_kind)]
    directories["positions"] = args.work_dir / "positions"
    directories["positions"].mkdir(parents=True, exist_ok=True)
    np.save(directories["positions"] / "layer_1.npy", x.numpy().T)
    chosen += [Unit(1, -1, "channel", "distmult", channel=int(c)) for c in np.sort(rng.choice(np.setdiff1d(np.arange(x.shape[1]), drawn["positions"]), args.per_kind, replace=False))]
    chosen += [Unit(1, -1, "rotated", "distmult", seed=int(rng.integers(2**31))) for _ in range(args.per_kind)]
    rows = rng.permutation(len(chosen))
    units = _deal([replace(unit, index=int(row)) for unit, row in zip(chosen, rows)], args.batch_size, rng)
    units = materialise(units, {"autoencoder": directories["trained"], "distmult": directories["positions"]}, {"autoencoder": directories["untrained"]}, args.out_dir)
    write_key(args.key, units, {"seed": args.seed, "sae": str(args.sae), "untrained_sae": str(args.untrained_sae), "features": {k: v.tolist() for k, v in source.items()}})
    print(f"{len(units)} units in {max(u.batch for u in units) + 1} batches", flush=True)


def label_lipids(args: argparse.Namespace) -> None:
    """For each unit of a blind store, the larger of its ends' shares of lipid nodes among the strongest. Units that are at one floor for most nodes have a high end only."""
    from cleangat.features import load_node_table, load_relation_names
    from cleangat.lipids import all_triples, lipid_sets
    from cleangat.node_concepts import strongest

    inputs = load_inputs(args.inputs_dir)
    block = lipid_sets(load_node_table(args.inputs_dir), all_triples(inputs.triples), load_relation_names(args.inputs_dir)).block
    store, shares = np.load(args.blind_dir / "layer_1.npy", mmap_mode="r"), {}
    for i, row in enumerate(store):
        values = np.asarray(row)[:, None]
        floored = (values == values.min()).mean() > 0.5
        shares[i] = max(float(block[strongest(values, STRONGEST, sign)[0]].mean()) for sign in ((1,) if floored else (1, -1)))
    write(shares, args.output)


SWAPS = ("as rebuilt", "mean", "none", "label", "type", "shuffled", "label, nodes only", "type, nodes only", "shuffled, nodes only")


def swapped_amounts(code, key: dict, model: str, labels: Path, facts, fit: np.ndarray, amounts: dict[str, list[np.ndarray]]) -> list[int]:
    """What to put in place of each labelled autoencoder direction of one labelling pass; returns the directions, in order.

    ``code`` is every node's amounts, (nodes, directions) by column. ``key`` is the
    pass's key and ``model`` the name its trained directions go by there. One
    column per direction is added to each list of ``amounts``, named as in
    ``SWAPS``: the direction as the autoencoder has it; its mean at every node,
    which takes away what it says about nodes; nothing; the label's prediction;
    node type's alone, the part every label gets for free; and the label's
    prediction dealt out again among nodes of the same type.

    A direction is at 0 for most nodes, while a fitted rule gives every node a
    little. So each of the last three is also made as a choice of nodes: as
    many as the direction is really on at, the ones predicted highest, all at
    its average amount where it is on (``nodes only``). Ties are broken at random.
    """
    from cleangat.rules import predict
    from cleangat.score import shuffled_within_type, type_values

    types, chosen = facts.nodes.primary_type, []
    for unit in key["units"]:
        if (unit["model"], unit["kind"]) != (model, "channel"):
            continue
        found = sorted(labels.rglob(f"L1_C{unit['index']:03d}.json"))
        if len(found) != 1:
            raise ValueError(f"{len(found)} labels for unit {unit['index']} in {labels}")
        feature = key["features"]["trained"][unit["channel"]]
        true = code[:, feature].toarray().ravel().astype(np.float64)
        z = (true - unit["mean"]) / unit["std"]
        prediction, by_type = predict(json.loads(found[0].read_text()), facts, z, fit).values, type_values(facts, z, fit)
        swaps = {"label": prediction, "type": by_type, "shuffled": shuffled_within_type(prediction, by_type, types, np.random.default_rng([0, feature])), "mean": np.zeros(len(z))}
        amounts["as rebuilt"].append(true)
        amounts["none"].append(np.zeros(len(true)))
        on, rng = int((true > 0).sum()), np.random.default_rng([1, feature])
        for name in ("label", "type", "shuffled"):
            picked = np.lexsort((rng.random(len(true)), -swaps[name]))[:on]
            amounts[f"{name}, nodes only"].append(np.where(np.isin(np.arange(len(true)), picked), true[true > 0].mean(), 0.0))
        for name, values in swaps.items():
            amounts[name].append(np.clip(values * unit["std"] + unit["mean"], 0, None))  # an amount is never negative
        chosen.append(feature)
    return chosen


def label_rewrite(args: argparse.Namespace) -> None:
    """Score the model with labelled autoencoder directions replaced by what their labels predict.

    Every node's vector is the autoencoder's rebuild. In it, the amounts of the
    labelled directions are swapped, all at once, for each of ``swapped_amounts``'
    replacements. Only labels of trained directions are used.
    """
    from cleangat.features import build_graph_facts
    from cleangat.replace import fit_mask
    from cleangat.sae import encode, load_sae, unit_length

    held_out, _, _ = eval_sets(load_inputs(args.inputs_dir), args.rank_triples)
    facts = build_graph_facts(args.inputs_dir)
    fit = fit_mask(facts.nodes.num_nodes, 0)
    sae, saved = load_sae(args.sae)
    nodes, weights = dv.normalise(*dv.load_vectors(args.checkpoint))
    x, length = unit_length(nodes)
    code, rebuilt = encode(sae, x)
    code = code.tocsc()
    amounts = {name: [] for name in SWAPS}
    chosen = []
    for key_path, labels in zip(args.keys, args.labels, strict=True):
        chosen += swapped_amounts(code, json.loads(key_path.read_text()), "autoencoder", labels, facts, fit, amounts)
    directions = sae.decoder.detach()[torch.as_tensor(chosen)]
    rest = rebuilt - torch.as_tensor(np.stack(amounts["as rebuilt"], axis=1), dtype=torch.float32) @ directions
    result = {"directions": chosen, "of": int(sae.decoder.shape[0]), "original": dv.score_vectors(nodes, weights, held_out).summary(), "swapped": {}}
    for name, columns in amounts.items():
        vectors = (rest + torch.as_tensor(np.stack(columns, axis=1), dtype=torch.float32) @ directions) * length
        result["swapped"][name] = dv.score_vectors(vectors, weights, held_out).summary()
        print(f"{name}: MRR {result['swapped'][name]['mrr']:.4f}, loss {result['swapped'][name]['loss']:.4f}", flush=True)
    write(result, args.output)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, run, output: bool = True) -> argparse.ArgumentParser:
        sub = commands.add_parser(name)
        sub.set_defaults(run=run)
        sub.add_argument("--inputs-dir", type=Path, required=True)
        if output:
            sub.add_argument("--output", type=Path, required=True)
        return sub

    command("families", families, output=False).add_argument("--output-dir", type=Path, required=True)
    sub = command("scores", scores)
    sub.add_argument("--checkpoint", type=Path, required=True)
    sub.add_argument("--rank-triples", type=int, default=RANK_TRIPLES)
    sub = command("agreement", agreement)
    sub.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    sub.add_argument("--families-dir", type=Path, required=True)
    sub = command("concepts", concepts)
    source = sub.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--gat", type=Path, help="a layer's activations, (channels, nodes)")
    sub.add_argument("--untrained", action="store_true", help="the vectors the checkpoint's run started from, in place of its own")
    sub.add_argument("--families-dir", type=Path, required=True)
    sub = command("sae", sae_measures)
    sub.add_argument("--sae", type=Path, required=True)
    sub.add_argument("--families-dir", type=Path, required=True)
    sub.add_argument("--rank-triples", type=int, default=RANK_TRIPLES)
    sub = command("sae-agreement", sae_agreement)
    sub.add_argument("--saes", type=Path, nargs="+", required=True, help="the first is paired with each of the others")
    sub.add_argument("--families-dir", type=Path, required=True)
    sub = command("label-rewrite", label_rewrite)
    sub.add_argument("--checkpoint", type=Path, required=True)
    sub.add_argument("--sae", type=Path, required=True)
    sub.add_argument("--keys", type=Path, nargs="+", required=True, help="each labelling pass's key.json")
    sub.add_argument("--labels", type=Path, nargs="+", required=True, help="each pass's label folder, in the same order")
    sub.add_argument("--rank-triples", type=int, default=RANK_TRIPLES)
    command("label-lipids", label_lipids).add_argument("--blind-dir", type=Path, required=True)
    sub = commands.add_parser("blind")
    sub.set_defaults(run=blind)
    sub.add_argument("--checkpoint", type=Path, required=True, help="the run both autoencoders were made from")
    for name in ("sae", "untrained-sae", "work-dir", "out-dir", "key"):
        sub.add_argument(f"--{name}", type=Path, required=True)
    sub.add_argument("--exclude-key", type=Path, default=None)
    sub.add_argument("--per-kind", type=int, default=10)
    sub.add_argument("--min-active", type=int, default=500)
    sub.add_argument("--batch-size", type=int, default=8)
    sub.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    torch.set_flush_denormal(True)
    args.run(args)


if __name__ == "__main__":
    main()
