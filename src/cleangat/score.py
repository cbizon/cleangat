"""Score written labels: on held-out nodes, and by replacing the units in the model.

Every measure is read against node type, which labels get for free.

1. **Held-out fit.** The label's prediction (per-type intercepts plus its
   fitted terms, fitted on the fitting half) against the unit's real values
   on the other half, which the labeller never saw.

2. **Held-out by source.** The same, with the pole's dominant source
   vocabulary held out of the fit, so that naming a block earns nothing
   (``source_held_out``).

3. **Precision**, on the held-out half: at three thresholds, inside each
   type that holds much of the pole, and with the pole's dominant source
   removed (``pole_precision``).

4. **The text reference.** A linear probe from the SapBERT embedding, alone
   and on what the label leaves over. Not a label: it says how much of what
   the rules miss is in the node's own text (``text_probe_residual``).

5. **Replacement.** The unit is overwritten at every node and the model
   rescored (``replace``). Modes, all read against mean-ablation:
     - ``mean``: a constant, the unit switched off;
     - ``type``: the per-type means, the free part of every label;
     - ``label``: the label's prediction;
     - ``shuffled``: the label's prediction with what it adds to type
       permuted among nodes of the same type. A label has to beat this;
   by KL, loss and MRR recovery. Single units are small (results in
   docs/replacement-first-look.md), so each also carries the paired KL
   difference between ``shuffled`` and ``label`` with its standard error.

6. **Together.** Every labelled unit of a layer replaced at once, in each
   mode, with the layer's other units left alone.

With ``--key`` the labels are of a blind store (``units``): the key says what
each unit was, and the output also carries the comparison of real channels
with the null units, agreement between duplicate labels, and whether the
labellers could tell what they were labelling. With ``--thresholds`` each
unit gets a computed verdict.
"""

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components

from cleangat.dossier import selection_accuracy, strongest_mask
from cleangat.features import GraphFacts, build_graph_facts
from cleangat.graph_data import load_inputs
from cleangat.replace import DEFAULT_LOSS_TRIPLES, DEFAULT_RANK_TRIPLES, Harness, build_harness, fit_mask, layer_replacements, unit_sweep
from cleangat.rules import evaluate, predict, terms, type_design
from cleangat.units import Unit, load_flipped, load_key

QUANTILES = (0.001, 0.01, 0.05)  # precision is reported against each; labellers work against the middle one
TYPE_SHARE = 0.2  # a type holding this much of a pole's target gets its own within-type precision
MIN_TARGET = 20  # fewer target nodes than this and a precision or a split says nothing
MIN_SUPPORT = 20  # nodes a term must name outside a held-out source for its slope to be informed there
REDUNDANCY_NODES = 50_000  # nodes sampled to compare every label with every other
PROBE_CHUNK = 128  # units scored by the text probe at once: two float32 (units, nodes) arrays
THRESHOLD_KEYS = {"added_r2", "precision_lift", "block_share", "text_added_r2", "type_r2", "redundancy_r",
                  "min_ablation_kl", "shuffle_z"}
POLES = (("positive", 1), ("negative", -1))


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


def _lift(accuracy: dict, base: float) -> dict:
    """A precision with the base rate it is read against; ``lift`` is their ratio."""
    return {"base_rate": float(base), "precision_at_top": accuracy["precision_at_top"], "judged_on": accuracy["judged_on"],
            "lift": float(accuracy["precision_at_top"] / base)}


def within_type_precision(facts: GraphFacts, held: np.ndarray, high: np.ndarray, flagged: np.ndarray, ranked: np.ndarray) -> list[dict]:
    """Does the rule order nodes inside a type? One row per type holding ``TYPE_SHARE`` of the target.

    Target and candidates are both cut down to the type. A rule that only
    names the type is constant there and scores the base rate, which is the
    share of the type's nodes that are in the target: in a pole that is 98%
    one type, far above the graph-wide 1%. A rule that names no node of the
    type picks nothing out there and scores zero, judged on no nodes.
    """
    types = facts.nodes.primary_type
    rows = []
    counts = np.bincount(types[high], minlength=len(facts.nodes.type_names))
    for t in np.argsort(-counts):
        share = counts[t] / max(int(high.sum()), 1)
        if share < TYPE_SHARE:
            break
        inside = held & (types == t)
        row = {"type": facts.nodes.type_names[t], "share_of_target": float(share), "target": int(counts[t])}
        if (ranked[inside] > 0).any():
            row.update(_lift(selection_accuracy(inside, high & inside, flagged, ranked), counts[t] / int(inside.sum())))
        else:
            row.update(base_rate=float(counts[t] / inside.sum()), precision_at_top=0.0, judged_on=0, lift=0.0)
        rows.append(row)
    return rows


def block_removed_precision(facts: GraphFacts, held: np.ndarray, high: np.ndarray, flagged: np.ndarray, ranked: np.ndarray) -> dict:
    """Precision after the target's largest source vocabulary is dropped from target and candidates alike.

    A pole owned by one source is a legitimate finding; this asks whether the
    rule describes anything outside it. With fewer than ``MIN_TARGET`` target
    nodes left there is nothing to ask, and ``testable`` is false. A rule that
    names nothing outside the source scores zero there, judged on no nodes.
    """
    prefixes, counts = np.unique(facts.nodes.prefixes[high], return_counts=True)
    source = prefixes[np.argmax(counts)]
    out = {"source": str(source), "share": float(counts.max() / high.sum())}
    rest = held & (facts.nodes.prefixes != source)
    target = high & rest
    if target.sum() < MIN_TARGET:
        return {**out, "testable": False, "target": int(target.sum())}
    out.update(testable=True, target=int(target.sum()))
    if not (ranked[rest] > 0).any():
        return {**out, "base_rate": float(target.sum() / rest.sum()), "precision_at_top": 0.0, "judged_on": 0, "lift": 0.0}
    return {**out, **_lift(selection_accuracy(rest, target, flagged, ranked), float(target.sum() / rest.sum()))}


def pole_precision(facts: GraphFacts, z: np.ndarray, fit: np.ndarray, flagged: np.ndarray, ranked: np.ndarray, sign: int) -> dict:
    """One pole's precision, on the half of the nodes its labeller never saw.

    ``ranked`` is the rule's own value signed towards the pole; the type
    intercepts take no part, so a rule earns nothing here for what type gives
    it in the fit. ``in_sample`` is the same number on the fitting half, which
    is what the labeller pruned on; the gap is what that pruning overfitted.
    ``lift`` is the within-type precision over its base rate, weighted by
    each type's share of the target, or the whole-graph figure when no type
    holds ``TYPE_SHARE`` of the pole.
    """
    held = ~fit
    high, base = strongest_mask(held, z, sign)
    out = {"base_rate": base, **selection_accuracy(held, high, flagged, ranked)}
    out["in_sample"] = selection_accuracy(fit, strongest_mask(fit, z, sign)[0], flagged, ranked)["precision_at_top"]
    out["by_threshold"] = {
        str(q): selection_accuracy(held, strongest_mask(held, z, sign, q)[0], flagged, ranked)["precision_at_top"] for q in QUANTILES
    }
    out["within_type"] = within_type_precision(facts, held, high, flagged, ranked)
    out["block_removed"] = block_removed_precision(facts, held, high, flagged, ranked)
    rows = out["within_type"]
    if rows:
        out["lift"] = float(sum(row["lift"] * row["share_of_target"] for row in rows) / sum(row["share_of_target"] for row in rows))
    else:
        out["lift"] = out["precision_at_top"] / base
    return out


def label_precision(label: dict, facts: GraphFacts, z: np.ndarray, fit: np.ndarray, coefficients: dict) -> dict:
    """Each pole's precision and recall, beside its fit.

    A label can add almost no R^2 and still name the right nodes, when node
    type already supplies the pole's mean and the rule supplies the ordering
    within it. Two labellers found poles like that at 33-37% precision with
    under 0.01 added R^2, so a score read from loss or R^2 alone would call
    them node type and be wrong.
    """
    out = {}
    for pole, sign in POLES:
        if not label.get(pole):
            continue
        parts = [evaluate(t, facts) for t in terms(label[pole])]
        weights = [coefficients.get(f"{pole}[{i}]", 0.0) for i in range(len(parts))]
        flagged = np.any([p != 0 for p in parts], axis=0)
        ranked = sum(w * v for w, v in zip(weights, parts)) * sign
        out[pole] = pole_precision(facts, z, fit, flagged, ranked, sign)
    return out


def pole_added_r2(label: dict, facts: GraphFacts, z: np.ndarray, fit: np.ndarray, held_out_r2: float) -> dict[str, float]:
    """What each pole's rule adds to the held-out fit: the label's R^2 minus its R^2 with that pole's terms taken out.

    A label is one fit: node type plus every term of both poles, weighted
    together. So its R^2 is one number for the unit, while precision is per
    pole. This splits the fit the same way, by refitting without one pole.
    The two parts need not sum to what the whole label adds: where the poles'
    terms overlap, each can stand in for the other and both look small. With
    only one pole labelled, its share is everything the label adds.
    """
    out = {}
    for pole, _ in POLES:
        if not label.get(pole):
            continue
        without = predict({**label, pole: None}, facts, z, fit)
        out[pole] = held_out_r2 - without.held_out_r2
    return out


def _centred_by_type(values: np.ndarray, types: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """``values`` over the mask ``nodes``, minus each node's own type's mean there: what type intercepts leave."""
    v, t = values[nodes], types[nodes].astype(np.int64)
    sums, counts = np.bincount(t, weights=v), np.bincount(t)
    return v - (sums / np.maximum(counts, 1))[t]


def source_held_out(label: dict, facts: GraphFacts, z: np.ndarray, fit: np.ndarray) -> dict:
    """What the label adds to type inside a source vocabulary it was not fitted on, for each pole.

    The source held out is the one holding most of the pole's strongest
    fitting nodes: the block a rule would be memorising. Sources and types
    are nearly the same partition in this graph, so the source cannot also be
    held out of the type baseline (the intercept of a type that is 91% one
    source would be fitted on almost nothing). So:

    1. the rule's coefficients are fitted, with type intercepts, on the
       fitting nodes outside the source, and only the coefficients are kept;
    2. on the held-out half inside the source, type intercepts are refitted
       alone, for the baseline and for what the frozen rule leaves;
    3. ``added_r2`` is the difference in R^2 there.

    A term that is zero outside the source has no coefficient to carry in and
    adds nothing, which is the penalty for naming the block. A term that
    varies inside the source but names fewer than ``MIN_SUPPORT`` nodes
    outside it has no slope to carry in either, through no fault of the
    label: the pole is then ``testable: false``, not failed.
    """
    types = facts.nodes.primary_type
    columns = {pole: [evaluate(t, facts) for t in terms(label[pole])] for pole, _ in POLES if label.get(pole)}
    everything = np.stack([c for parts in columns.values() for c in parts], axis=1) if columns else None
    out = {}
    for pole, sign in POLES:
        if pole not in columns:
            continue
        high, _ = strongest_mask(fit, z, sign)
        prefixes, counts = np.unique(facts.nodes.prefixes[high], return_counts=True)
        source = prefixes[np.argmax(counts)]
        inside = facts.nodes.prefixes == source
        outside, held = fit & ~inside, ~fit & inside
        record = {"source": str(source), "share_of_target": float(counts.max() / high.sum()), "nodes": int(held.sum())}
        total = z[held] - z[held].mean() if held.any() else np.zeros(0)
        if held.sum() < MIN_TARGET or outside.sum() < MIN_TARGET or float(total @ total) == 0.0:
            out[pole] = {**record, "testable": False}
            continue
        informed = True
        for column in columns[pole]:
            varies_inside = _centred_by_type(column, types, held).std() > 1e-9
            supported = (column[outside] != 0).sum() >= MIN_SUPPORT and _centred_by_type(column, types, outside).std() > 1e-9
            informed &= supported or not varies_inside
        design = np.concatenate([type_design(facts, outside), everything], axis=1)
        coef, *_ = np.linalg.lstsq(design[outside], z[outside], rcond=None)
        rule = everything @ coef[-everything.shape[1]:]
        baseline = _centred_by_type(z, types, held)
        left = _centred_by_type(z - rule, types, held)
        ss = float(total @ total)
        type_r2, label_r2 = 1.0 - float(baseline @ baseline) / ss, 1.0 - float(left @ left) / ss
        out[pole] = {**record, "testable": bool(informed), "type_only_r2": type_r2, "added_r2": label_r2 - type_r2}
    return out


def text_probe_residual(text: np.ndarray, types: np.ndarray, fit: np.ndarray, targets: np.ndarray,
                        ridge: float = 1e-4, chunk: int = 16384) -> np.ndarray:
    """Held-out sum of squares left in each target by type intercepts plus a linear probe on the text embedding.

    ``targets`` is (units, nodes). The probe is fitted on ``fit`` and its
    residual summed over the other nodes. Intercepts are handled by centring
    text and targets on each type's fitting-half mean, which is the same fit;
    a type with no fitting node is centred on the overall mean. The ridge
    term, ``ridge`` times the mean diagonal of the Gram matrix, is only there
    to keep the solve well conditioned: SapBERT's dimensions are correlated.
    The text is read in chunks, three passes, so the (nodes, 768) embedding
    is never held in memory as float64.
    """
    n, dim = text.shape
    types = types.astype(np.int64)
    num_types = int(types.max()) + 1
    targets = np.asarray(targets)

    def onehot(rows: np.ndarray) -> sparse.csr_matrix:
        return sparse.csr_matrix((np.ones(len(rows)), (types[rows], np.arange(len(rows)))), shape=(num_types, len(rows)))

    def blocks(mask: np.ndarray):
        nodes = np.flatnonzero(mask)
        for start in range(0, len(nodes), chunk):
            rows = nodes[start : start + chunk]
            yield rows, np.asarray(text[rows], dtype=np.float64), np.asarray(targets[:, rows], dtype=np.float64).T

    counts = np.bincount(types[fit], minlength=num_types).astype(np.float64)
    text_sum, target_sum = np.zeros((num_types, dim)), np.zeros((num_types, len(targets)))
    for rows, x, y in blocks(fit):
        hot = onehot(rows)
        text_sum += hot @ x
        target_sum += hot @ y
    seen = counts > 0
    text_mean = np.where(seen[:, None], text_sum / np.maximum(counts, 1)[:, None], text_sum.sum(axis=0) / counts.sum())
    target_mean = np.where(seen[:, None], target_sum / np.maximum(counts, 1)[:, None], target_sum.sum(axis=0) / counts.sum())

    gram, cross = np.zeros((dim, dim)), np.zeros((dim, len(targets)))
    for rows, x, y in blocks(fit):
        x -= text_mean[types[rows]]
        y -= target_mean[types[rows]]
        gram += x.T @ x
        cross += x.T @ y
    gram[np.diag_indices(dim)] += ridge * np.trace(gram) / dim
    weights = np.linalg.solve(gram, cross)

    left = np.zeros(len(targets))
    for rows, x, y in blocks(~fit):
        residual = (y - target_mean[types[rows]]) - (x - text_mean[types[rows]]) @ weights
        left += (residual**2).sum(axis=0)
    return left


def shuffled_within_type(values: np.ndarray, type_fit: np.ndarray, types: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The label's prediction with what it adds to type permuted among nodes of the same type.

    Same per-type means, same spread within each type, attached to the wrong
    nodes: what the label would be worth if its rule picked nodes at random.
    """
    added = values - type_fit
    out = type_fit.copy()
    for t in np.unique(types):
        members = np.flatnonzero(types == t)
        out[members] += added[rng.permutation(members)]
    return out


def held_out_scores(
    labels: list[dict], facts: GraphFacts, activations_dir: Path, fit: np.ndarray,
    sink: Callable[[int, int, str, np.ndarray], None] | None = None,
    key: dict[tuple[int, int], Unit] | None = None, text: np.ndarray | None = None, seed: int = 0,
) -> tuple[list[dict], np.ndarray, dict[tuple[int, int], np.ndarray]]:
    """Everything about each label that needs no model: fit, precision, the source split, the text reference.

    Returns the records; each label's rule part (its prediction minus the
    per-type fit) on a fixed sample of ``REDUNDANCY_NODES`` nodes, one row a
    label; and the same at every node for the units in a duplicate pair.

    ``sink(layer, channel, mode, values)`` receives the label's prediction
    (mode ``label``), the per-type fit (``type``) and the shuffled prediction
    (``shuffled``) for each unit, so a caller can write them straight into
    replacement matrices. Holding them all would take ~5 MB a unit, too much
    for 768 units in an ASHE pod.

    With ``key`` the activations are a blind store: a unit flagged there is
    fitted on the complementary half, and the record says what the unit was.
    """
    flipped = load_flipped(activations_dir)
    if flipped and key is None:
        raise ValueError(f"{activations_dir} is a blind store; scoring it needs its key")
    types = facts.nodes.primary_type
    n = facts.nodes.num_nodes
    sample = np.sort(np.random.default_rng(seed).choice(n, min(n, REDUNDANCY_NODES), replace=False))
    paired = set()
    for unit in (key or {}).values():
        if unit.duplicate_of is not None:
            paired |= {(unit.layer, unit.index), (unit.layer, unit.duplicate_of)}

    records, rule_sample, pair_rules = [], [], {}
    pending: list[tuple[dict, np.ndarray, np.ndarray, np.ndarray]] = []  # record, unit, what the label leaves, fitting half

    def flush() -> None:
        """The text reference for the records waiting: the probe alone, and on what each label leaves."""
        for half in (False, True):
            group = [item for item in pending if item[0].get("flipped", False) == half]
            if not group or text is None:
                continue
            unit_fit = ~fit if half else fit
            held = ~unit_fit
            alone = text_probe_residual(text, types, unit_fit, np.stack([z for _, z, _, _ in group]))
            after = text_probe_residual(text, types, unit_fit, np.stack([left for _, _, left, _ in group]))
            for (record, z, _, _), ss_alone, ss_after in zip(group, alone, after):
                centred = z[held] - z[held].mean()
                total = float(centred @ centred)
                probe_r2, both_r2 = 1.0 - float(ss_alone) / total, 1.0 - float(ss_after) / total
                record["text_probe"] = {
                    "r2": probe_r2, "added_to_type": probe_r2 - record["type_only_r2"],
                    "label_then_probe_r2": both_r2, "added_to_label": both_r2 - record["held_out_r2"],
                }
        pending.clear()

    for label in labels:
        layer, channel = label["layer"], label["channel"]
        z = np.asarray(np.load(activations_dir / f"layer_{layer}.npy", mmap_mode="r")[channel], dtype=np.float64)
        unit = key[(layer, channel)] if key is not None else None
        unit_fit = ~fit if unit is not None and unit.flipped else fit
        p = predict(label, facts, z, unit_fit)
        type_fit = type_values(facts, z, unit_fit)
        if sink is not None:
            rng = np.random.default_rng([seed, layer, channel])
            sink(layer, channel, "label", p.values)
            sink(layer, channel, "type", type_fit)
            sink(layer, channel, "shuffled", shuffled_within_type(p.values, type_fit, types, rng))
        record = {
            "layer": layer, "channel": channel,
            "precision": label_precision(label, facts, z, unit_fit, p.coefficients),
            "source_held_out": source_held_out(label, facts, z, unit_fit),
            "pole_added_r2": pole_added_r2(label, facts, z, unit_fit, p.held_out_r2),
            "verdict": label.get("verdict"), "pole_verdicts": label.get("pole_verdicts"), "confidence": label.get("confidence"),
            "held_out_r2": p.held_out_r2, "type_only_r2": p.type_only_r2, "added_r2": p.held_out_r2 - p.type_only_r2,
            "held_out_correlation": p.held_out_correlation, "coefficients": p.coefficients,
        }
        if unit is not None:
            record.update(kind=unit.kind, model=unit.model, source_channel=unit.channel, flipped=unit.flipped,
                          duplicate_of=unit.duplicate_of, guess=label.get("guess"))
        rule = (p.values - type_fit).astype(np.float32)
        rule_sample.append(rule[sample])
        if (layer, channel) in paired:
            pair_rules[(layer, channel)] = rule
        records.append(record)
        pending.append((record, z.astype(np.float32), (z - p.values).astype(np.float32), unit_fit))
        if len(pending) == PROBE_CHUNK:
            flush()
    flush()
    return records, np.stack(rule_sample), pair_rules


# --------------------------------------------------------------------------- what the records add up to


def precision_lift(record: dict) -> float:
    """A unit's best pole: within-type precision over its base rate. 1.0, the base rate, for a unit with no rule that names anything."""
    return max((stats["lift"] for stats in record["precision"].values()), default=1.0)


def load_thresholds(path: Path) -> dict[str, float]:
    thresholds = json.loads(path.read_text())
    if set(thresholds) != THRESHOLD_KEYS:
        raise ValueError(f"{path} must set exactly {sorted(THRESHOLD_KEYS)}; "
                         f"missing {sorted(THRESHOLD_KEYS - set(thresholds))}, unknown {sorted(set(thresholds) - THRESHOLD_KEYS)}")
    return {k: float(v) for k, v in thresholds.items()}


def computed_verdict(record: dict, thresholds: dict[str, float]) -> dict:
    """A verdict from measured quantities and fixed thresholds, so it does not move with the instructions.

    Per pole:
      - ``feature``: the rule's within-type precision is ``precision_lift``
        times its base rate, and either the pole's largest source holds less
        than ``block_share`` of it or the rule still passes with that source
        removed;
      - ``block``: it passes, the pole is mostly one source, and nothing shows
        the rule working outside that source;
      - otherwise, what explains the unit without a rule: ``text`` if the
        text probe adds ``text_added_r2`` to the label, else ``type`` if node
        type alone explains ``type_r2`` of it, else ``unclear``.
    The unit is ``feature`` if either pole is, else ``block`` if either is,
    else the same fallback. ``mixed`` is not computed: whether a pole's terms
    are one claim is a reading, and stays with the labeller.

    ``mass_shift`` flags a label that adds ``added_r2`` to type while neither
    pole passes on precision: it moves a population's mean without picking
    out the pole.
    """
    probe = record.get("text_probe")
    if probe is not None and probe["added_to_label"] >= thresholds["text_added_r2"]:
        fallback = "text"
    elif record["type_only_r2"] >= thresholds["type_r2"]:
        fallback = "type"
    else:
        fallback = "unclear"
    poles = {}
    for pole, _ in POLES:
        stats = record["precision"].get(pole)
        if stats is None or stats["lift"] < thresholds["precision_lift"]:
            poles[pole] = fallback
            continue
        block = stats["block_removed"]
        outside = block["testable"] and block["lift"] >= thresholds["precision_lift"]
        poles[pole] = "block" if block["share"] >= thresholds["block_share"] and not outside else "feature"
    found = set(poles.values())
    verdict = "feature" if "feature" in found else "block" if "block" in found else fallback
    out = {"verdict": verdict, "pole_verdicts": poles,
           "mass_shift": bool(record["added_r2"] >= thresholds["added_r2"] and not found & {"feature", "block"}),
           "agrees_with_labeller": verdict == record["verdict"]}
    replacement = record.get("replacement")
    if replacement is not None:
        contrast = record["replacement_contrasts"]["shuffled-label"]
        out["replacement_measurable"] = bool(replacement["mean"]["kl"] >= thresholds["min_ablation_kl"])
        out["beats_shuffle"] = bool(contrast["se"] > 0 and contrast["delta"] / contrast["se"] >= thresholds["shuffle_z"])
    return out


def median_difference(first: np.ndarray, second: np.ndarray, rng: np.random.Generator, draws: int = 2000) -> dict:
    """Median of ``first`` minus median of ``second``, with a 95% bootstrap interval."""
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    a = np.median(first[rng.integers(0, len(first), (draws, len(first)))], axis=1)
    b = np.median(second[rng.integers(0, len(second), (draws, len(second)))], axis=1)
    low, high = np.quantile(a - b, [0.025, 0.975])
    return {"first_median": float(np.median(first)), "second_median": float(np.median(second)), "n_first": len(first),
            "n_second": len(second), "difference": float(np.median(first) - np.median(second)), "interval": [float(low), float(high)]}


def null_comparison(records: list[dict], seed: int = 0) -> dict:
    """Real channels against each kind of null unit, per model, on the continuous measures.

    ``difference`` is channels minus null. What each sign is taken to mean
    was fixed before any null unit was labelled: docs/labelling-strategy.md,
    section 6.3. Duplicates are left out, so no channel counts twice.
    """
    rng = np.random.default_rng(seed)
    measures = {"added_r2": lambda r: r["added_r2"], "precision_lift": precision_lift}
    out: dict = {}
    for model in sorted({r["model"] for r in records}):
        mine = [r for r in records if r["model"] == model and r["duplicate_of"] is None]
        real = [r for r in mine if r["kind"] == "channel"]
        for kind in sorted({r["kind"] for r in mine} - {"channel"}):
            null = [r for r in mine if r["kind"] == kind]
            if real and null:
                out.setdefault(model, {})[f"channel-{kind}"] = {
                    name: median_difference([f(r) for r in real], [f(r) for r in null], rng) for name, f in measures.items()
                }
    return out


def _correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    """Pearson r; None when both are constant (two labels that say nothing), 0 when one is."""
    varies = (a.std() > 0, b.std() > 0)
    if not any(varies):
        return None
    return float(np.corrcoef(a, b)[0, 1]) if all(varies) else 0.0


def duplicate_agreement(records: list[dict], pair_rules: dict[tuple[int, int], np.ndarray]) -> dict:
    """How far two labellers of one unit agree, by arm.

    Agreement is the correlation, over every node, between what each label
    adds to type. ``same`` pairs were shown the same dossier, so their
    agreement is agreement given identical evidence: an upper bound.
    ``complementary`` pairs were shown disjoint halves of the nodes, which is
    the estimate of agreement about the unit. A pair in which neither label
    has a rule agrees that nothing explains the unit, and is counted apart.
    """
    by_unit = {(r["layer"], r["channel"]): r for r in records}
    arms: dict[str, list[dict]] = {"same": [], "complementary": []}
    unlabelled = 0
    for record in records:
        if record.get("duplicate_of") is None:
            continue
        original = by_unit.get((record["layer"], record["duplicate_of"]))
        if original is None:
            unlabelled += 1
            continue
        r = _correlation(pair_rules[(record["layer"], record["channel"])], pair_rules[(record["layer"], record["duplicate_of"])])
        pair = {"layer": record["layer"], "units": [record["duplicate_of"], record["channel"]], "correlation": r}
        if "computed" in record:
            pair["verdicts"] = [original["computed"]["verdict"], record["computed"]["verdict"]]
        arms["complementary" if record["flipped"] else "same"].append(pair)
    out: dict = {"pairs_missing_a_label": unlabelled}
    for arm, pairs in arms.items():
        measured = [p["correlation"] for p in pairs if p["correlation"] is not None]
        out[arm] = {
            "pairs": pairs, "n": len(pairs), "both_without_a_rule": len(pairs) - len(measured),
            "median_correlation": float(np.median(measured)) if measured else None,
        }
        if pairs and "verdicts" in pairs[0]:
            out[arm]["verdicts_match"] = float(np.mean([p["verdicts"][0] == p["verdicts"][1] for p in pairs]))
    return out


def blinding_check(records: list[dict]) -> dict:
    """Could the labellers tell what they were labelling? Their guesses against the key.

    ``model``: which architecture; chance is one over the number of models,
    tested by an exact binomial. ``real``: a trained channel or a null unit;
    the classes are unequal, so the figure is balanced accuracy and the test
    is Fisher's exact on the two-by-two table. A small p-value means the
    blinding leaked, and comparisons between models or with the nulls are to
    be reported as unblinded.
    """
    missing = [f"{r['layer']}:{r['channel']}" for r in records
               if not isinstance(r.get("guess"), dict) or not isinstance(r["guess"].get("real"), bool) or "model" not in r["guess"]]
    if missing:
        raise ValueError(f"labels with no guess of model and real-or-null: {missing[:10]}{' ...' if len(missing) > 10 else ''}")
    models = sorted({r["model"] for r in records})
    unknown = sorted({r["guess"]["model"] for r in records} - set(models))
    if unknown:
        raise ValueError(f"guessed models {unknown} are not among {models}")
    right = sum(r["guess"]["model"] == r["model"] for r in records)
    out = {"model": {"n": len(records), "correct": right, "accuracy": right / len(records), "chance": 1 / len(models),
                     "p_value": float(stats.binomtest(right, len(records), 1 / len(models)).pvalue)}}
    table = np.zeros((2, 2), dtype=int)  # rows: truly real, truly null; columns: guessed real, guessed null
    for r in records:
        table[int(r["kind"] != "channel"), int(not r["guess"]["real"])] += 1
    rates = [table[i, i] / table[i].sum() for i in range(2) if table[i].sum()]
    out["real"] = {"table": table.tolist(), "balanced_accuracy": float(np.mean(rates)),
                   "p_value": float(stats.fisher_exact(table)[1]) if all(table.sum(axis=1)) else None}
    return out


def redundancy(records: list[dict], rule_sample: np.ndarray, threshold: float) -> dict:
    """How many distinct things the labels describe: clusters of labels whose rule parts correlate.

    Two labels are joined when the absolute correlation of what they add to
    type, over the sampled nodes, reaches ``threshold``; clusters are the
    connected components. 150 units labelled "degree" are one finding, not
    150. Labels with no rule are left out. Counts are per model, over real
    channels only, and again over those with a computed verdict of ``feature``.
    """
    varies = rule_sample.std(axis=1) > 0
    out: dict = {}
    for record in records:
        record["cluster"] = None
    groups = sorted({r.get("model") for r in records}, key=str)
    for model in groups:
        chosen = [i for i, r in enumerate(records)
                  if r.get("model") == model and varies[i] and r.get("kind", "channel") == "channel" and r.get("duplicate_of") is None]
        if not chosen:
            continue
        correlation = np.abs(np.corrcoef(rule_sample[chosen])) if len(chosen) > 1 else np.ones((1, 1))
        _, cluster = connected_components(sparse.csr_matrix(correlation >= threshold), directed=False)
        for i, c in zip(chosen, cluster):
            records[i]["cluster"] = int(c)
        features = [c for i, c in zip(chosen, cluster) if records[i].get("computed", {}).get("verdict") == "feature"]
        out[str(model)] = {"labels_with_a_rule": len(chosen), "clusters": int(cluster.max()) + 1,
                           "features": len(features), "feature_clusters": len(set(features))}
    return out


# --------------------------------------------------------------------------- replacement


def replacement_matrices(harness: Harness, mean: dict) -> tuple[dict[str, dict[int, torch.Tensor]], Callable]:
    """(nodes, channels) per layer and mode, starting as the unit's own values, and a sink that fills them."""
    out: dict[str, dict[int, torch.Tensor]] = {"mean": mean, "type": {}, "label": {}, "shuffled": {}}
    for layer in range(1, harness.states.num_layers + 1):
        for mode in ("type", "label", "shuffled"):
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


def blind_sink(sink: Callable, key: dict[tuple[int, int], Unit], model: str) -> tuple[Callable, dict[tuple[int, int], tuple[int, int]]]:
    """A sink for a blind store's labels: it sends each real channel of ``model`` to its own place and scale.

    The blind store holds standardised values, so a prediction fitted there
    is put back on the channel's scale with the key's mean and standard
    deviation before it goes into the model. Null units have no place in the
    model, the other model's channels belong to another run, and a duplicate
    would overwrite its original, so none of those is replaced. Returns the
    sink and, for each unit it accepts, the model's (layer, channel).
    """
    accepted = {name: (unit.layer, unit.channel) for name, unit in key.items()
                if unit.kind == "channel" and unit.model == model and unit.duplicate_of is None}

    def send(layer: int, channel: int, mode: str, values: np.ndarray) -> None:
        if (layer, channel) in accepted:
            unit = key[(layer, channel)]
            sink(unit.layer, unit.channel, mode, values * unit.std + unit.mean)

    return send, accepted


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--activations-dir", type=Path, required=True, help="a run's activations, or a blind store with --key")
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-replacement", action="store_true", help="held-out fit only")
    parser.add_argument("--no-text-probe", action="store_true", help="skip the text reference, which reads the whole embedding")
    parser.add_argument("--key", type=Path, default=None, help="the key of a blind store: adds nulls, duplicates and the blinding check")
    parser.add_argument("--model", default=None, help="with --key, the model --checkpoint is: its channels are the ones replaced")
    parser.add_argument("--thresholds", type=Path, default=None, help="JSON thresholds, set on the pilot: adds computed verdicts")


def main(argv: list[str] | None = None) -> None:
    from cleangat.train import pick_device

    parser = argparse.ArgumentParser(description="Score labels by held-out fit and by replacing their units")
    add_arguments(parser)
    args = parser.parse_args(argv)

    started = time.time()
    labels = load_labels(args.labels_dir)
    if not labels:
        raise SystemExit(f"No labels in {args.labels_dir}")
    key = load_key(args.key) if args.key else None
    thresholds = load_thresholds(args.thresholds) if args.thresholds else None
    if key is not None and not args.no_replacement and args.model not in {unit.model for unit in key.values()}:
        raise SystemExit(f"--model must name the model --checkpoint is, one of {sorted({unit.model for unit in key.values()})}")
    facts = build_graph_facts(args.inputs_dir)
    fit = fit_mask(facts.nodes.num_nodes, args.seed)
    text = None if args.no_text_probe else np.load(args.inputs_dir / "text_embeddings.npy", mmap_mode="r")
    out = {"checkpoint": str(args.checkpoint), "seed": args.seed, "thresholds": thresholds}
    if args.no_replacement:
        records, rule_sample, pair_rules = held_out_scores(labels, facts, args.activations_dir, fit, key=key, text=text, seed=args.seed)
    else:
        device = pick_device(args.device)
        harness, baselines, info = build_harness(
            load_inputs(args.inputs_dir), args.checkpoint, device, args.seed, DEFAULT_LOSS_TRIPLES, DEFAULT_RANK_TRIPLES, 2_000_000
        )
        out["reference"] = {k: info["reference"][k] for k in ("loss", "mrr")}
        matrices, sink = replacement_matrices(harness, baselines["mean"])
        if key is None:
            place = {(label["layer"], label["channel"]): (label["layer"], label["channel"]) for label in labels}
        else:
            sink, place = blind_sink(sink, key, args.model)
        records, rule_sample, pair_rules = held_out_scores(labels, facts, args.activations_dir, fit, sink, key, text, args.seed)
        print(f"held-out fit for {len(labels)} labels ({time.time() - started:.0f}s)", flush=True)
        by_place = {place[(r["layer"], r["channel"])]: r for r in records if (r["layer"], r["channel"]) in place}
        units = sorted(by_place)
        for i, record in enumerate(unit_sweep(harness, units, matrices, contrasts=[("shuffled", "label"), ("mean", "label")])):
            target = by_place[(record["layer"], record["channel"])]
            target["replacement"] = {
                mode: {k: v for k, v in values.items() if k != "per_relation_mrr"} for mode, values in record["modes"].items()
            }
            target["replacement_contrasts"] = record["contrasts"]
            if i % 16 == 0:
                print(f"{i + 1}/{len(units)} units replaced ({time.time() - started:.0f}s)", flush=True)
        out["layers_together"] = layer_together(harness, units, matrices)
    if thresholds is not None:
        for record in records:
            record["computed"] = computed_verdict(record, thresholds)
        out["redundancy"] = redundancy(records, rule_sample, thresholds["redundancy_r"])
    if key is not None:
        out["nulls"] = null_comparison(records, args.seed)
        out["duplicates"] = duplicate_agreement(records, pair_rules)
        out["blinding"] = blinding_check(records)
    out["units"] = records
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.output} ({time.time() - started:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
