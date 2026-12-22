"""Replacement tests: overwrite units and measure what the model loses.

A unit's explanation is judged by whether it can stand in for the unit. The
unit's values ``z`` at every node are overwritten with what the explanation
predicts, the rest of the network runs on that, and the loss on a fixed set
of validation edges says how much the model lost. A written explanation
enters as a rule that computes one number per node; this module only needs
the numbers.

Every replacement is read against two references, on the same edges:
  - the original model (nothing replaced), and
  - mean-ablation (the unit set to a constant: it says nothing per node).
``recovered = (loss_ablated - loss_replaced) / (loss_ablated - loss_original)``
is the share of the unit's contribution the replacement keeps: 1 means it
loses nothing, 0 means it is no better than a constant. When ablating the unit
barely moves the loss, that ratio is noise, so every delta carries its
standard error and a unit's importance is reported alongside it.

Baselines, so a label is judged against what is free:
  - ``mean``: a constant, the unit's mean over the fitting nodes.
  - ``category``: the unit's mean for each node's category set (the Biolink
    multi-hot the model reads). An explanation that says "this is a disease"
    should do no better than this; one that claims more should.
Baseline values are fitted on half the nodes (``fit_mask``) and applied to all.

Interventions happen at one layer at a time. With the clean pass's ``h`` and
``z`` cached, a change at layer k needs only the layers after it, so a
layer-3 replacement costs one rescoring and no message passing.

Paired evaluation: every intervention is scored on identical positives,
negatives, ranking candidates and tie-breaks, so differences between them are
not sampling noise. Ranks are sampled against ``num_candidates`` as in
``evaluate``, and are not comparable with published numbers.
"""

import argparse
import json
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cleangat.graph_data import GraphInputs, KnownTriples, MessageGraph, RelationPools, Triples
from cleangat.inference import DEFAULT_MAX_BLOCK_EDGES, full_forward
from cleangat.model import GATLinkPredictor
from cleangat.train import sample_negatives

DEFAULT_LOSS_TRIPLES = 20_000
DEFAULT_RANK_TRIPLES = 5_000
DEFAULT_NUM_NEGATIVES = 4
DEFAULT_NUM_CANDIDATES = 1_000
DEFAULT_WEAK_FRACTIONS = (0.5, 0.8, 0.9, 0.922, 0.95, 0.99)


# --------------------------------------------------------------------------- evaluation set


@dataclass(frozen=True)
class EvalSet:
    """Fixed edges every intervention is scored on.

    Loss part: validation positives and their corruptions, drawn the way
    training draws negatives; corruptions that are still true are dropped.

    Ranking part: for each ranking triple, ``candidates[t, 0]`` replaces the
    object and ``candidates[t, 1]`` the subject; column 0 is the true node.
    ``rival[t, side, c]`` is False for column 0 and for candidates that are
    known true triples or equal to the true node (filtered ranking).
    ``tiebreak`` fixes the random tie-breaking so it is identical across runs.
    """

    loss_src: np.ndarray
    loss_rel: np.ndarray
    loss_dst: np.ndarray
    loss_label: np.ndarray
    rank_src: np.ndarray
    rank_rel: np.ndarray
    rank_dst: np.ndarray
    candidates: np.ndarray  # int64 (T, 2, C)
    rival: np.ndarray  # bool (T, 2, C)
    tiebreak: np.ndarray  # float64 (T, 2)

    @property
    def num_candidates(self) -> int:
        return self.candidates.shape[2]


def build_eval_set(
    triples: Triples,
    pools: RelationPools,
    known: KnownTriples,
    seed: int,
    num_loss_triples: int = DEFAULT_LOSS_TRIPLES,
    num_rank_triples: int = DEFAULT_RANK_TRIPLES,
    num_negatives: int = DEFAULT_NUM_NEGATIVES,
    num_candidates: int = DEFAULT_NUM_CANDIDATES,
) -> EvalSet:
    rng = np.random.default_rng(seed)
    n_loss, n_rank = min(num_loss_triples, len(triples)), min(num_rank_triples, len(triples))
    positives = triples.take(rng.choice(len(triples), size=n_loss, replace=False))
    negatives, unusable = sample_negatives(positives, pools, known, num_negatives, rng)
    negatives = negatives.take(np.flatnonzero(~unusable))
    loss_label = np.concatenate([np.ones(len(positives)), np.zeros(len(negatives))]).astype(np.float32)

    ranked = triples.take(rng.choice(len(triples), size=n_rank, replace=False))
    candidates = np.empty((n_rank, 2, num_candidates), dtype=np.int64)
    rival = np.empty((n_rank, 2, num_candidates), dtype=bool)
    for side, (true_node, pool_side) in enumerate(((ranked.dst, 1), (ranked.src, 0))):
        rel_rep = np.repeat(ranked.rel, num_candidates - 1)
        drawn = pools.draw(rel_rep, np.full(len(rel_rep), pool_side), rng).reshape(n_rank, num_candidates - 1)
        nodes = np.concatenate([true_node[:, None], drawn], axis=1)
        rel_full = np.repeat(ranked.rel[:, None], num_candidates, axis=1)
        if side == 0:
            src_full, dst_full = np.repeat(ranked.src[:, None], num_candidates, axis=1), nodes
        else:
            src_full, dst_full = nodes, np.repeat(ranked.dst[:, None], num_candidates, axis=1)
        is_true = known.contains(src_full.ravel(), rel_full.ravel(), dst_full.ravel()).reshape(n_rank, num_candidates)
        is_true |= nodes == true_node[:, None]
        candidates[:, side] = nodes
        rival[:, side] = ~is_true
        rival[:, side, 0] = False
    return EvalSet(
        loss_src=np.concatenate([positives.src, negatives.src]),
        loss_rel=np.concatenate([positives.rel, negatives.rel]),
        loss_dst=np.concatenate([positives.dst, negatives.dst]),
        loss_label=loss_label,
        rank_src=ranked.src,
        rank_rel=ranked.rel,
        rank_dst=ranked.dst,
        candidates=candidates,
        rival=rival,
        tiebreak=rng.random((n_rank, 2)),
    )


@dataclass
class EvalResult:
    """Scores of one embedding matrix on an ``EvalSet``.

    ``example_loss`` and ``logits`` are per loss edge and ``reciprocal_rank``
    per ranking query (triple x side), kept so two results can be compared
    pairwise.
    """

    example_loss: np.ndarray
    logits: np.ndarray
    reciprocal_rank: np.ndarray
    rank_relation: np.ndarray
    loss_relation: np.ndarray

    @property
    def loss(self) -> float:
        return float(self.example_loss.mean())

    @property
    def mrr(self) -> float:
        return float(self.reciprocal_rank.mean())

    def per_relation_mrr(self) -> dict[int, float]:
        return {int(r): float(self.reciprocal_rank[self.rank_relation == r].mean()) for r in np.unique(self.rank_relation)}

    def per_relation_loss(self) -> dict[int, float]:
        return {int(r): float(self.example_loss[self.loss_relation == r].mean()) for r in np.unique(self.loss_relation)}

    def summary(self) -> dict:
        rr = self.reciprocal_rank
        return {
            "loss": self.loss,
            "mrr": self.mrr,
            "hits_at_1": float((rr >= 1.0).mean()),
            "hits_at_10": float((rr >= 0.1).mean()),
            "per_relation_mrr": {str(k): v for k, v in self.per_relation_mrr().items()},
            "per_relation_loss": {str(k): v for k, v in self.per_relation_loss().items()},
        }


@torch.no_grad()
def evaluate_embeddings(
    model: GATLinkPredictor, h: torch.Tensor, eval_set: EvalSet, batch_triples: int = 256
) -> EvalResult:
    """Loss and filtered ranks for final-layer embeddings ``h`` (all nodes)."""
    device = h.device
    src_part, dst_part = model.project_for_scoring(h, h)

    def scores(src: np.ndarray, rel: np.ndarray, dst: np.ndarray) -> torch.Tensor:
        s, r, d = (torch.as_tensor(a.ravel(), device=device) for a in (src, rel, dst))
        return model.score_projected(src_part[s], dst_part[d], r).view(src.shape)

    logits = torch.cat(
        [
            scores(eval_set.loss_src[i : i + 65_536], eval_set.loss_rel[i : i + 65_536], eval_set.loss_dst[i : i + 65_536])
            for i in range(0, len(eval_set.loss_src), 65_536)
        ]
    )
    label = torch.as_tensor(eval_set.loss_label, device=device)
    example_loss = F.binary_cross_entropy_with_logits(logits, label, reduction="none")

    num_triples, c = len(eval_set.rank_src), eval_set.num_candidates
    reciprocal = np.empty((num_triples, 2))
    for start in range(0, num_triples, batch_triples):
        stop = min(start + batch_triples, num_triples)
        rel = np.repeat(eval_set.rank_rel[start:stop, None], c, axis=1)
        for side in (0, 1):
            nodes = eval_set.candidates[start:stop, side]
            if side == 0:
                block = scores(np.repeat(eval_set.rank_src[start:stop, None], c, axis=1), rel, nodes)
            else:
                block = scores(nodes, rel, np.repeat(eval_set.rank_dst[start:stop, None], c, axis=1))
            rival = torch.as_tensor(eval_set.rival[start:stop, side], device=device)
            true_score = block[:, :1]
            greater = ((block > true_score) & rival).sum(dim=1).cpu().numpy()
            ties = ((block == true_score) & rival).sum(dim=1).cpu().numpy()
            rank = 1 + greater + np.floor(eval_set.tiebreak[start:stop, side] * (ties + 1))
            reciprocal[start:stop, side] = 1.0 / rank
    return EvalResult(
        example_loss=example_loss.cpu().numpy().astype(np.float64),
        logits=logits.cpu().numpy().astype(np.float64),
        reciprocal_rank=reciprocal.ravel(),
        rank_relation=np.repeat(eval_set.rank_rel, 2),
        loss_relation=eval_set.loss_rel,
    )


def edge_kl(reference: EvalResult, other: EvalResult) -> np.ndarray:
    """Per-edge Bernoulli KL from the reference's predicted probabilities to ``other``'s."""
    p = 1.0 / (1.0 + np.exp(-reference.logits))
    q = 1.0 / (1.0 + np.exp(-other.logits))
    eps = 1e-12
    return p * np.log((p + eps) / (q + eps)) + (1 - p) * np.log((1 - p + eps) / (1 - q + eps))


def paired(first: np.ndarray, second: np.ndarray) -> dict:
    """Mean of ``first - second`` over the same edges, with its standard error."""
    delta = first - second
    return {"delta": float(delta.mean()), "se": float(delta.std(ddof=1) / np.sqrt(len(delta)))}


def compare(reference: EvalResult, other: EvalResult) -> dict:
    """Paired change from ``reference`` to ``other``.

    ``loss_delta_se`` is the standard error of the mean per-edge loss change,
    so a delta within a few SE of zero is not an effect. ``kl`` is the mean
    Bernoulli KL from the reference's predicted probabilities: how much the
    model's outputs moved, whether or not they moved toward the truth.
    ``kl_se`` is its standard error over edges. KL is never negative, so the
    standard error says how well the mean is known, not whether it is zero.
    """
    delta = other.example_loss - reference.example_loss
    kl = edge_kl(reference, other)
    return {
        "loss_delta": float(delta.mean()),
        "loss_delta_se": float(delta.std(ddof=1) / np.sqrt(len(delta))),
        "mrr_delta": other.mrr - reference.mrr,
        "kl": float(kl.mean()),
        "kl_se": float(kl.std(ddof=1) / np.sqrt(len(kl))),
    }


def recovered(original: float, ablated: float, replaced: float) -> float:
    """Share of the ablation damage a replacement avoids; NaN when ablation does no damage.

    Works for any measure, whichever direction is better: loss, MRR, or KL
    from the original model (whose own KL is 0).
    """
    gap = ablated - original
    return float("nan") if gap == 0 else (ablated - replaced) / gap


def add_recoveries(reference: EvalResult, by_mode: dict[str, dict]) -> None:
    """Recovery of every mode against ``mean``, by loss, MRR and KL.

    The three can disagree, and that is informative. Replacing a whole layer
    of the plain model with category means recovers ~60% of the loss but
    almost none of the MRR: knowing node type fixes the calibration a constant
    destroys, while ranking type-matched candidates needs what it leaves out.
    KL is the most sensitive for single units, since it cannot cancel.
    """
    ablated = by_mode["mean"]
    for values in by_mode.values():
        values["recovered"] = recovered(reference.loss, ablated["loss"], values["loss"])
        values["recovered_mrr"] = recovered(reference.mrr, ablated["mrr"], values["mrr"])
        values["recovered_kl"] = recovered(0.0, ablated["kl"], values["kl"])


# --------------------------------------------------------------------------- clean states and interventions


@dataclass
class States:
    """The clean pass: ``h[k]`` for k = 0..L and ``z[k]`` for k = 1..L (``z[0]`` is None)."""

    h: list[torch.Tensor]
    z: list[torch.Tensor | None]

    @property
    def num_layers(self) -> int:
        return len(self.h) - 1


def compute_states(
    model: GATLinkPredictor,
    text: torch.Tensor,
    categories: torch.Tensor,
    graph: MessageGraph,
    device: torch.device,
    max_block_edges: int = DEFAULT_MAX_BLOCK_EDGES,
) -> States:
    recorded: list[torch.Tensor] = []
    full_forward(model, text, categories, graph, device, on_layer=lambda i, v: recorded.append(v), max_block_edges=max_block_edges)
    h, z = [recorded[0]], [None]
    for layer in range(1, len(recorded)):
        z.append(recorded[layer])
        h.append(model.update(h[-1], recorded[layer]))
    return States(h=h, z=z)


@torch.no_grad()
def embeddings_with(
    model: GATLinkPredictor,
    graph: MessageGraph,
    states: States,
    layer: int,
    z_new: torch.Tensor,
    device: torch.device,
    max_block_edges: int = DEFAULT_MAX_BLOCK_EDGES,
) -> torch.Tensor:
    """Final embeddings when layer ``layer`` (1-based) outputs ``z_new`` instead of its own ``z``."""
    if not 1 <= layer <= states.num_layers:
        raise ValueError(f"layer must be in 1..{states.num_layers}, got {layer}")
    return embeddings_from(model, graph, states, layer, model.update(states.h[layer - 1], z_new), device, max_block_edges)


@torch.no_grad()
def embeddings_from(
    model: GATLinkPredictor,
    graph: MessageGraph,
    states: States,
    layer: int,
    h: torch.Tensor,
    device: torch.device,
    max_block_edges: int = DEFAULT_MAX_BLOCK_EDGES,
) -> torch.Tensor:
    """Final embeddings when the hidden state after layer ``layer`` (1-based) is ``h``.

    For interventions that are not a change to ``z``, such as applying the
    layer's nonlinearity in another basis.
    """
    if not 1 <= layer <= states.num_layers:
        raise ValueError(f"layer must be in 1..{states.num_layers}, got {layer}")
    if layer == states.num_layers:
        return h
    return full_forward(model, None, None, graph, device, max_block_edges=max_block_edges, start_layer=layer, h=h)


# --------------------------------------------------------------------------- baseline replacements


def fit_mask(num_nodes: int, seed: int) -> np.ndarray:
    """Half the nodes, fixed by seed: replacement values are fitted here and applied everywhere."""
    return np.random.default_rng(seed).random(num_nodes) < 0.5


def category_groups(categories: np.ndarray) -> np.ndarray:
    """One group id per distinct category multi-hot row."""
    _, inverse = np.unique(categories, axis=0, return_inverse=True)
    return inverse.ravel().astype(np.int64)


def mean_values(z: torch.Tensor, fit: torch.Tensor) -> torch.Tensor:
    """(nodes, channels): every node gets the channel's mean over the fitting nodes."""
    return z[fit].mean(dim=0, keepdim=True).expand_as(z)


def group_mean_values(z: torch.Tensor, groups: torch.Tensor, fit: torch.Tensor) -> torch.Tensor:
    """(nodes, channels): each node gets its group's mean over the fitting nodes.

    A group with no fitting node has no estimate of its own; it gets the
    overall fitting mean, the same constant ``mean`` uses. That is the
    estimator, not a fallback for a failure: a category-only rule has nothing
    else to say about a category it was never shown.
    """
    num_groups = int(groups.max()) + 1
    sums = torch.zeros(num_groups, z.shape[1], dtype=z.dtype, device=z.device)
    sums.index_add_(0, groups[fit], z[fit])
    counts = torch.bincount(groups[fit], minlength=num_groups).to(z.dtype)
    overall = z[fit].mean(dim=0)
    means = torch.where(counts[:, None] > 0, sums / counts.clamp(min=1)[:, None], overall)
    return means[groups]


def column_quantile(x: torch.Tensor, q: float) -> torch.Tensor:
    """Per-column quantile by sorting (``torch.quantile`` refuses inputs this large)."""
    index = int(round(q * (x.shape[0] - 1)))
    return x.sort(dim=0).values[index]


def weak_ablated(z: torch.Tensor, fraction: float) -> torch.Tensor:
    """Each channel's weakest ``fraction`` of values set to the channel's median.

    "Weak" means closest to the median, which is where a unit says least.
    What is left is each channel's strongest ``1 - fraction`` on both poles.
    """
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"fraction must be in [0, 1), got {fraction}")
    median = column_quantile(z, 0.5)
    distance = (z - median).abs()
    threshold = column_quantile(distance, fraction)
    return torch.where(distance <= threshold, median, z)


Replacement = Callable[[torch.Tensor], torch.Tensor]


# --------------------------------------------------------------------------- sweeps


@dataclass
class Harness:
    """Everything an intervention needs, loaded once."""

    model: GATLinkPredictor
    graph: MessageGraph
    states: States
    eval_set: EvalSet
    reference: EvalResult
    device: torch.device
    max_block_edges: int = DEFAULT_MAX_BLOCK_EDGES

    def run(self, layer: int, z_new: torch.Tensor) -> EvalResult:
        h = embeddings_with(self.model, self.graph, self.states, layer, z_new, self.device, self.max_block_edges)
        return evaluate_embeddings(self.model, h, self.eval_set)


def unit_sweep(
    harness: Harness, units: Iterable[tuple[int, int]], replacements: dict[str, torch.Tensor | dict[int, torch.Tensor]],
    contrasts: Iterable[tuple[str, str]] = (),
) -> Iterable[dict]:
    """Replace one unit at a time; yields one record per unit with every mode.

    ``replacements[mode][layer]`` is a (nodes, channels) matrix of values for
    that layer, from which each unit takes its own column. ``mean`` must be
    among the modes: it is the ablation every other mode is read against.

    ``contrasts`` are pairs of modes ``(worse, better)``. For each, the record
    carries the paired per-edge difference in KL, ``worse - better``, with its
    standard error: positive, and several standard errors from zero, when
    ``better`` leaves the model closer to its original behaviour. Single units
    move the model so little that a recovery ratio alone cannot tell a good
    replacement from a lucky one; the paired difference can.
    """
    if "mean" not in replacements:
        raise ValueError("unit_sweep needs a 'mean' replacement: recovery is measured against it")
    contrasts = list(contrasts)
    for layer, channel in units:
        z = harness.states.z[layer]
        original = z[:, channel].clone()
        record: dict = {"layer": layer, "channel": channel, "modes": {}}
        kl = {}
        try:
            for mode, by_layer in replacements.items():
                z[:, channel] = by_layer[layer][:, channel]
                result = harness.run(layer, z)
                record["modes"][mode] = {**compare(harness.reference, result), "loss": result.loss, "mrr": result.mrr,
                                         "per_relation_mrr": {str(k): v for k, v in result.per_relation_mrr().items()}}
                kl[mode] = edge_kl(harness.reference, result)
        finally:
            z[:, channel] = original
        add_recoveries(harness.reference, record["modes"])
        if contrasts:
            record["contrasts"] = {f"{worse}-{better}": paired(kl[worse], kl[better]) for worse, better in contrasts}
        yield record


def layer_replacements(harness: Harness, layer: int, replacements: dict[str, torch.Tensor]) -> dict:
    """Replace every channel of one layer at once with each mode's values."""
    out = {}
    for mode, values in replacements.items():
        result = harness.run(layer, values)
        out[mode] = {**compare(harness.reference, result), **result.summary()}
    if "mean" in out:
        add_recoveries(harness.reference, out)
    return out


def weak_sweep(harness: Harness, layer: int, fractions: Iterable[float]) -> list[dict]:
    """Loss as each channel's weakest activations at one layer are flattened to its median."""
    rows = []
    for fraction in fractions:
        result = harness.run(layer, weak_ablated(harness.states.z[layer], fraction))
        rows.append({"fraction": fraction, "loss": result.loss, "mrr": result.mrr, **compare(harness.reference, result)})
    return rows


# --------------------------------------------------------------------------- command line


def build_harness(
    inputs: GraphInputs, checkpoint: Path, device: torch.device, seed: int, num_loss_triples: int, num_rank_triples: int,
    max_block_edges: int,
) -> tuple[Harness, dict[str, dict[int, torch.Tensor]], dict]:
    from cleangat.extract import load_model
    from cleangat.graph_data import build_message_graph

    graph = build_message_graph(inputs.triples["train"], inputs.num_nodes, inputs.num_relations)
    model, saved = load_model(checkpoint, device)
    pools = RelationPools.from_train(inputs.triples["train"], inputs.num_relations)
    known = KnownTriples.from_triples(list(inputs.triples.values()), inputs.num_nodes, inputs.num_relations)
    eval_set = build_eval_set(inputs.triples["valid"], pools, known, seed, num_loss_triples, num_rank_triples)
    text = torch.from_numpy(inputs.text).to(device)
    categories = torch.from_numpy(inputs.categories).to(device)
    states = compute_states(model, text, categories, graph, device, max_block_edges)
    reference = evaluate_embeddings(model, states.h[-1], eval_set)
    harness = Harness(model, graph, states, eval_set, reference, device, max_block_edges)

    fit = torch.as_tensor(fit_mask(inputs.num_nodes, seed), device=device)
    groups = torch.as_tensor(category_groups(inputs.categories), device=device)
    replacements = {
        "mean": {k: mean_values(states.z[k], fit) for k in range(1, states.num_layers + 1)},
        "category": {k: group_mean_values(states.z[k], groups, fit) for k in range(1, states.num_layers + 1)},
    }
    info = {
        "checkpoint": str(checkpoint),
        "epoch": saved.get("epoch"),
        "model_config": model.config.to_dict(),
        "seed": seed,
        "loss_edges": int(len(eval_set.loss_label)),
        "loss_positives": int(eval_set.loss_label.sum()),
        "rank_triples": int(len(eval_set.rank_src)),
        "num_candidates": eval_set.num_candidates,
        "effective_candidates": float(eval_set.rival.sum(axis=2).mean()),
        "category_groups": int(groups.max()) + 1,
        "reference": reference.summary(),
    }
    return harness, replacements, info


def parse_units(spec: list[str], num_layers: int, hidden: int) -> list[tuple[int, int]]:
    """``all``, ``L`` (a whole layer) or ``L:C`` (one unit)."""
    units: list[tuple[int, int]] = []
    for item in spec:
        if item == "all":
            units += [(layer, c) for layer in range(1, num_layers + 1) for c in range(hidden)]
        elif ":" in item:
            layer, channel = (int(x) for x in item.split(":"))
            units.append((layer, channel))
        else:
            units += [(int(item), c) for c in range(hidden)]
    for layer, channel in units:
        if not (1 <= layer <= num_layers and 0 <= channel < hidden):
            raise ValueError(f"No unit {layer}:{channel} in a {num_layers}-layer, {hidden}-channel model")
    return units


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--units", nargs="*", default=[], help="all, a layer number, or layer:channel")
    parser.add_argument("--whole-layers", action="store_true", help="replace each layer's channels all at once")
    parser.add_argument("--weak-fractions", type=float, nargs="*", default=[])
    parser.add_argument("--num-loss-triples", type=int, default=DEFAULT_LOSS_TRIPLES)
    parser.add_argument("--num-rank-triples", type=int, default=DEFAULT_RANK_TRIPLES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-block-edges", type=int, default=DEFAULT_MAX_BLOCK_EDGES)


def main(argv: list[str] | None = None) -> None:
    from cleangat.graph_data import load_inputs
    from cleangat.train import pick_device

    parser = argparse.ArgumentParser(description="Replace units with baselines and measure the loss")
    add_arguments(parser)
    args = parser.parse_args(argv)

    started = time.time()
    device = pick_device(args.device)
    inputs = load_inputs(args.inputs_dir)
    harness, replacements, info = build_harness(
        inputs, args.checkpoint, device, args.seed, args.num_loss_triples, args.num_rank_triples, args.max_block_edges
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "reference.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"reference loss {info['reference']['loss']:.4f} mrr {info['reference']['mrr']:.4f} "
          f"({time.time() - started:.0f}s)", flush=True)
    num_layers, hidden = harness.states.num_layers, harness.model.config.hidden

    if args.whole_layers:
        layers = {}
        for layer in range(1, num_layers + 1):
            layers[str(layer)] = layer_replacements(harness, layer, {m: v[layer] for m, v in replacements.items()})
            print(f"layer {layer}: " + ", ".join(f"{m} loss {r['loss']:.4f}" for m, r in layers[str(layer)].items()), flush=True)
        (args.output_dir / "layers.json").write_text(json.dumps(layers, indent=2) + "\n")

    if args.weak_fractions:
        weak = {str(layer): weak_sweep(harness, layer, args.weak_fractions) for layer in range(1, num_layers + 1)}
        (args.output_dir / "weak.json").write_text(json.dumps(weak, indent=2) + "\n")
        print("weak-activation sweep written", flush=True)

    units = parse_units(args.units, num_layers, hidden)
    if units:
        # One line per unit, appended as it finishes, so a restarted job skips what is done.
        path = args.output_dir / "units.jsonl"
        done = set()
        if path.exists():
            done = {(r["layer"], r["channel"]) for r in map(json.loads, path.read_text().splitlines())}
        todo = [u for u in units if u not in done]
        with open(path, "a") as handle:
            for i, record in enumerate(unit_sweep(harness, todo, replacements)):
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                if i % 16 == 0:
                    print(f"{i + 1}/{len(todo)} units ({time.time() - started:.0f}s)", flush=True)
    print(f"done in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
