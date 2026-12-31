"""Can DistMult's vectors be read one position at a time?

A DistMult score is ``sum over i of s[i] * r[i] * o[i]``: position i of the two
node vectors meets only position i of the relation's. So, unlike a GAT's
channels, positions are the model's own units, and every score splits exactly
into one contribution per position. This module measures whether the trained
model uses them one at a time and whether they line up with anything outside
the model. ``cleangat.node_concepts`` asks what they line up with.

**Units.** A set of units is an orthonormal basis: its rows are directions in
the space of node vectors. The native positions are the identity. A random
rotation of them is the control for "a direction like any other"; the
principal directions are the other natural choice.

**Scale.** Multiplying position i of every node by a and dividing position i of
every relation by a squared changes no score, and neither does flipping the
sign of position i of every node. ``normalise`` fixes the scale by giving every
position a root mean square of 1 over nodes and moving the rest into the
relation weights. The sign stays arbitrary, so both ends of a position are
treated alike. A relation's weight keeps its sign, which no rescaling changes.

**One score in any basis.** With q the query node's vector, w the relation's
and x the answer's, the score is ``q' diag(w) x``. For an orthonormal basis U it
is also ``sum over j of (Uq)[j] * (U(w*x))[j]``, exactly. In the native basis
the terms are DistMult's own per-position contributions; in another basis they
are what each part of the query node's vector contributes to the *same* score.
That makes a random basis a fair control for how concentrated the
contributions are: nothing about the model's predictions changes, only the
axes they are split over. The same split works for a sparse autoencoder's
features, where a node's vector is a sum of directions with an amount of each.

**A rotated model** is different: node vectors rotated, relation weights left as
they were. That changes the scores, and how much is what the model stands to
lose if its axes are not the ones it was trained with.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cleangat.replace import EvalSet, evaluate_embeddings

KEEP = (1, 2, 4, 8, 16, 32, 64, 128, 192, 256)


# --------------------------------------------------------------------------- vectors


def load_vectors(checkpoint: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """A DistMult checkpoint's node vectors (N, D) and relation weights (R, D). Given a run's folder, those of its best epoch by validation."""
    from cleangat.evaluate import best_checkpoint

    checkpoint = best_checkpoint(checkpoint) if checkpoint.is_dir() else checkpoint
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved.get("kind") != "kge" or saved["model_config"]["model"] != "distmult":
        raise ValueError(f"{checkpoint} is not a DistMult checkpoint")
    return saved["model_state"]["node_emb.weight"].float(), saved["model_state"]["rel_emb.weight"].float()


def untrained_vectors(num_nodes: int, num_relations: int, dim: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The vectors ``kge.train_kge`` starts from with this seed."""
    from cleangat.kge import build_kge

    torch.manual_seed(seed)
    model = build_kge("distmult", num_nodes, num_relations, dim, margin=9.0)
    return model.node_emb.weight.detach().clone(), model.rel_emb.weight.detach().clone()


def normalise(nodes: torch.Tensor, relations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The same model with every position's root mean square over nodes equal to 1. No score changes."""
    scale = nodes.square().mean(dim=0).sqrt()
    if (scale == 0).any():
        raise ValueError(f"{int((scale == 0).sum())} positions are zero at every node")
    return nodes / scale, relations * scale.square()


@dataclass(frozen=True)
class Product:
    """DistMult's score in the form ``replace.evaluate_embeddings`` calls."""

    weights: torch.Tensor

    def project_for_scoring(self, src: torch.Tensor, dst: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return src, dst

    def score_projected(self, src: torch.Tensor, dst: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
        return (src * self.weights[rel] * dst).sum(dim=-1)


def score_vectors(nodes: torch.Tensor, weights: torch.Tensor, eval_set: EvalSet):
    """Loss and ranks of DistMult with these vectors on the fixed edges."""
    return evaluate_embeddings(Product(weights), nodes, eval_set)


def weight_parts(weights: torch.Tensor) -> dict[str, torch.Tensor]:
    """Relation weights with only their signs left, every size being the relation's average, and with only their sizes left, every sign being plus."""
    return {"signs": torch.sign(weights) * weights.abs().mean(dim=1, keepdim=True), "sizes": weights.abs()}


def block_rotation(size: int, block: int, order: np.ndarray, generator: torch.Generator) -> torch.Tensor:
    """A rotation that mixes positions only within blocks of ``block``, taken in ``order``. A last block may be smaller."""
    from cleangat.rotate import random_rotation

    out = torch.zeros(size, size)
    for start in range(0, size, block):
        members = torch.as_tensor(order[start:start + block].copy())
        out[members[:, None], members[None, :]] = random_rotation(len(members), generator, torch.float32)
    return out


def similar_order(weights: np.ndarray) -> np.ndarray:
    """Positions ordered so that ones the relations weight alike sit next to each other: the leaves of a clustering of the columns by correlation."""
    from scipy.cluster.hierarchy import leaves_list, linkage

    return leaves_list(linkage(weights.T, method="average", metric="correlation"))


# --------------------------------------------------------------------------- queries: the per-unit view of ranking


def queries(eval_set: EvalSet, batch: int):
    """The ranking queries in batches: fixed node, relation, candidates (true node first), rivals and tie-breaks, object side then subject side."""
    for side, fixed in ((0, eval_set.rank_src), (1, eval_set.rank_dst)):
        for start in range(0, len(fixed), batch):
            stop = start + batch
            yield (torch.as_tensor(fixed[start:stop]), torch.as_tensor(eval_set.rank_rel[start:stop]), torch.as_tensor(eval_set.candidates[start:stop, side]),
                   torch.as_tensor(eval_set.rival[start:stop, side]), torch.as_tensor(eval_set.tiebreak[start:stop, side]))


def reciprocal_rank(scores: torch.Tensor, rival: torch.Tensor, tiebreak: torch.Tensor) -> torch.Tensor:
    """Per query and variant, for scores (queries, candidates, variants) with the true node first; as ``evaluate_embeddings`` ranks."""
    true = scores[:, :1]
    greater = ((scores > true) & rival[:, :, None]).sum(dim=1)
    ties = ((scores == true) & rival[:, :, None]).sum(dim=1)
    return 1.0 / (1 + greater + torch.floor(tiebreak[:, None] * (ties + 1)))


@torch.no_grad()
def margins(nodes: torch.Tensor, weights: torch.Tensor, directions: torch.Tensor, eval_set: EvalSet, amounts=None, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Per ranking query, its relation and what each unit of the query node's vector adds to the margin: (queries, units).

    The margin is the true answer's score minus the mean score of the rivals.
    A unit is a row of ``directions`` and ``amounts`` says how much of each
    unit a node has, (nodes, units) and possibly sparse. By default that is
    the node's coordinate along the direction, and then, if the directions
    are an orthonormal basis, a row adds up to the query's margin.
    """
    relation, out = [], []
    for fixed, rel, candidates, rival, _ in queries(eval_set, batch):
        x = nodes[candidates]
        counts = rival.sum(dim=1, keepdim=True).clamp(min=1)
        gap = x[:, 0] - (x * rival[:, :, None]).sum(dim=1) / counts
        out.append(amount_of(nodes, directions, amounts, fixed) * ((weights[rel] * gap) @ directions.T))
        relation.append(rel)
    return torch.cat(relation).numpy(), torch.cat(out).numpy()


def amount_of(nodes: torch.Tensor, directions: torch.Tensor, amounts, chosen: torch.Tensor) -> torch.Tensor:
    """(chosen, units): how much of each unit the chosen nodes have. See ``margins``."""
    if amounts is None:
        return nodes[chosen] @ directions.T
    return torch.as_tensor(amounts[chosen.numpy()].toarray())


@torch.no_grad()
def unit_pass(nodes: torch.Tensor, weights: torch.Tensor, axes: torch.Tensor, eval_set: EvalSet, keep: tuple[int, ...] = KEEP, orders: dict[str, torch.Tensor] | None = None,
              batch: int = 32) -> dict:
    """The ranks when units of ``axes`` (units, D), an orthonormal basis, are taken away or are all that is left.

    ``removed`` (units,): the mean reciprocal rank with that one unit taken
    out of every node vector. ``kept`` maps an ordering to (queries,
    len(keep)) reciprocal ranks when the score keeps only the first k units of
    the ordering. ``query`` orders each query's units by the size of the
    query's own entry, relation weight included, which needs no knowledge of
    the answer; ``orders`` adds orderings given per relation, (relations, units).
    """
    units, orders = axes.shape[0], orders or {}
    own = (axes.square() @ weights.T).T  # (relations, units): u' diag(w) u
    removed, reciprocal, relation, kept = torch.zeros(units, dtype=torch.float64), [], [], {name: [] for name in ("query", *orders)}
    ks = torch.as_tensor([k for k in keep if k <= units]) - 1
    for fixed, rel, candidates, rival, tiebreak in queries(eval_set, batch):
        q, w, x = nodes[fixed], weights[rel], nodes[candidates]
        query = (q * w) @ axes.T
        along = x @ axes.T
        parts = query[:, None, :] * along
        total = parts.sum(dim=2, keepdim=True)
        reciprocal.append(reciprocal_rank(total, rival, tiebreak)[:, 0])
        q_along = (q @ axes.T)[:, None, :]
        without = total - q_along * ((x * w[:, None, :]) @ axes.T) - parts + q_along * along * own[rel][:, None, :]
        removed += reciprocal_rank(without, rival, tiebreak).sum(dim=0)
        for name in kept:
            order = torch.argsort(-query.abs(), dim=1) if name == "query" else orders[name][rel]
            running = torch.gather(parts, 2, order[:, None, :].expand_as(parts)).cumsum(dim=2)
            kept[name].append(reciprocal_rank(running[:, :, ks], rival, tiebreak))
        relation.append(rel)
    reciprocal = torch.cat(reciprocal).numpy()
    return {"relation": torch.cat(relation).numpy(), "reciprocal": reciprocal, "removed": (removed / len(reciprocal)).numpy(),
            "kept": {name: torch.cat(rows).numpy() for name, rows in kept.items()}, "keep": (ks + 1).tolist()}


@torch.no_grad()
def loss_changes(nodes: torch.Tensor, weights: torch.Tensor, directions: torch.Tensor, eval_set: EvalSet, amounts=None, batch: int = 8192) -> np.ndarray:
    """Each unit taken out of every node vector on its own: the change in loss on every loss edge, (units, edges).

    The measurement ``relations.single_units`` makes on a GAT's last layer.
    Units are given as for ``margins``.
    """
    own = (directions.square() @ weights.T).T
    label = torch.as_tensor(eval_set.loss_label)
    out = []
    for start in range(0, len(label), batch):
        src, rel, dst = (torch.as_tensor(a[start:start + batch]) for a in (eval_set.loss_src, eval_set.loss_rel, eval_set.loss_dst))
        s, w, o = nodes[src], weights[rel], nodes[dst]
        of_s, of_o = (amount_of(nodes, directions, amounts, end) for end in (src, dst))
        total = (s * w * o).sum(dim=1, keepdim=True)
        without = total - of_s * ((w * o) @ directions.T) - of_o * ((w * s) @ directions.T) + of_s * of_o * own[rel]
        target = label[start:start + batch, None]
        before = F.binary_cross_entropy_with_logits(total, target, reduction="none")
        out.append(F.binary_cross_entropy_with_logits(without, target.expand_as(without), reduction="none") - before)
    return torch.cat(out).T.numpy()


def relation_order(relation: np.ndarray, margin: np.ndarray, num_relations: int) -> torch.Tensor:
    """(relations, units): each relation's units by their mean contribution to its margins, largest first.

    A relation with no query gets the order over all queries.
    """
    order = np.tile(np.argsort(-margin.mean(axis=0), kind="stable"), (num_relations, 1))
    for r in np.unique(relation):
        order[r] = np.argsort(-margin[relation == r].mean(axis=0), kind="stable")
    return torch.as_tensor(order)


def concentration(relation: np.ndarray, margin: np.ndarray, minimum: int = 60) -> dict:
    """How many units a prediction and a relation rest on.

    ``per_prediction``: the effective number of units in each query's margin,
    (sum of sizes)^2 / sum of squared sizes. ``largest`` is the share of those
    sizes in the largest unit. ``per_relation``: the same for the mean margin
    of each relation with at least ``minimum`` queries.
    """
    from cleangat.relations import effective_count

    size = np.abs(margin).astype(np.float64)
    size = size[size.sum(axis=1) > 0]
    values, counts = np.unique(relation, return_counts=True)
    kept = values[counts >= minimum]
    means = np.stack([margin[relation == r].astype(np.float64).mean(axis=0) for r in kept])
    return {"per_prediction": effective_count(size), "largest": size.max(axis=1) / size.sum(axis=1), "relations": kept, "relation_margin": means,
            "per_relation": effective_count(np.abs(means))}


# --------------------------------------------------------------------------- two runs


def standardised(values: np.ndarray) -> np.ndarray:
    centred = values - values.mean(axis=0, dtype=np.float64).astype(np.float32)
    return centred / centred.std(axis=0, dtype=np.float64).astype(np.float32)


def correlations(first, second) -> np.ndarray:
    """(first's units, second's units): the correlation over nodes of every pair of columns. Both dense or both sparse; a constant column correlates 0."""
    from scipy import sparse

    if sparse.issparse(first) != sparse.issparse(second):
        raise ValueError("Both runs' units must be dense, or both sparse")
    if not sparse.issparse(first):
        a, b = standardised(first), standardised(second)
        return (a.T @ b).astype(np.float64) / len(a)
    a, b = first.astype(np.float64), second.astype(np.float64)
    means = [np.asarray(m.mean(axis=0)).ravel() for m in (a, b)]
    spreads = [np.sqrt(np.asarray(m.multiply(m).mean(axis=0)).ravel() - mean**2) for m, mean in zip((a, b), means)]
    covariance = np.asarray((a.T @ b).todense()) / a.shape[0] - np.outer(*means)
    return covariance / np.maximum(np.outer(*spreads), 1e-30) * np.outer(spreads[0] > 0, spreads[1] > 0)


def matching(first, second) -> dict:
    """Pair the units (columns, over the same nodes) of two runs one to one by the size of their correlation.

    ``matched`` is each first-run unit's |correlation| with its partner and
    ``partner`` the partner's index. ``best`` is its largest |correlation|
    with any unit of the second run, partner or not.
    """
    from scipy.optimize import linear_sum_assignment

    size = np.abs(correlations(first, second))
    rows, partner = linear_sum_assignment(-size)
    matched, partners = np.zeros(len(size)), np.full(len(size), -1)
    matched[rows], partners[rows] = size[rows, partner], partner
    return {"matched": matched, "partner": partners, "best": size.max(axis=1)}


def predicted_by(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The share of each first-run unit's variation over nodes that all the second run's units predict together, linearly."""
    between = correlations(first, second)
    return np.einsum("ij,ji->i", between, np.linalg.lstsq(correlations(second, second), between.T, rcond=1e-10)[0])


def profile_agreement(first: np.ndarray, second: np.ndarray, partner: np.ndarray) -> np.ndarray:
    """For each pair of matched positions, the correlation of their weights over relations (rows). Node values played no part in it."""
    return np.array([np.corrcoef(first[:, i], second[:, j])[0, 1] for i, j in enumerate(partner)])
