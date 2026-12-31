"""TracIn for DistMult: which training examples, true and false, pushed a prediction up or down.

TracIn (Pruthi et al. 2020, arXiv 2002.08484) credits a training example,
each time a step uses it, with the change that step makes to a prediction:
minus the step size times the dot product of the two gradients. DistMult's
score of an edge ``(s, r, o)`` is ``sum(s * r * o)``, so its gradient is
``r * o`` at the head's vector, ``s * o`` at the relation's and ``s * r`` at
the tail's, and zero everywhere else. Only examples that share a node or the
relation with the predicted edge can earn credit.

What is measured here, and how it differs from the paper:

  - **The prediction is the score, not the loss.** The credits of a target
    edge add up to its score at the end of training minus its score at the
    start. The influence on the loss is this times ``p' - y'``.
  - **Every step is used, not saved checkpoints.** Credit is worked out inside
    the training loop from the very examples of the batch, false ones
    included. That is the sum over steps that TracIn's checkpoints stand in
    for, so nothing about the false edges needs recording.
  - **The step is Adam's.** The models are trained with sparse Adam, which
    divides each coordinate of the gradient by the root of its running mean
    square. The credit uses the same division, with the value the step used:
    ``rate / (sqrt(v) + eps)`` per coordinate in place of ``rate``. Adam also
    spreads each gradient over the following steps (momentum); here all of it
    is credited to the step it was drawn in. ``completeness`` reports how far
    the credits then are from the real change in score. With plain SGD there
    is nothing to approximate but the curvature of one step.

Kinds of example, for a target ``(S, r, O)`` (``KINDS``). *Close* means that
two nodes' training neighbourhoods overlap by at least 0.5, or that one is the
other's clone:

  - ``true_close``   ``x r O`` or ``S r x`` in training, ``x`` close to the node it stands in for
  - ``true_far``     the same, ``x`` not close
  - ``true_end``     other true edges at S or O; which end is told by the vector the credit went through
  - ``true_rel``     true edges that share the relation only
  - ``false_self``   the target itself, drawn as false
  - ``false_close``  ``x r O`` or ``S r x`` drawn as false, ``x`` close to the node it replaces: a near-duplicate's version of the target
  - ``false_far``    the same, ``x`` not close
  - ``false_end``, ``false_rel``   as for the true ones

Each is also split by whether the example touches an added node (a clone), and
by the vector it acted through: head, relation or tail. An example that shares
one end and the relation the other way round (``x r S``) acts through both
vectors and its two parts are filed under ``end`` and ``rel``.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from cleangat.graph_data import KnownTriples, RelationPools, Triples, without_nodes, load_inputs
from cleangat.kge import KGEConfig, add_arguments, train_kge
from cleangat.similarity import incidence, overlaps, pack

KINDS = ("true_close", "true_far", "true_end", "true_rel", "false_self", "false_close", "false_far", "false_end", "false_rel")
SLOTS = ("head", "relation", "tail")
CLOSE = 0.5
TRUE_CLOSE, TRUE_FAR, TRUE_END, TRUE_REL, FALSE_SELF, FALSE_CLOSE, FALSE_FAR, FALSE_END, FALSE_REL = range(len(KINDS))


def score_gradients(node: torch.Tensor, rel: torch.Tensor, s: torch.Tensor, r: torch.Tensor, o: torch.Tensor) -> torch.Tensor:
    """The gradient of each edge's score at its head's, relation's and tail's vectors: (edges, 3, dim)."""
    h, q, t = node[s], rel[r], node[o]
    return torch.stack([q * t, h * t, h * q], dim=1)


def close_keys(train: Triples, nodes: np.ndarray, num_nodes: int, extra_pairs: np.ndarray | None = None, threshold: float = CLOSE) -> np.ndarray:
    """Sorted keys ``node * num_nodes + other`` of every node close to one of ``nodes``; ``extra_pairs`` are close whatever their overlap."""
    a, _ = incidence(train, num_nodes)
    a_t = a.T.tocsr()
    degree = np.diff(a.indptr)
    nodes = np.unique(nodes)
    work = np.asarray(a[nodes] @ np.diff(a_t.indptr).astype(np.float64)).ravel()
    keys = []
    for start, stop in pack(work, 3e7):
        row, other, _ = overlaps(a, a_t, degree, nodes[start:stop], threshold)
        keys.append(nodes[start:stop][row] * num_nodes + other)
    if extra_pairs is not None:
        both = np.concatenate([extra_pairs, extra_pairs[:, ::-1]]).astype(np.int64)
        both = both[np.isin(both[:, 0], nodes)]
        keys.append(both[:, 0] * num_nodes + both[:, 1])
    return np.unique(np.concatenate(keys))


def contains(keys: torch.Tensor, wanted: torch.Tensor) -> torch.Tensor:
    if not len(keys):
        return torch.zeros(len(wanted), dtype=torch.bool)
    return keys[torch.searchsorted(keys, wanted).clamp(max=len(keys) - 1)] == wanted


def join(keys: torch.Tensor, order: torch.Tensor, wanted: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Every (position in ``wanted``, target) whose keys are equal; ``keys`` are the targets' sorted keys and ``order`` the targets."""
    low, high = torch.searchsorted(keys, wanted), torch.searchsorted(keys, wanted, right=True)
    count = high - low
    left = torch.repeat_interleave(torch.arange(len(wanted)), count)
    first = torch.repeat_interleave(count.cumsum(0) - count, count)
    return left, order[torch.repeat_interleave(low, count) + torch.arange(len(left)) - first]


@dataclass
class Settings:
    """What ``Trace`` needs besides the model: see its arguments."""

    targets: Triples
    close: np.ndarray
    num_original: int
    every: int = 5
    edges_of: int = 0


class Trace:
    """Adds up credit during training. ``cleangat.kge.train_epoch`` calls it around every step.

    ``targets`` are the edges to explain and ``close`` the ``close_keys`` of
    their ends. Nodes from ``num_original`` on are clones. The running sums are
    kept every ``every`` epochs. For the first ``edges_of`` targets the credit
    of each single true edge at the target's head or tail is kept too.
    """

    def __init__(self, model: torch.nn.Module, optimizer: list[torch.optim.Optimizer], train: Triples, settings: Settings):
        self.node, self.rel = model.node_emb.weight, model.rel_emb.weight
        self.optimizer, self.settings, self.num_nodes = optimizer[0], settings, len(self.node)
        self.s, self.r, self.o = (torch.as_tensor(getattr(settings.targets, name)) for name in ("src", "rel", "dst"))
        self.close = torch.as_tensor(settings.close)
        self.nodes, ends = torch.unique(torch.cat([self.s, self.o]), return_inverse=True)
        self.u_s, self.u_o = ends[: len(self.s)], ends[len(self.s) :]
        self.place = torch.full((self.num_nodes,), -1)
        self.place[self.nodes] = torch.arange(len(self.nodes))
        self.head_keys, self.head_order = torch.sort(self.r * self.num_nodes + self.s)
        self.tail_keys, self.tail_order = torch.sort(self.r * self.num_nodes + self.o)
        self.credit = torch.zeros(len(self.s), len(KINDS), 2, 3, dtype=torch.float64)
        self.start = self.scores()
        self.kept = {"epoch": [], "credit": [], "score": []}
        if settings.edges_of:
            self._index_edges(train, settings.edges_of)

    def scores(self) -> torch.Tensor:
        with torch.no_grad():
            return (self.node[self.s] * self.rel[self.r] * self.node[self.o]).sum(dim=1)

    def _index_edges(self, train: Triples, count: int) -> None:
        """A place for every (target, end of a true edge at the target's head or tail).

        ``rank`` numbers a node's edge ends; a target's block starts at ``block[target, 0]`` for its head's and ``block[target, 1]`` for its tail's.
        """
        owner = np.concatenate([train.src, train.dst])
        order = np.argsort(owner, kind="stable")
        degree = np.bincount(owner, minlength=self.num_nodes)
        first = np.cumsum(degree) - degree
        rank = np.empty(len(owner), dtype=np.int64)
        rank[order] = np.arange(len(owner)) - first[owner[order]]
        s, o = self.s[:count].numpy(), self.o[:count].numpy()
        sizes = np.stack([degree[s], degree[o]], axis=1)
        block = (np.cumsum(sizes.ravel()) - sizes.ravel()).reshape(-1, 2)
        self.rank, self.block = torch.as_tensor(rank), torch.as_tensor(block)
        self.edge_credit = torch.zeros(int(sizes.sum()), dtype=torch.float64)
        self.edge_owner = {"order": order, "first": first, "degree": degree, "block": block}
        self.by_end = [torch.sort(ends) for ends in (self.s[:count], self.o[:count])]
        self.num_train = len(train)

    def before_step(self, src: torch.Tensor, rel: torch.Tensor, dst: torch.Tensor, label: torch.Tensor, logits: torch.Tensor, positions: np.ndarray) -> None:
        """Work out each example's gradient while the vectors are still those the loss was taken at. ``positions`` are the true examples' in ``train``."""
        with torch.no_grad():
            pull = ((torch.sigmoid(logits) - label) / len(label))[:, None]
            self.gradient = score_gradients(self.node, self.rel, self.s, self.r, self.o)
            parts = score_gradients(self.node, self.rel, src, rel, dst) * pull[:, :, None]
            false = label == 0
            added = (src >= self.settings.num_original) | (dst >= self.settings.num_original)
            group = false.long() * 2 + added.long()
            dim = parts.shape[2]
            at_node = torch.zeros(len(self.nodes) * 4, dim)
            for ends, slot in ((src, 0), (dst, 2)):
                here = self.place[ends]
                at_node.index_add_(0, (here * 4 + group)[here >= 0], parts[here >= 0, slot])
            at_rel = torch.zeros(len(self.rel) * 4, dim).index_add_(0, rel * 4 + group, parts[:, 1])
            self.at_node, self.at_rel = at_node.view(-1, 4, dim), at_rel.view(-1, 4, dim)

            # examples that share the relation and an end with a target
            e1, v1 = join(self.head_keys, self.head_order, rel * self.num_nodes + src)
            e2, v2 = join(self.tail_keys, self.tail_order, rel * self.num_nodes + dst)
            again = src[e2] == self.s[v2]  # shares the head too, so it was found already
            e, v = torch.cat([e1, e2[~again]]), torch.cat([v1, v2[~again]])
            same_head, same_tail = src[e] == self.s[v], dst[e] == self.o[v]
            replaced = torch.where(same_head, self.o[v], self.s[v])
            stand_in = torch.where(same_head, dst[e], src[e])
            is_close = contains(self.close, replaced * self.num_nodes + stand_in)
            kind = torch.where(false[e], torch.where(is_close, FALSE_CLOSE, FALSE_FAR), torch.where(is_close, TRUE_CLOSE, TRUE_FAR))
            kind[same_head & same_tail & false[e]] = FALSE_SELF
            self.pairs = (e, v, kind, group[e])
            self.batch = (src, rel, dst, parts)
            if self.settings.edges_of:
                self.positions = torch.as_tensor(positions)

    def step_scale(self, parameter: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        """What the step multiplied each coordinate of the gradient by, momentum aside."""
        group = self.optimizer.param_groups[0]
        if isinstance(self.optimizer, torch.optim.SGD):
            return torch.full((len(rows), 1), group["lr"])
        state = self.optimizer.state[parameter]
        return group["lr"] * (1 - group["betas"][1] ** state["step"]) ** 0.5 / (state["exp_avg_sq"][rows].sqrt() + group["eps"])

    def at_slots(self, e: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """The credit example ``e`` earns at the head, relation and tail vectors of target ``v``: (pairs, 3)."""
        src, rel, dst, parts = self.batch
        out = torch.zeros(len(e), 3)
        for slot, node in ((0, self.s[v]), (2, self.o[v])):
            for end, end_slot in ((src[e], 0), (dst[e], 2)):
                hit = torch.nonzero(end == node).squeeze(1)
                out[hit, slot] += (self.weight[v[hit], slot] * parts[e[hit], end_slot]).sum(dim=1)
        hit = torch.nonzero(rel[e] == self.r[v]).squeeze(1)
        out[hit, 1] = (self.weight[v[hit], 1] * parts[e[hit], 1]).sum(dim=1)
        return out

    def after_step(self) -> None:
        with torch.no_grad():
            # minus the gradient of the score, scaled as the step scaled the gradient of the loss
            node_scale = self.step_scale(self.node, self.nodes)
            self.weight = -self.gradient * torch.stack([node_scale[self.u_s], self.step_scale(self.rel, self.r).expand(-1, node_scale.shape[1]), node_scale[self.u_o]], dim=1)
            # everything that touched each vector, then less the pairs that have a kind of their own
            rest = torch.stack([
                torch.einsum("vd,vgd->vg", self.weight[:, 0], self.at_node[self.u_s]),
                torch.einsum("vd,vgd->vg", self.weight[:, 1], self.at_rel[self.r]),
                torch.einsum("vd,vgd->vg", self.weight[:, 2], self.at_node[self.u_o]),
            ], dim=2).double()
            e, v, kind, group = self.pairs
            paired = self.at_slots(e, v).double()
            rest.view(-1, 3).index_add_(0, v * 4 + group, -paired)
            self.credit.view(-1, 3).index_add_(0, (v * len(KINDS) + kind) * 2 + group % 2, paired)
            for label, end, relation in ((0, TRUE_END, TRUE_REL), (1, FALSE_END, FALSE_REL)):
                self.credit[:, end, :, 0] += rest[:, 2 * label : 2 * label + 2, 0]
                self.credit[:, end, :, 2] += rest[:, 2 * label : 2 * label + 2, 2]
                self.credit[:, relation, :, 1] += rest[:, 2 * label : 2 * label + 2, 1]
            if self.settings.edges_of:
                self._credit_edges()

    def _credit_edges(self) -> None:
        src, _, dst, _ = self.batch
        count = len(self.positions)
        for target_end, (keys, order) in enumerate(self.by_end):
            for edge_end, ends in enumerate((src[:count], dst[:count])):
                e, v = join(keys, order, ends)
                self.edge_credit.index_add_(0, self.block[v, target_end] + self.rank[self.positions[e] + edge_end * self.num_train], self.at_slots(e, v).sum(dim=1).double())

    def end_epoch(self, epoch: int) -> None:
        if epoch % self.settings.every == 0 or epoch == 1:
            self.kept["epoch"].append(epoch)
            self.kept["credit"].append(self.credit.float().numpy().copy())
            self.kept["score"].append(self.scores().numpy().copy())

    def result(self) -> dict[str, np.ndarray]:
        """The running sums (epochs kept, targets, kinds, original or clone, vector), and the scores they should add up to."""
        targets = self.settings.targets
        out = {"src": targets.src, "rel": targets.rel, "dst": targets.dst, "start_score": self.start.numpy(), **{k: np.stack(v) if k != "epoch" else np.array(v) for k, v in self.kept.items()}}
        if self.settings.edges_of:
            out |= self.single_edges()
        return out

    def single_edges(self) -> dict[str, np.ndarray]:
        """The credit of each true edge at a target's ends: the target, the edge's position in the training edges, which end of the target, the credit.

        An edge that joins the target's own two ends is listed at both; its whole credit is given each time.
        """
        own, parts = self.edge_owner, []
        for v in range(self.settings.edges_of):
            for end, node in enumerate((int(self.s[v]), int(self.o[v]))):
                held = own["order"][own["first"][node] : own["first"][node] + own["degree"][node]] % self.num_train
                at = own["block"][v, end]
                parts.append((np.full(len(held), v), held, np.full(len(held), end), self.edge_credit[at : at + len(held)].numpy()))
        names = ("edge_target", "edge_position", "edge_end", "edge_credit")
        dtypes = (np.int32, np.int64, np.int8, np.float32)
        return {name: np.concatenate([p[i] for p in parts]).astype(dtype) for i, (name, dtype) in enumerate(zip(names, dtypes))}


def completeness(result: dict[str, np.ndarray]) -> dict:
    """How closely the credits add up to the real change in each target's score, at the last epoch kept."""
    summed = result["credit"][-1].sum(axis=(1, 2, 3), dtype=np.float64)
    real = result["score"][-1].astype(np.float64) - result["start_score"]
    return {"correlation": float(np.corrcoef(summed, real)[0, 1]), "slope": float((summed * real).sum() / (real * real).sum()),
            "mean_absolute_error": float(np.abs(summed - real).mean()), "mean_absolute_change": float(np.abs(real).mean())}


def pick_targets(held_out: Triples, pools: RelationPools, known: KnownTriples, count: int, rivals: int, seed: int) -> tuple[Triples, np.ndarray]:
    """``count`` held-out edges at random, then ``rivals`` wrong answers for each at each end; also the edge each target belongs to.

    Wrong answers are drawn as the evaluation draws them: from the relation's
    own heads or tails, and never an edge of any split.
    """
    rng = np.random.default_rng(seed)
    edges = held_out.take(np.sort(rng.choice(len(held_out), size=min(count, len(held_out)), replace=False)))
    owner = np.repeat(np.arange(len(edges)), 2 * rivals)
    base = edges.take(owner)
    side = np.tile(np.repeat([0, 1], rivals), len(edges))
    src, dst = base.src.copy(), base.dst.copy()
    todo = np.arange(len(owner))
    for _ in range(1000):
        drawn = pools.draw(base.rel[todo], side[todo], rng)
        src[todo] = np.where(side[todo] == 0, drawn, base.src[todo])
        dst[todo] = np.where(side[todo] == 1, drawn, base.dst[todo])
        todo = todo[known.contains(src[todo], base.rel[todo], dst[todo])]
        if not len(todo):
            break
    # a question with no wrong answer to draw is dropped with its edge's other rivals kept
    usable = np.ones(len(owner), dtype=bool)
    usable[todo] = False
    rows = np.flatnonzero(usable)
    return (Triples(np.concatenate([edges.src, src[rows]]), np.concatenate([edges.rel, base.rel[rows]]), np.concatenate([edges.dst, dst[rows]])),
            np.concatenate([np.arange(len(edges)), owner[rows]]))


def run(config: KGEConfig, count: int, rivals: int, every: int, single_edges: bool, target_seed: int = 0) -> dict:
    """Train DistMult as ``cleangat.kge`` does, tracing a sample of validation edges; writes ``trace.npz`` beside the run."""
    if config.model != "distmult":
        raise ValueError("The trace is written for DistMult")
    inputs = load_inputs(config.inputs_dir)
    known = KnownTriples.from_triples(list(inputs.triples.values()), inputs.num_nodes, inputs.num_relations)
    validated = without_nodes(inputs, config.eval_exclude_nodes).triples
    targets, owner = pick_targets(validated["valid"], RelationPools.from_train(validated["train"], inputs.num_relations), known, count, rivals, target_seed)
    edges = int((np.diff(owner, prepend=-1) == 1).cumprod().sum())
    num_original, clone_pairs = inputs.num_nodes, None
    if config.eval_exclude_nodes is not None:
        clones = np.load(config.eval_exclude_nodes)
        num_original = int(clones[0])
        if (config.inputs_dir / "clone_of.npy").exists():
            clone_pairs = np.stack([np.load(config.inputs_dir / "clone_of.npy"), clones], axis=1)
    close = close_keys(inputs.triples["train"], np.concatenate([targets.src, targets.dst]), inputs.num_nodes, clone_pairs)
    settings = Settings(targets, close, num_original, every, edges if single_edges else 0)
    traces = []

    def make_trace(model, optimizer, train):
        traces.append(Trace(model, optimizer, train, settings))
        return traces[0]

    train_kge(config, make_trace)
    result = traces[0].result() | {"owner": owner, "edges": np.array(edges)}
    np.savez(config.output_dir / "trace.npz", **result)
    summary = completeness(result)
    (config.output_dir / "completeness.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train DistMult and credit every training example, true or false, with what it did to a sample of validation edges")
    add_arguments(parser)
    parser.set_defaults(model="distmult")
    parser.add_argument("--targets", type=int, default=1500, help="validation edges to trace")
    parser.add_argument("--rivals", type=int, default=2, help="wrong answers to trace for each edge at each end")
    parser.add_argument("--keep-every", type=int, default=5, help="epochs between the sums kept")
    parser.add_argument("--single-edges", action="store_true", help="also keep the credit of each true edge at a traced edge's ends")
    args = vars(parser.parse_args(argv))
    ours = {name: args.pop(name) for name in ("targets", "rivals", "keep_every", "single_edges")}
    print(json.dumps(run(KGEConfig(**args), ours["targets"], ours["rivals"], ours["keep_every"], ours["single_edges"])), flush=True)


if __name__ == "__main__":
    main()
