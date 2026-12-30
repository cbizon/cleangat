"""Filtered ranking metrics for any model that scores a triple.

What is ranked is a ``Scorer``: a function from (subject nodes, relations,
object nodes), as index tensors, to one logit each. A GNN scores from
precomputed node embeddings (``embedding_scorer``); a knowledge-graph
embedding model scores from the indices directly. Everything else here is the
same for every model, so with the same seed two models are ranked on the same
edges against the same candidates.

For each held-out triple ``(s, r, o)`` the true object is ranked against
``num_candidates - 1`` other objects drawn from the training objects of ``r``
(so candidates have plausible types and realistic popularity), and the same is
done for the subject. Candidates that are themselves known true triples, in
any split, are replaced by the true node's own score minus infinity, i.e.
filtered out of the ranking in the usual way.

Ranking against all 316,952 nodes for every one of 369,619 test edges is far
too expensive, so these are sampled ranks: comparable between our own runs and
checkpoints, lower than a full-graph MRR would be, and not comparable with
published numbers that rank against every entity.

Ties, which happen because 3,968 nodes share identical text embeddings, are
broken uniformly at random rather than optimistically.

``effective_candidates`` is how many rivals actually survive the filter. It
matters because some relations are nearly complete between the nodes they
connect: for ``affects:transport:increased``, 83% of drawn candidates are
themselves true edges, so filtering leaves ~34 rivals out of 200 and its MRR
is not comparable with a relation that keeps all 199. Read a per-relation MRR
next to its effective candidate count, never on its own.

``mrr`` is an average over ranks, so a relation counts in proportion to its
edges and a few large, easy relations carry it. ``relation_mean_mrr`` is the
plain mean of the per-relation MRRs, each relation counting once, over the
relations that have enough triples for their own MRR to mean something
(``supported_relations``). ``per_relation_triples`` says how many triples each
per-relation number rests on.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from cleangat.graph_data import KnownTriples, RelationPools, Triples
from cleangat.model import GATLinkPredictor

Scorer = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def embedding_scorer(model: GATLinkPredictor, embeddings: torch.Tensor) -> Scorer:
    """Score triples with ``model``'s decoder over one embedding per node."""
    model.eval()
    return lambda src, rel, dst: model.score(embeddings[src], embeddings[dst], rel)

DEFAULT_NUM_CANDIDATES = 1000
# A relation's MRR from fewer triples than this (two ranks each) is mostly noise.
MIN_RELATION_TRIPLES = 20


def supported_relations(counts: np.ndarray, sample_size: int | None = None, min_triples: int = MIN_RELATION_TRIPLES) -> np.ndarray:
    """Relations expected to have at least ``min_triples`` among the triples ranked.

    ``counts`` is triples per relation in the split. With ``sample_size`` below
    the split's size, a uniform sample of that many is ranked, and the
    expected count is used so the set is the same for every sample drawn.
    """
    counts = np.asarray(counts, dtype=np.float64)
    if sample_size is not None and sample_size < counts.sum():
        counts = counts * sample_size / counts.sum()
    return np.flatnonzero(counts >= min_triples)


def relation_mean(per_relation: dict[int, float], relations: np.ndarray) -> float | None:
    """Mean of per-relation values with each relation counting once; None when ``relations`` is empty."""
    missing = [int(r) for r in relations if int(r) not in per_relation]
    if missing:
        raise ValueError(f"No value for relations {missing}")
    if not len(relations):
        return None
    return float(np.mean([per_relation[int(r)] for r in relations]))


@dataclass
class RankingMetrics:
    mrr: float
    hits_at_1: float
    hits_at_10: float
    auroc: float
    num_triples: int
    num_candidates: int
    effective_candidates: float = 0.0
    triples_without_rivals: int = 0
    per_relation_mrr: dict[int, float] = field(default_factory=dict)
    per_relation_effective_candidates: dict[int, float] = field(default_factory=dict)
    relation_mean_mrr: float | None = None
    relations_averaged: int = 0
    per_relation_triples: dict[int, int] = field(default_factory=dict)
    # (T, 2) ranks of the true object and the true subject, and the rivals each faced; not part of to_dict
    ranks: np.ndarray | None = field(default=None, repr=False)
    rivals: np.ndarray | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {
            "mrr": self.mrr,
            "hits_at_1": self.hits_at_1,
            "hits_at_10": self.hits_at_10,
            "auroc": self.auroc,
            "num_triples": self.num_triples,
            "num_candidates": self.num_candidates,
            "effective_candidates": self.effective_candidates,
            "triples_without_rivals": self.triples_without_rivals,
            "relation_mean_mrr": self.relation_mean_mrr,
            "relations_averaged": self.relations_averaged,
            "per_relation_triples": {str(k): v for k, v in sorted(self.per_relation_triples.items())},
            "per_relation_mrr": {str(k): v for k, v in sorted(self.per_relation_mrr.items())},
            "per_relation_effective_candidates": {
                str(k): v for k, v in sorted(self.per_relation_effective_candidates.items())
            },
        }


def _ranks_from_scores(scores: torch.Tensor, rng: np.random.Generator) -> np.ndarray:
    """Rank of column 0 (the true node) among each row's candidates, ties broken at random."""
    true_score = scores[:, :1]
    greater = (scores[:, 1:] > true_score).sum(dim=1).cpu().numpy()
    ties = (scores[:, 1:] == true_score).sum(dim=1).cpu().numpy()
    return 1 + greater + (rng.random(len(greater)) * (ties + 1)).astype(np.int64)


@torch.no_grad()
def ranking_metrics(
    score: Scorer,
    triples: Triples,
    pools: RelationPools,
    known: KnownTriples,
    rng: np.random.Generator,
    num_candidates: int = DEFAULT_NUM_CANDIDATES,
    batch_size: int = 256,
    relations: np.ndarray | None = None,
    device: torch.device | str = "cpu",
) -> RankingMetrics:
    """Filtered MRR, Hits@1/10 and AUROC over both subject and object ranking.

    ``relations`` are the ones ``relation_mean_mrr`` averages over; by default
    every relation among ``triples``. ``device`` is where ``score`` wants its
    index tensors. The random draws do not depend on the scores, so the
    candidates are the same for every scorer given the same ``rng`` state.
    """
    all_ranks, all_rels, all_rivals = [], [], []
    for start in range(0, len(triples), batch_size):
        stop = min(start + batch_size, len(triples))
        src, rel, dst = (a[start:stop] for a in (triples.src, triples.rel, triples.dst))
        width = stop - start
        for corrupt_object in (True, False):
            # column 0 is the true node, the rest are sampled candidates
            rel_rep = np.repeat(rel, num_candidates - 1)
            side = np.full(len(rel_rep), 1 if corrupt_object else 0)
            candidates = pools.draw(rel_rep, side, rng).reshape(width, num_candidates - 1)
            true_node = (dst if corrupt_object else src)[:, None]
            nodes = np.concatenate([true_node, candidates], axis=1)
            fixed = (src if corrupt_object else dst)[:, None].repeat(num_candidates, axis=1)
            cand_src, cand_dst = (fixed, nodes) if corrupt_object else (nodes, fixed)
            rel_full = rel[:, None].repeat(num_candidates, axis=1)

            scores = score(
                torch.as_tensor(cand_src.ravel(), device=device),
                torch.as_tensor(rel_full.ravel(), device=device),
                torch.as_tensor(cand_dst.ravel(), device=device),
            ).view(width, num_candidates)

            # Filter: a candidate that is itself a known true triple must not outrank the target.
            is_true = known.contains(cand_src.ravel(), rel_full.ravel(), cand_dst.ravel()).reshape(width, num_candidates)
            is_true[:, 0] = False
            # A candidate drawn equal to the true node is a duplicate of column 0, not a rival.
            is_true |= nodes == true_node
            is_true[:, 0] = False
            scores = scores.masked_fill(torch.as_tensor(is_true, device=device), float("-inf"))

            all_ranks.append(_ranks_from_scores(scores, rng))
            all_rels.append(rel)
            all_rivals.append((num_candidates - 1) - is_true[:, 1:].sum(axis=1))

    ranks = np.concatenate(all_ranks).astype(np.float64)
    rels = np.concatenate(all_rels)
    rivals = np.concatenate(all_rivals).astype(np.float64)
    # Batches alternate object ranks and subject ranks; put them back in triple order.
    sizes = [len(r) for r in all_rels[::2]]
    by_triple = lambda parts: np.stack([np.concatenate(parts[0::2]), np.concatenate(parts[1::2])], axis=1) if sizes else np.zeros((0, 2))
    reciprocal = 1.0 / ranks
    per_relation = {int(r): float(reciprocal[rels == r].mean()) for r in np.unique(rels)}
    per_relation_rivals = {int(r): float(rivals[rels == r].mean()) for r in np.unique(rels)}
    if relations is None:
        relations = np.unique(rels)
    return RankingMetrics(
        mrr=float(reciprocal.mean()),
        hits_at_1=float((ranks <= 1).mean()),
        hits_at_10=float((ranks <= 10).mean()),
        auroc=float(1.0 - (ranks - 1).mean() / (num_candidates - 1)),
        num_triples=len(triples),
        num_candidates=num_candidates,
        effective_candidates=float(rivals.mean()),
        # With every candidate filtered out, the target ranks first by default.
        # Tiny relations do this: "affects:perineural invasion" has 6 edges.
        triples_without_rivals=int((rivals == 0).sum()),
        per_relation_mrr=per_relation,
        per_relation_effective_candidates=per_relation_rivals,
        relation_mean_mrr=relation_mean(per_relation, relations),
        relations_averaged=len(relations),
        per_relation_triples={int(r): int(n) for r, n in zip(*np.unique(triples.rel, return_counts=True))},
        ranks=by_triple(all_ranks),
        rivals=by_triple(all_rivals),
    )


def sampled_ranking(
    score: Scorer,
    triples: Triples,
    pools: RelationPools,
    known: KnownTriples,
    rng: np.random.Generator,
    num_relations: int,
    limit: int | None = None,
    num_candidates: int = DEFAULT_NUM_CANDIDATES,
    device: torch.device | str = "cpu",
) -> tuple[Triples, RankingMetrics]:
    """Rank ``triples``, or a uniform sample of ``limit`` of them; returns the triples ranked and their metrics.

    The relation-averaged MRR is over the relations expected to have enough
    triples in a sample of ``limit``, fixed before the sample is drawn so
    every epoch and every model averages over the same relations.
    """
    relations = supported_relations(np.bincount(triples.rel, minlength=num_relations), limit)
    if limit is not None and limit < len(triples):
        triples = triples.take(rng.choice(len(triples), size=limit, replace=False))
    return triples, ranking_metrics(score, triples, pools, known, rng, num_candidates=num_candidates, relations=relations, device=device)


def best_checkpoint(run_dir: Path) -> Path:
    """The checkpoint of the epoch with the highest validation MRR in a run's log, the earliest of equals."""
    import json

    from cleangat.train import CHECKPOINT_NAME

    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    validated = [row for row in rows if "valid" in row]
    if not validated:
        raise ValueError(f"{run_dir} logged no validation, so it has no best epoch")
    path = run_dir / CHECKPOINT_NAME.format(epoch=max(validated, key=lambda row: row["valid"]["mrr"])["epoch"])
    if not path.exists():
        raise FileNotFoundError(f"{path}: the best epoch by validation has no checkpoint")
    return path


def load_scorer(inputs: "GraphInputs", checkpoint_path: "Path", device: "torch.device") -> tuple[Scorer, dict, "GraphInputs"]:
    """A checkpoint of any kind this package trains as a ``Scorer``; also its saved contents and the inputs its run saw.

    A GNN checkpoint gets full-neighborhood embeddings first, over the graph
    it was trained on: if its run left nodes out, they are left out here too.
    A knowledge-graph embedding checkpoint (``cleangat.kge``) scores from node
    indices and reads no graph.
    """
    from cleangat.extract import excluded_nodes, load_model
    from cleangat.graph_data import build_message_graph, without_nodes
    from cleangat.inference import full_forward

    saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
    seen = without_nodes(inputs, excluded_nodes(saved))
    if saved.get("kind") == "kge":
        from cleangat.kge import load_kge

        return load_kge(saved, device), saved, seen
    model, saved = load_model(checkpoint_path, device)
    graph = build_message_graph(seen.triples["train"], inputs.num_nodes, inputs.num_relations)
    text = torch.from_numpy(inputs.text).to(device)
    categories = torch.from_numpy(inputs.categories).to(device)
    return embedding_scorer(model, full_forward(model, text, categories, graph, device)), saved, seen


def evaluate_checkpoint(
    inputs_dir: "Path",
    checkpoint_path: "Path",
    split: str,
    device: "torch.device",
    num_candidates: int,
    seed: int,
    limit: int | None,
    candidates_exclude_nodes: "Path | None" = None,
    ranks_output: "Path | None" = None,
    filter_reversed: bool = False,
) -> dict:
    """Ranking metrics on one split for a checkpoint of any kind this package trains (``load_scorer``).

    ``candidates_exclude_nodes`` leaves further nodes out of what is ranked
    and of the candidates, without touching the message graph. That is how a
    model trained on everything and one trained without some nodes are ranked
    on the same edges against the same candidates. ``ranks_output`` saves each
    triple with its two ranks.

    ``filter_reversed`` also removes a candidate whose edge the other way
    round is a training edge: ranking ``(s, r, ?)``, a node ``c`` with
    ``(c, r, s)`` in training. A model whose score is symmetric must rank
    such a node high. The candidates drawn are unchanged, so the difference
    from the usual ranks is what those candidates cost.
    """
    from cleangat.graph_data import load_inputs, without_nodes

    inputs = load_inputs(inputs_dir)
    filtered = list(inputs.triples.values())
    if filter_reversed:
        train = inputs.triples["train"]
        filtered.append(Triples(train.dst, train.rel, train.src))
    known = KnownTriples.from_triples(filtered, inputs.num_nodes, inputs.num_relations)
    score, saved, seen = load_scorer(inputs, checkpoint_path, device)
    ranked = without_nodes(seen, candidates_exclude_nodes)
    pools = RelationPools.from_train(ranked.triples["train"], inputs.num_relations)
    rng = np.random.default_rng(seed)
    triples, metrics = sampled_ranking(score, ranked.triples[split], pools, known, rng, inputs.num_relations, limit, num_candidates, device)
    if ranks_output is not None:
        np.savez(ranks_output, src=triples.src, rel=triples.rel, dst=triples.dst, ranks=metrics.ranks, rivals=metrics.rivals)
    return {"checkpoint": str(checkpoint_path), "epoch": saved.get("epoch"), "split": split, "filter_reversed": filter_reversed, **metrics.to_dict()}


def main(argv: list[str] | None = None) -> None:
    import argparse
    import json
    from pathlib import Path

    from cleangat.train import pick_device

    parser = argparse.ArgumentParser(description="Rank a checkpoint on a held-out split")
    parser.add_argument("--inputs-dir", type=Path, required=True)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--checkpoint", type=Path)
    which.add_argument("--best-of", type=Path, help="a run directory: rank the checkpoint of its best epoch by logged validation MRR")
    parser.add_argument("--split", default="test", choices=["valid", "test", "train"],
                        help="train ranks edges the model was fitted to (use --limit); a GNN then also reads each ranked edge as a message")
    parser.add_argument("--num-candidates", type=int, default=DEFAULT_NUM_CANDIDATES)
    parser.add_argument("--limit", type=int, default=None, help="evaluate a random sample of this many triples")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--candidates-exclude-nodes", type=Path, default=None,
                        help="a .npy of node indices to leave out of the ranked edges and the candidates")
    parser.add_argument("--ranks-output", type=Path, default=None, help="save every triple with its two ranks (.npz)")
    parser.add_argument("--filter-reversed", action="store_true", help="also remove candidates whose edge the other way round is a training edge")
    args = parser.parse_args(argv)
    checkpoint = args.checkpoint if args.best_of is None else best_checkpoint(args.best_of)
    result = evaluate_checkpoint(
        args.inputs_dir, checkpoint, args.split, pick_device(args.device), args.num_candidates, args.seed, args.limit,
        candidates_exclude_nodes=args.candidates_exclude_nodes, ranks_output=args.ranks_output, filter_reversed=args.filter_reversed,
    )
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if not k.startswith("per_relation")}, indent=2))


if __name__ == "__main__":
    main()
