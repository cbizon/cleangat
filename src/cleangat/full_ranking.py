"""Filtered ranking against every entity: the standard protocol for small benchmark graphs.

``evaluate`` ranks the true node among 999 candidates drawn from the
relation's own training nodes, which is all a graph of 317,000 nodes allows
and is not comparable with published numbers. FB15k-237 has 14,541 entities,
so here the true object is ranked against every entity, and likewise the
true subject, with every other known true triple (train, valid and test)
taken out of the ranking first. The MRR and Hits@k that result can be set
beside published ones.

Ties are broken at random, as in ``evaluate``, not in the model's favour.

``candidates="relation"`` is the type-constrained version: the true object is
ranked only against nodes that are an object of the same relation somewhere
in training, and likewise the subject. A model trained here only ever sees
negatives of that kind (``train`` draws corruptions from the relation's own
nodes), so nothing has taught it to rank a film below a person as someone's
spouse. Comparing the two rankings says how much of a low all-entity score is
that, and how much is the model.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cleangat.graph_data import KnownTriples, Triples
from cleangat.model import GATLinkPredictor


def role_members(train: Triples, num_nodes: int, num_relations: int) -> tuple[np.ndarray, np.ndarray]:
    """(R, N) flags: which nodes are a subject of each relation in training, and which are an object."""
    subjects = np.zeros((num_relations, num_nodes), dtype=bool)
    objects = np.zeros((num_relations, num_nodes), dtype=bool)
    subjects[train.rel, train.src] = True
    objects[train.rel, train.dst] = True
    return subjects, objects


@torch.no_grad()
def full_ranks(model: GATLinkPredictor, embeddings: torch.Tensor, triples: Triples, known: KnownTriples, rng: np.random.Generator, batch_size: int = 32,
               allowed: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(T, 2) filtered ranks of the true object and the true subject among all nodes, and the rivals each faced.

    ``allowed`` is ``role_members``' output; with it, only nodes seen in the
    same role of the same relation are rivals.
    """
    model.eval()
    device = embeddings.device
    n = embeddings.shape[0]
    src_part, dst_part = model.project_for_scoring(embeddings, embeddings)
    everyone = np.arange(n)
    out = np.zeros((len(triples), 2), dtype=np.int64)
    rivals = np.zeros((len(triples), 2), dtype=np.int64)
    for start in range(0, len(triples), batch_size):
        stop = min(start + batch_size, len(triples))
        src, rel, dst = (a[start:stop] for a in (triples.src, triples.rel, triples.dst))
        width = stop - start
        rel_full = torch.as_tensor(np.repeat(rel, n), device=device)
        s, o = torch.as_tensor(src, device=device), torch.as_tensor(dst, device=device)
        for column, corrupt_object in enumerate((True, False)):
            if corrupt_object:
                left = src_part[s].repeat_interleave(n, dim=0)
                right = dst_part.repeat(width, 1)
                is_true = known.contains(np.repeat(src, n), np.repeat(rel, n), np.tile(everyone, width))
                true_node = dst
            else:
                left = src_part.repeat(width, 1)
                right = dst_part[o].repeat_interleave(n, dim=0)
                is_true = known.contains(np.tile(everyone, width), np.repeat(rel, n), np.repeat(dst, n))
                true_node = src
            scores = model.score_projected(left, right, rel_full).view(width, n).cpu().numpy()
            is_true = is_true.reshape(width, n)
            if allowed is not None:
                is_true |= ~allowed[1 if corrupt_object else 0][rel]
            rows = np.arange(width)
            is_true[rows, true_node] = True
            true_score = scores[rows, true_node]
            scores[is_true] = -np.inf  # this also removes the true node itself, which is counted as rank 1 below
            greater = (scores > true_score[:, None]).sum(axis=1)
            ties = (scores == true_score[:, None]).sum(axis=1)
            out[start:stop, column] = 1 + greater + (rng.random(width) * (ties + 1)).astype(np.int64)
            rivals[start:stop, column] = n - is_true.sum(axis=1)
    return out, rivals


def summarise(ranks: np.ndarray) -> dict:
    return {
        "mrr": float((1.0 / ranks).mean()),
        "hits_at_1": float((ranks <= 1).mean()),
        "hits_at_3": float((ranks <= 3).mean()),
        "hits_at_10": float((ranks <= 10).mean()),
        "mean_rank": float(ranks.mean()),
        "object_mrr": float((1.0 / ranks[:, 0]).mean()),
        "subject_mrr": float((1.0 / ranks[:, 1]).mean()),
        "num_triples": int(len(ranks)),
    }


CANDIDATES = {"all": "every node, filtered", "relation": "nodes seen in the same role of the relation in training, filtered"}


def rank_checkpoint(inputs_dir: Path, checkpoint_path: Path, split: str, device: torch.device, seed: int, ranks_output: Path | None = None,
                    candidates: str = "all") -> dict:
    """Full-neighbourhood embeddings from a checkpoint, then every triple of ``split`` ranked against all nodes."""
    from cleangat.extract import load_model
    from cleangat.graph_data import build_message_graph, load_inputs
    from cleangat.inference import full_forward

    inputs = load_inputs(inputs_dir)
    known = KnownTriples.from_triples(list(inputs.triples.values()), inputs.num_nodes, inputs.num_relations)
    model, saved = load_model(checkpoint_path, device)
    graph = build_message_graph(inputs.triples["train"], inputs.num_nodes, inputs.num_relations)
    embeddings = full_forward(model, torch.from_numpy(inputs.text).to(device), torch.from_numpy(inputs.categories).to(device), graph, device)
    triples = inputs.triples[split]
    allowed = role_members(inputs.triples["train"], inputs.num_nodes, inputs.num_relations) if candidates == "relation" else None
    ranks, rivals = full_ranks(model, embeddings, triples, known, np.random.default_rng(seed), allowed=allowed)
    if ranks_output is not None:
        np.savez(ranks_output, src=triples.src, rel=triples.rel, dst=triples.dst, ranks=ranks, rivals=rivals)
    return {"checkpoint": str(checkpoint_path), "epoch": saved.get("epoch"), "split": split, "candidates": CANDIDATES[candidates], "num_nodes": inputs.num_nodes,
            "mean_rivals": float(rivals.mean()), **summarise(ranks)}


def main(argv: list[str] | None = None) -> None:
    from cleangat.train import pick_device

    parser = argparse.ArgumentParser(description="Rank a checkpoint's held-out triples against every node, filtered")
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", default="test", choices=["valid", "test"])
    parser.add_argument("--candidates", default="all", choices=sorted(CANDIDATES), help="rank against every node, or only nodes seen in the same role of the relation")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--ranks-output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    result = rank_checkpoint(args.inputs_dir, args.checkpoint, args.split, pick_device(args.device), args.seed, args.ranks_output, args.candidates)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
