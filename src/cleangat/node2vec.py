"""node2vec vectors for every node, from the structure of the training graph alone.

A model with no node inputs and no message passing at prediction time: each
node gets one vector, trained so that nodes met on the same short random walk
have a large dot product (skip-gram with negative sampling). The walks run
over the message graph, that is training edges only, in both directions,
with edge types ignored.

  - Walks are uniform: node2vec with return and in-out parameters both 1,
    which is also the default of PyG's ``Node2Vec``. PyG's own walker needs a
    compiled extension that does not load on macOS with this torch, so the
    walks are done here in numpy, like the neighbour sampler.
  - The loss is PyG's: within each window of ``context_size`` consecutive walk
    nodes, the first is pulled towards the others and pushed from as many
    nodes drawn uniformly at random.

The vectors are written as an inputs directory (``text_embeddings.npy``
holding the vectors, a ``node_categories.npy`` with no columns, the same
``edges.npz``). ``cleangat.train --layers=0`` on that directory then trains
the usual scorer over the frozen vectors, with the usual negatives, and
``cleangat.evaluate`` ranks it like any other run.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cleangat.graph_data import MessageGraph, build_message_graph, load_inputs


def random_walks(graph: MessageGraph, starts: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    """(len(starts), length + 1) uniform walks; a node with no neighbour stays where it is."""
    degree = np.diff(graph.indptr)
    walks = np.empty((len(starts), length + 1), dtype=np.int64)
    walks[:, 0] = current = np.asarray(starts, dtype=np.int64)
    for step in range(1, length + 1):
        has_neighbour = degree[current] > 0
        pick = graph.indptr[current] + (rng.random(len(current)) * degree[current]).astype(np.int64)
        current = np.where(has_neighbour, graph.src[np.where(has_neighbour, pick, 0)], current)
        walks[:, step] = current
    return walks


def context_windows(walks: np.ndarray, context_size: int) -> np.ndarray:
    """Every run of ``context_size`` consecutive nodes of every walk, one per row."""
    if not 2 <= context_size <= walks.shape[1]:
        raise ValueError(f"context_size must be between 2 and the walk's {walks.shape[1]} nodes, got {context_size}")
    return np.concatenate([walks[:, start : start + context_size] for start in range(walks.shape[1] - context_size + 1)])


def skipgram_loss(embedding: torch.nn.Embedding, windows: torch.Tensor) -> torch.Tensor:
    """The first node of each window against the rest of it, and against as many random nodes."""
    first = embedding(windows[:, 0]).unsqueeze(1)
    together = (first * embedding(windows[:, 1:])).sum(-1)
    random_nodes = torch.randint(embedding.num_embeddings, windows[:, 1:].shape, device=windows.device)
    apart = (first * embedding(random_nodes)).sum(-1)
    return -(F.logsigmoid(together).mean() + F.logsigmoid(-apart).mean())


def train_node2vec(
    graph: MessageGraph,
    dim: int = 128,
    walk_length: int = 40,
    context_size: int = 20,
    walks_per_node: int = 10,
    epochs: int = 5,
    batch_size: int = 256,
    learning_rate: float = 0.01,
    seed: int = 0,
    device: torch.device | str = "cpu",
    log: list | None = None,
) -> np.ndarray:
    """(N, dim) float32 vectors. ``log`` receives one dict per epoch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    embedding = torch.nn.Embedding(graph.num_nodes, dim, sparse=True).to(device)
    optimizer = torch.optim.SparseAdam(embedding.parameters(), lr=learning_rate)
    for epoch in range(1, epochs + 1):
        order, total, batches, started = rng.permutation(graph.num_nodes), 0.0, 0, time.time()
        for start in range(0, len(order), batch_size):
            walks = random_walks(graph, np.repeat(order[start : start + batch_size], walks_per_node), walk_length, rng)
            loss = skipgram_loss(embedding, torch.as_tensor(context_windows(walks, context_size), device=device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total, batches = total + loss.item(), batches + 1
        summary = {"epoch": epoch, "loss": total / batches, "seconds": round(time.time() - started, 1)}
        print(json.dumps(summary), flush=True)
        if log is not None:
            log.append(summary)
    return embedding.weight.detach().cpu().numpy()


def write_inputs(vectors: np.ndarray, source_dir: Path, output_dir: Path) -> None:
    """An inputs directory whose node inputs are ``vectors`` and whose edges are those of ``source_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "text_embeddings.npy", vectors.astype(np.float16))
    np.save(output_dir / "node_categories.npy", np.zeros((len(vectors), 0), dtype=np.uint8))
    os.symlink((source_dir / "edges.npz").resolve(), output_dir / "edges.npz")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train node2vec vectors on the training graph and write them as an inputs directory")
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--walk-length", type=int, default=40)
    parser.add_argument("--context-size", type=int, default=20)
    parser.add_argument("--walks-per-node", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        raise FileExistsError(f"{args.output_dir} already exists")
    inputs = load_inputs(args.inputs_dir)
    graph = build_message_graph(inputs.triples["train"], inputs.num_nodes, inputs.num_relations)
    settings = {key: value for key, value in vars(args).items() if key not in ("inputs_dir", "output_dir")}
    log = []
    vectors = train_node2vec(graph, log=log, **settings)
    write_inputs(vectors, args.inputs_dir, args.output_dir)
    (args.output_dir / "node2vec.json").write_text(json.dumps({"inputs_dir": str(args.inputs_dir), **settings, "epochs_log": log}, indent=2) + "\n")
    print(f"wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
