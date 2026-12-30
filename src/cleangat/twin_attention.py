"""How much of what a node hears, in a trained GAT, comes from nodes that are copies of it.

Two look-alike nodes are usually not neighbours: they are alike because they
have the same neighbours. So a copy of a node reaches it in two steps, through
a neighbour they share. This measures those two-step paths.

For each layer the attention the trained model pays is collected as a matrix
``A``: row ``v`` holds, for each node ``x`` that sends ``v`` a message
(``v`` itself included, through its self-loop), the weight ``v`` gives it,
averaged over the heads and summed over edge types. Rows sum to 1. The
product of two consecutive layers' matrices, ``A_upper[v] @ A_lower``, is
then where ``v``'s input comes from two steps back: also a row summing to 1.
The residual connection, which carries a node's own state past each layer, is
not part of this; only what attention weighs is.

For a sample of nodes, each row is split three ways: the mass on the node
itself, on its *twins* (the other nodes whose training neighbourhoods overlap
its own by at least half), and on everything else. The same is done with
every neighbour weighted equally in place of the model's attention, which is
what the graph alone would give, so the two can be compared. The
*overlap-weighted* mass is the mean overlap with ``v`` of the nodes the mass
lands on, ``v`` itself left out: a version that does not depend on the
threshold of a half.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from cleangat.extract import excluded_nodes, load_model
from cleangat.graph_data import MessageGraph, build_message_graph, load_inputs, without_nodes
from cleangat.inference import DEFAULT_MAX_BLOCK_EDGES, full_forward
from cleangat.lipids import TWIN_BINS, TWIN_OVERLAP
from cleangat.similarity import incidence, overlaps, pack

MEASURES = ("self", "twins", "others", "overlap_weighted")


def attention_matrices(model, text: torch.Tensor, categories: torch.Tensor, graph: MessageGraph, device: torch.device,
                       max_block_edges: int = DEFAULT_MAX_BLOCK_EDGES) -> list[sparse.csr_matrix]:
    """One (nodes x nodes) matrix per layer: row = the node that listens, column = the node it hears, value = attention averaged over heads."""
    n = graph.num_nodes
    parts: list[list] = [[] for _ in model.convs]

    def collect(layer: int, dst: torch.Tensor, src: torch.Tensor, alpha: torch.Tensor) -> None:
        parts[layer].append((dst.cpu().numpy(), src.cpu().numpy(), alpha.mean(dim=1).double().cpu().numpy()))

    full_forward(model, text, categories, graph, device, max_block_edges=max_block_edges, on_attention=collect)
    out = []
    for blocks in parts:
        dst, src, value = (np.concatenate(column) for column in zip(*blocks))
        out.append(sparse.csr_matrix((value, (dst, src)), shape=(n, n)))  # edges of several types between one pair add up
    return out


def uniform_matrix(graph: MessageGraph) -> sparse.csr_matrix:
    """The same matrix with every message edge and the self-loop weighted equally: what the graph gives before any attention."""
    n = graph.num_nodes
    degree = np.diff(graph.indptr)
    dst = np.concatenate([np.repeat(np.arange(n), degree), np.arange(n)])
    src = np.concatenate([graph.src.astype(np.int64), np.arange(n)])
    return sparse.csr_matrix((1.0 / (degree + 1)[dst], (dst, src)), shape=(n, n))


def split_mass(paths: sparse.csr_matrix, nodes: np.ndarray, overlap: sparse.csr_matrix, threshold: float = TWIN_OVERLAP) -> dict[str, np.ndarray]:
    """Each row of ``paths`` (one per node of ``nodes``) split into self, twins and others, with its overlap-weighted mass.

    ``overlap`` has the same shape: row ``i`` holds the overlap of
    ``nodes[i]`` with every other node it shares anything with.
    """
    own = np.asarray(paths[np.arange(len(nodes)), nodes]).ravel()
    is_twin = overlap.copy()
    is_twin.data = (is_twin.data >= threshold).astype(np.float64)
    twins = np.asarray(paths.multiply(is_twin).sum(axis=1)).ravel()
    total = np.asarray(paths.sum(axis=1)).ravel()
    weighted = np.asarray(paths.multiply(overlap).sum(axis=1)).ravel()
    return {"self": own, "twins": twins, "others": total - own - twins, "overlap_weighted": weighted / np.maximum(total - own, 1e-12)}


def measure(matrices: dict[str, tuple[sparse.csr_matrix, ...]], train, num_nodes: int, nodes: np.ndarray, budget: float = 3e7) -> dict:
    """For each of ``nodes``: its number of twins, its degree, and ``split_mass`` of every named path.

    ``matrices`` maps a path's name to the matrices multiplied to make it,
    the layer nearest the output first.
    """
    a, _ = incidence(train, num_nodes)
    a_t = a.T.tocsr()
    degree = np.diff(a.indptr)
    column_degree = np.diff(a_t.indptr).astype(np.float64)
    out = {"node": nodes, "degree": degree[nodes], "twins": np.zeros(len(nodes), dtype=np.int64),
           **{f"{name}/{m}": np.zeros(len(nodes)) for name in matrices for m in MEASURES}}
    # a node's two-step reach is at most what its neighbourhood entries reach, which is also what comparing it with every node costs
    work = np.asarray(a[nodes] @ column_degree).ravel()
    for start, stop in pack(work, budget):
        chunk = nodes[start:stop]
        row, other, value = overlaps(a, a_t, degree, chunk, 0.0)
        overlap = sparse.csr_matrix((value, (row, other)), shape=(len(chunk), num_nodes))
        out["twins"][start:stop] = np.bincount(row[value >= TWIN_OVERLAP], minlength=len(chunk))
        for name, factors in matrices.items():
            paths = factors[0][chunk]
            for factor in factors[1:]:
                paths = paths @ factor
            for m, values in split_mass(paths.tocsr(), chunk, overlap).items():
                out[f"{name}/{m}"][start:stop] = values
    return out


def summarise(measured: dict, names: list[str]) -> list[dict]:
    """Nodes grouped by how many twins they have; for each path the mean of each share."""
    lows = [low for low, _ in TWIN_BINS] + [np.inf]
    rows = []
    for (low, label), high in zip(TWIN_BINS, lows[1:]):
        member = (measured["twins"] >= low) & (measured["twins"] < high)
        row = {"label": label, "nodes": int(member.sum()), "median_degree": float(np.median(measured["degree"][member])) if member.any() else None}
        for name in names:
            row[name] = {m: float(measured[f"{name}/{m}"][member].mean()) if member.any() else None for m in MEASURES}
        rows.append(row)
    return rows


def compute(inputs_dir: Path, checkpoint: Path, sample: int = 20_000, seed: int = 0, device: str = "cpu") -> tuple[dict, dict]:
    model, saved = load_model(checkpoint, torch.device(device))
    if model.config.encoder != "gat":
        raise ValueError("Only the GAT encoder has attention to read")
    inputs = without_nodes(load_inputs(inputs_dir), excluded_nodes(saved))
    train = inputs.triples["train"]
    graph = build_message_graph(train, inputs.num_nodes, inputs.num_relations)
    attention = attention_matrices(model, torch.from_numpy(inputs.text), torch.from_numpy(inputs.categories), graph, torch.device(device))
    uniform = uniform_matrix(graph)
    layers = len(attention)
    matrices = {"uniform, two steps": (uniform, uniform), "uniform, one step": (uniform,)}
    for upper in range(layers - 1, 0, -1):
        matrices[f"attention, layers {upper + 1} and {upper}"] = (attention[upper], attention[upper - 1])
    matrices[f"attention, layer {layers}"] = (attention[-1],)
    connected = np.flatnonzero(np.diff(graph.indptr) > 0)
    nodes = np.sort(np.random.default_rng(seed).choice(connected, size=min(sample, len(connected)), replace=False))
    measured = measure(matrices, train, inputs.num_nodes, nodes)
    summary = {
        "inputs_dir": str(inputs_dir), "checkpoint": str(checkpoint), "epoch": saved.get("epoch"), "sampled_nodes": int(len(nodes)),
        "twin_overlap": TWIN_OVERLAP, "paths": list(matrices), "by_twins": summarise(measured, list(matrices)),
    }
    return summary, measured


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Share of a trained GAT's two-step attention that lands on a node's own twins")
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="the summary (.json); per-node values go beside it as .npz")
    parser.add_argument("--sample", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    summary, measured = compute(args.inputs_dir, args.checkpoint, args.sample, args.seed, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=1) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), **measured)
    for row in summary["by_twins"]:
        print(row["label"], row["nodes"], {name: round(row[name]["twins"], 3) for name in summary["paths"]} if row["nodes"] else "", flush=True)


if __name__ == "__main__":
    main()
