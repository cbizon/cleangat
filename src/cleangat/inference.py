"""Full-neighborhood forward pass over the whole graph, blocked by destination.

Every node's embedding uses all of its incoming message edges, with no
sampling, so a unit is a deterministic function of the graph. Evaluation and
activation extraction both run through here, so the activations we label are
the ones the scored embeddings came from.

Memory: the messages for all 13.3M message edges at 256 dims would be ~13 GB
per layer in float32. Destinations are processed in blocks whose incoming
edges total at most ``max_block_edges``, so only one block's messages exist at
a time. The CSR is destination-keyed, which makes a block's edges one
contiguous slice.
"""

from collections.abc import Callable, Iterator

import numpy as np
import torch

from cleangat.graph_data import MessageGraph
from cleangat.model import GATLinkPredictor, node_features

DEFAULT_MAX_BLOCK_EDGES = 2_000_000


def destination_blocks(indptr: np.ndarray, max_block_edges: int) -> Iterator[tuple[int, int]]:
    """Split nodes into [start, stop) ranges whose incoming edges fit a block."""
    num_nodes = len(indptr) - 1
    start = 0
    while start < num_nodes:
        budget = indptr[start] + max_block_edges
        stop = int(np.searchsorted(indptr, budget, side="right")) - 1
        stop = max(stop, start + 1)  # a node whose degree alone exceeds the budget
        yield start, min(stop, num_nodes)
        start = stop


def project_features(
    model: GATLinkPredictor, text: torch.Tensor, categories: torch.Tensor, device: torch.device, block: int = 65_536
) -> torch.Tensor:
    """h_0 for every node, without materializing float32 features for all of them."""
    dtype = model.dtype
    out = torch.empty(text.shape[0], model.config.hidden, device=device, dtype=dtype)
    for start in range(0, text.shape[0], block):
        stop = min(start + block, text.shape[0])
        x = node_features(text[start:stop].to(device), categories[start:stop].to(device), dtype=dtype) if model.config.features else None
        out[start:stop] = model.initial_state(x, torch.arange(start, stop, device=device))
    return out


@torch.no_grad()
def full_forward(
    model: GATLinkPredictor,
    text: torch.Tensor,
    categories: torch.Tensor,
    graph: MessageGraph,
    device: torch.device,
    on_layer: Callable[[int, torch.Tensor], None] | None = None,
    max_block_edges: int = DEFAULT_MAX_BLOCK_EDGES,
    start_layer: int = 0,
    h: torch.Tensor | None = None,
    on_attention: Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """Final-layer embeddings for every node.

    ``on_layer(index, values)`` is called with ``h_0`` (index 0) and each
    layer's pre-activation ``z`` (index 1..L) as they are finished, so a
    caller can write them out without holding them all.

    To resume part way, pass ``h``, the state after ``start_layer`` layers
    (``h_0`` is the input projection), and only the layers after it run.
    Replacement tests use this: an intervention at layer k sets ``h_k`` and
    the rest of the stack runs from there, so ``text`` and ``categories`` are
    not read.

    ``on_attention(layer, dst, src, alpha)`` is called for each block of each
    GAT layer (0-based) with the block's message edges, self-loops included,
    as global node indices, and each edge's attention weight per head.
    """
    if not 0 <= start_layer <= len(model.convs):
        raise ValueError(f"start_layer must be in 0..{len(model.convs)}, got {start_layer}")
    if (start_layer > 0) != (h is not None):
        raise ValueError("Pass h exactly when start_layer > 0")
    model.eval()
    indptr = torch.as_tensor(graph.indptr, device=device)
    src_all = torch.as_tensor(graph.src.astype(np.int64), device=device)
    type_all = torch.as_tensor(graph.edge_type.astype(np.int64), device=device)
    blocks = list(destination_blocks(graph.indptr, max_block_edges))

    if start_layer == 0:
        h = project_features(model, text, categories, device)
        if on_layer is not None:
            on_layer(0, h)
    for layer, conv in enumerate(model.convs):
        if layer < start_layer:
            continue
        z = torch.empty_like(h)
        src_projected = conv.project_src(h)  # once per layer, reused by every block
        for start, stop in blocks:
            lo, hi = int(graph.indptr[start]), int(graph.indptr[stop])
            width = stop - start
            degrees = indptr[start + 1 : stop + 1] - indptr[start:stop]
            dst_local = torch.repeat_interleave(torch.arange(width, device=device), degrees)
            loops = torch.arange(start, stop, device=device)
            src = torch.cat([src_all[lo:hi], loops])
            dst = torch.cat([dst_local, loops - start])
            edge_type = torch.cat([type_all[lo:hi], torch.full((width,), graph.self_loop_type, device=device)])
            if on_attention is None:
                out = conv(h, h[start:stop], src, dst, edge_type, src_projected=src_projected)
            else:
                out, alpha = conv(h, h[start:stop], src, dst, edge_type, src_projected=src_projected, return_attention=True)
                on_attention(layer, dst + start, src, alpha)
            z[start:stop] = model.pre_activation(layer, out)
        if on_layer is not None:
            on_layer(layer + 1, z)
        h = model.update(h, z)
    return h
