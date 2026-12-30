"""Does the loss care which way a layer's channels point?

After a layer's units ``z`` are computed, the only thing done to them one
channel at a time is the ELU. Everything that reads the result is a linear
map, and a linear map absorbs a rotation exactly. So if the ELU were linear,
rotating the channels would change nothing, and the basis the model ended up
in would be an accident of its initialisation.

The test applies the ELU in a rotated basis and rotates back:

    a' = ELU(z R') R        in place of        a = ELU(z)

with R orthogonal, its rows the new axes. R = I is the model as trained. For
any other R the model is unchanged except that the nonlinearity now acts on
different directions. How far the predictions move says how much the loss
depends on the channel basis.

Rotations compared, per layer:

  - ``random``: a rotation drawn uniformly at random;
  - ``principal``: the layer's own principal directions as the axes;
  - ``within_top``: a random rotation among the layer's largest principal
    directions only, the rest left alone;
  - ``within_rest``: a random rotation among all the others only. If those
    carry almost nothing, this should do almost nothing;
  - ``mean``: not a rotation. Every unit of the layer replaced by its mean,
    which destroys the layer. It is the scale the rotations are read against.

A rotation that costs nothing shows the basis inside a subspace does not
matter, not that the subspace is unused. So each layer is also run with a
subspace removed (``layer_removals``): the largest directions flattened to
their mean, then all the others, with the loss per relation.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cleangat.replace import (
    DEFAULT_LOSS_TRIPLES,
    DEFAULT_MAX_BLOCK_EDGES,
    DEFAULT_RANK_TRIPLES,
    Harness,
    compare,
    embeddings_from,
    evaluate_embeddings,
)

TOP = 16


def random_rotation(size: int, generator: torch.Generator, dtype: torch.dtype) -> torch.Tensor:
    """An orthogonal matrix drawn uniformly at random; its rows are the new axes."""
    q, r = torch.linalg.qr(torch.randn(size, size, generator=generator, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r))).T.to(dtype)


def principal_axes(z: torch.Tensor) -> torch.Tensor:
    """The principal directions of ``z`` (nodes, channels) as rows, largest first."""
    centred = (z - z.mean(dim=0)).double()
    _, vectors = torch.linalg.eigh(centred.T @ centred / z.shape[0])
    return vectors.flip(1).T.to(z.dtype)


def rotation_within(axes: torch.Tensor, inner: torch.Tensor) -> torch.Tensor:
    """The rotation that acts as ``inner`` inside the span of ``axes`` (rows, orthonormal) and leaves everything else alone."""
    identity = torch.eye(axes.shape[1], dtype=axes.dtype, device=axes.device)
    return identity - axes.T @ axes + axes.T @ inner @ axes


def rotated_activation(z: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """ELU applied along the rows of ``rotation`` and expressed back in channels. The identity gives ELU(z)."""
    return F.elu(z @ rotation.T) @ rotation


def hidden_after(harness: Harness, layer: int, activation: torch.Tensor) -> torch.Tensor:
    """The hidden state after ``layer`` when its activation is ``activation``: the model's own update, with ELU(z) swapped out."""
    return harness.states.h[layer - 1] + activation if harness.model.config.residual else activation


def rotations(z: torch.Tensor, generator: torch.Generator, draws: int, top: int = TOP) -> dict[str, list[torch.Tensor]]:
    """Every rotation tried at one layer, by kind."""
    size = z.shape[1]
    axes = principal_axes(z)

    def random(n: int) -> torch.Tensor:
        return random_rotation(n, generator, z.dtype).to(z.device)

    out = {"random": [random(size) for _ in range(draws)], "principal": [axes]}
    if top < size:
        out["within_top"] = [rotation_within(axes[:top], random(top)) for _ in range(draws)]
        out["within_rest"] = [rotation_within(axes[top:], random(size - top)) for _ in range(draws)]
    return out


@torch.no_grad()
def layer_rotations(harness: Harness, layer: int, generator: torch.Generator, draws: int = 3, top: int = TOP) -> dict:
    """Each kind of rotation at one layer, and the layer's mean ablation, compared with the model as trained."""
    z = harness.states.z[layer]

    def run(h: torch.Tensor) -> dict:
        result = evaluate_embeddings(
            harness.model, embeddings_from(harness.model, harness.graph, harness.states, layer, h, harness.device, harness.max_block_edges),
            harness.eval_set)
        return {**compare(harness.reference, result), "loss": result.loss, "mrr": result.mrr}

    out = {"identity": run(hidden_after(harness, layer, rotated_activation(z, torch.eye(z.shape[1], dtype=z.dtype, device=z.device)))),
           "mean": run(harness.model.update(harness.states.h[layer - 1], z.mean(dim=0, keepdim=True).expand_as(z)))}
    for kind, matrices in rotations(z, generator, draws, top).items():
        out[kind] = [run(hidden_after(harness, layer, rotated_activation(z, rotation))) for rotation in matrices]
    values, _ = torch.linalg.eigh(torch.cov(z.T.double()))
    out["top_variance_share"] = float(values.flip(0)[:top].sum() / values.sum())
    return out


def without_subspace(z: torch.Tensor, axes: torch.Tensor) -> torch.Tensor:
    """``z`` with its variation along ``axes`` (rows, orthonormal) removed: every node gets the mean there, and is unchanged elsewhere."""
    centred = z - z.mean(dim=0, keepdim=True)
    return z - (centred @ axes.T) @ axes


@torch.no_grad()
def layer_removals(harness: Harness, layer: int, top: int = TOP) -> dict:
    """What the model loses, overall and per relation, without a layer's largest directions and without all the others.

    Rotating a subspace asks whether its basis matters. This asks whether its
    content does. ``remove_all`` is the layer's mean ablation, for scale.
    """
    z = harness.states.z[layer]
    axes = principal_axes(z)
    out = {}
    for name, chosen in (("remove_top", axes[:top]), ("remove_rest", axes[top:]), ("remove_all", axes)):
        result = harness.run(layer, without_subspace(z, chosen))
        out[name] = {**compare(harness.reference, result), **result.summary()}
    return out


def summarise(layer: dict) -> dict:
    """Per kind: mean KL from the trained model, the same as a share of the mean ablation's, and the mean change in MRR."""
    scale = layer["mean"]["kl"]
    out = {}
    for kind, runs in layer.items():
        if kind in ("identity", "mean", "top_variance_share"):
            continue
        kl = float(np.mean([r["kl"] for r in runs]))
        out[kind] = {"kl": kl, "share_of_ablation": kl / scale, "mrr_delta": float(np.mean([r["mrr_delta"] for r in runs])),
                     "loss_delta": float(np.mean([r["loss_delta"] for r in runs]))}
    return out


def main(argv: list[str] | None = None) -> None:
    from cleangat.graph_data import load_inputs
    from cleangat.replace import build_harness
    from cleangat.train import pick_device

    parser = argparse.ArgumentParser(description="Apply each layer's nonlinearity in a rotated basis and measure the loss")
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=3, help="random rotations per kind and layer")
    parser.add_argument("--top", type=int, default=TOP, help="how many leading principal directions count as the top")
    parser.add_argument("--num-loss-triples", type=int, default=DEFAULT_LOSS_TRIPLES)
    parser.add_argument("--num-rank-triples", type=int, default=DEFAULT_RANK_TRIPLES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-block-edges", type=int, default=DEFAULT_MAX_BLOCK_EDGES)
    args = parser.parse_args(argv)

    started = time.time()
    device = pick_device(args.device)
    harness, _, info = build_harness(load_inputs(args.inputs_dir), args.checkpoint, device, args.seed, args.num_loss_triples,
                                     args.num_rank_triples, args.max_block_edges)
    print(f"reference loss {info['reference']['loss']:.4f} mrr {info['reference']['mrr']:.4f} ({time.time() - started:.0f}s)", flush=True)
    generator = torch.Generator().manual_seed(args.seed)
    result = {"checkpoint": str(args.checkpoint), "seed": args.seed, "draws": args.draws, "top": args.top,
              "reference": info["reference"], "layers": {}, "summary": {}, "removals": {}}
    for layer in range(1, harness.states.num_layers + 1):
        runs = layer_rotations(harness, layer, generator, args.draws, args.top)
        result["layers"][str(layer)] = runs
        result["summary"][str(layer)] = summarise(runs)
        result["removals"][str(layer)] = layer_removals(harness, layer, args.top)
        print(f"layer {layer}: ablation KL {runs['mean']['kl']:.4f}; " + ", ".join(
            f"{kind} {s['share_of_ablation']:.1%}" for kind, s in result["summary"][str(layer)].items()) + f" ({time.time() - started:.0f}s)", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
