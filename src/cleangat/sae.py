"""A sparse autoencoder over DistMult's node vectors, or over one layer of a GAT.

If single positions turn out to be mixtures, the vectors may still be sums of
a few readable directions out of a larger set. A TopK autoencoder looks for
them: it rewrites each node's vector as a constant plus at most ``k`` of
``features`` learned directions, each with a positive amount.

    a = the k largest of  E (x - b),  negatives set to 0
    x is rebuilt as  b + a D,          rows of D of unit length

**What goes in.** Positions are first scaled to equal size (``normalise``), then
every node's vector to length 1, and the length is put back after rebuilding.
A hub's vector is up to 100 times longer than a leaf's, and without this the
squared error would be mostly about hubs. The length of a vector scales all of
its scores by one number, so it says nothing about what the node is like.

**A GAT layer** (``--layer``) is read the same way: each channel takes the place
of a position and is scaled to the same size over nodes, then every node's
values to length 1.

**Near-duplicates.** Every node counts once in the loss, so a family of 10,000
copies counts 10,000 times. ``--train-nodes`` restricts training to some nodes,
such as one per near-duplicate family. Every node is encoded either way.

**The control.** ``--steps 0`` keeps the random starting directions: whatever such
an autoencoder's features line up with, training it did not find.

**Features that die.** With a hard top-k some features stop being used. The
usual remedy is added: the error left over is also fitted, with a small weight,
by the ``k_aux`` best features among those unused for ``dead_after`` steps.
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from torch.nn import functional as F

from cleangat.distmult_vectors import load_vectors, normalise


@dataclass
class SAEConfig:
    features: int = 1024
    k: int = 32
    steps: int = 8000
    batch_size: int = 4096
    learning_rate: float = 1e-3
    k_aux: int = 64
    aux_weight: float = 1 / 32
    dead_after: int = 200
    seed: int = 0


class SparseAutoencoder(torch.nn.Module):
    def __init__(self, dim: int, features: int, k: int, generator: torch.Generator):
        super().__init__()
        directions = F.normalize(torch.randn(features, dim, generator=generator), dim=1)
        self.k = k
        self.decoder = torch.nn.Parameter(directions)
        self.encoder = torch.nn.Parameter(directions.clone())
        self.threshold = torch.nn.Parameter(torch.zeros(features))
        self.bias = torch.nn.Parameter(torch.zeros(dim))

    def activations(self, x: torch.Tensor) -> torch.Tensor:
        """Every feature's value before the top k are chosen."""
        return (x - self.bias) @ self.encoder.T + self.threshold

    def sparse_code(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The k largest activations of each row and which features they belong to, negatives at 0."""
        values, index = self.activations(x).topk(self.k, dim=1)
        return values.clamp(min=0), index

    def rebuild(self, values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        return self.bias + combine(values, index, self.decoder)


def combine(values: torch.Tensor, index: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """Each row's sum of the ``directions`` it names, weighted by ``values``."""
    code = torch.zeros(len(values), len(directions), dtype=values.dtype).scatter(1, index, values)
    return code @ directions


def unit_length(nodes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Every node's vector at length 1, and the lengths."""
    length = nodes.norm(dim=1, keepdim=True)
    if (length == 0).any():
        raise ValueError(f"{int((length == 0).sum())} nodes have a zero vector")
    return nodes / length, length


def layer_vectors(layer: Path) -> torch.Tensor:
    """A GAT layer's values from ``cleangat.extract``, (nodes, channels), every channel's root mean square over nodes equal to 1, as ``normalise`` leaves DistMult's positions."""
    values = torch.from_numpy(np.load(layer)).float()
    if values.ndim != 2:
        raise ValueError(f"{layer} is not a layer's values: its shape is {tuple(values.shape)}")
    return normalise(values.T, torch.ones(1, len(values)))[0]


def scaled_vectors(checkpoint: Path | None, layer: Path | None) -> torch.Tensor:
    """What an autoencoder is trained on, before every node is brought to length 1: a DistMult checkpoint's vectors or a GAT layer's values."""
    if (checkpoint is None) == (layer is None):
        raise ValueError("an autoencoder reads a DistMult checkpoint or a GAT layer, one of the two")
    return layer_vectors(layer) if checkpoint is None else normalise(*load_vectors(checkpoint))[0]


def train_sae(x: torch.Tensor, config: SAEConfig) -> tuple[SparseAutoencoder, list[dict]]:
    """Fit an autoencoder to the rows of ``x``."""
    generator = torch.Generator().manual_seed(config.seed)
    sae = SparseAutoencoder(x.shape[1], config.features, config.k, generator)
    with torch.no_grad():
        sae.bias.copy_(x.mean(dim=0))
    spread = float((x - x.mean(dim=0)).square().sum(dim=1).mean())
    optimiser = torch.optim.Adam(sae.parameters(), lr=config.learning_rate)
    # hold the rate, then let it fall to nothing over the last fifth
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda step: min(1.0, (config.steps - step) / max(0.2 * config.steps, 1)))
    idle = torch.zeros(config.features)
    log, started = [], time.time()
    order, at = torch.randperm(len(x), generator=generator), 0
    for step in range(config.steps):
        if at + config.batch_size > len(order):
            order, at = torch.randperm(len(x), generator=generator), 0
        batch = x[order[at:at + config.batch_size]]
        at += config.batch_size
        every = sae.activations(batch)
        values, index = every.topk(sae.k, dim=1)
        values = values.clamp(min=0)
        error = batch - sae.rebuild(values, index)
        loss = error.square().sum(dim=1).mean() / spread
        idle += 1
        idle[index[values > 0].unique()] = 0
        dead = idle > config.dead_after
        total = loss
        if dead.any():
            count = min(config.k_aux, int(dead.sum()))
            spare, which = every.masked_fill(~dead, float("-inf")).topk(count, dim=1)
            total = loss + config.aux_weight * (error.detach() - combine(spare.clamp(min=0), which, sae.decoder)).square().sum(dim=1).mean() / spread
        optimiser.zero_grad(set_to_none=True)
        total.backward()
        optimiser.step()
        schedule.step()
        with torch.no_grad():
            sae.decoder.copy_(F.normalize(sae.decoder, dim=1))
        if (step + 1) % 500 == 0 or step + 1 == config.steps:
            log.append({"step": step + 1, "unexplained": float(loss), "dead": int(dead.sum()), "seconds": round(time.time() - started, 1)})
            print(json.dumps(log[-1]), flush=True)
    return sae, log


@torch.no_grad()
def encode(sae: SparseAutoencoder, x: torch.Tensor, batch: int = 8192) -> tuple[sparse.csr_matrix, torch.Tensor]:
    """Every node's activations as a sparse (nodes, features) matrix, and the rebuilt vectors."""
    values, index, rebuilt = [], [], []
    for start in range(0, len(x), batch):
        v, i = sae.sparse_code(x[start:start + batch])
        values.append(v)
        index.append(i)
        rebuilt.append(sae.rebuild(v, i))
    v, i = torch.cat(values).numpy(), torch.cat(index).numpy()
    code = sparse.csr_matrix((v.ravel(), i.ravel(), np.arange(0, v.size + 1, v.shape[1])), shape=(len(x), sae.decoder.shape[0]))
    code.eliminate_zeros()
    code.sort_indices()
    return code, torch.cat(rebuilt)


def save_sae(sae: SparseAutoencoder, config: SAEConfig, log: list[dict], settings: dict, path: Path) -> None:
    torch.save({"kind": "sae", "state": sae.state_dict(), "config": asdict(config), "log": log, "settings": settings}, path)


def load_sae(path: Path) -> tuple[SparseAutoencoder, dict]:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("kind") != "sae":
        raise ValueError(f"{path} is not a sparse autoencoder")
    config = saved["config"]
    sae = SparseAutoencoder(saved["state"]["bias"].shape[0], config["features"], config["k"], torch.Generator().manual_seed(config["seed"]))
    sae.load_state_dict(saved["state"])
    return sae, saved


def main(argv: list[str] | None = None) -> None:
    defaults = SAEConfig()
    parser = argparse.ArgumentParser(description="Train a TopK sparse autoencoder on a DistMult checkpoint's node vectors, or on a GAT layer's values")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="a DistMult checkpoint or run folder")
    source.add_argument("--layer", type=Path, help="a GAT layer's values as cleangat.extract writes them, (channels, nodes)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-nodes", type=Path, default=None, help="a .npy of node indices to train on; every node by default")
    for name, value in asdict(defaults).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists")
    config = SAEConfig(**{name: getattr(args, name) for name in asdict(defaults)})
    torch.set_flush_denormal(True)
    x, _ = unit_length(scaled_vectors(args.checkpoint, args.layer))
    if args.train_nodes is not None:
        x = x[torch.as_tensor(np.load(args.train_nodes))]
    sae, log = train_sae(x, config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_sae(sae, config, log, {"checkpoint": None if args.checkpoint is None else str(args.checkpoint), "layer": None if args.layer is None else str(args.layer), "train_nodes": None if args.train_nodes is None else str(args.train_nodes), "rows": len(x)}, args.output)


if __name__ == "__main__":
    main()
