"""Blind unit sets: what labellers are given, and the key saying what each unit was.

A labelling pass has to be read against two nulls and a repeat, and none of
them works if the labeller can tell which is which:

- **channel**: a real channel of a trained model, the thing being studied;
- **rotated**: a random direction in a trained layer, each channel counted
  equally. If these label as well as channels, the channel basis is not
  special;
- **random_init**: a channel of the same architecture with untrained weights.
  Whatever labels these is what message passing gives without learning;
- **type_shuffled**: a real channel's values dealt out again at random among
  nodes of the same type. It keeps the channel's average for every node type
  and its spread within each, and nothing else, so its strongest nodes are a
  random draw with the channel's type bias. No rule should describe it
  beyond node type; a labeller who writes one has invented a pattern;
- **principal** and **principal_random_init**: a principal direction of a
  layer, of a trained model or of the untrained one. The k-th is the
  combination of standardised channels along which nodes vary most, after the
  k - 1 before it. A layer's 256 channels amount to a dozen to a few dozen
  independent directions, so these are candidates for what a layer is
  actually doing, where a channel is one mix of them;
- a **duplicate** of a channel, labelled by a second agent, either from the
  same half of the nodes or from the other half.

A blind store is laid out like an activations directory, so every labelling
tool reads it unchanged::

    layer_{k}.npy   float32 (units, nodes); each row one unit, standardised
    flipped.json    {"1": [bool, ...], ...}; true where the labeller is shown
                    the other half of the nodes
    batches.json    [["2:17", ...], ...]; one list per agent

A row's index stands where a channel number would (``label-tool --unit
2:17``). Rows are shuffled, so the index says nothing about the unit, and
values are standardised because the raw scale gives the model away: the plain
model's channels are about twice as wide as the residual model's. The layer
is not hidden; a labeller needs it to know how far a unit can see.

The key is written outside the store. It records each row's kind, model,
source and original mean and standard deviation, which scoring needs to put
a label's prediction back on the unit's own scale for the replacement test.
"""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

KINDS = ("channel", "rotated", "random_init", "type_shuffled", "principal", "principal_random_init")
UNTRAINED = ("random_init", "principal_random_init")  # kinds read from the untrained model's activations


@dataclass(frozen=True)
class Unit:
    layer: int
    index: int  # row in the blind store's layer file
    kind: str  # one of KINDS
    model: str  # architecture name; for random_init, the architecture that was not trained
    channel: int | None = None  # channel, random_init and type_shuffled: the source channel; principal: its rank, 0 the largest
    seed: int | None = None  # rotated: the direction's seed; type_shuffled: the shuffle's
    flipped: bool = False  # the labeller sees the complementary half of the nodes
    duplicate_of: int | None = None  # index, in the same layer, of the unit this repeats
    batch: int | None = None
    mean: float | None = None  # of the source values, before standardising
    std: float | None = None

    @property
    def name(self) -> str:
        return f"{self.layer}:{self.index}"


def layer_count(activations_dir: Path) -> tuple[int, int]:
    """(message-passing layers, channels) of an activations directory; layer_0 is the input projection."""
    layers = len(list(activations_dir.glob("layer_*.npy"))) - 1
    if layers < 1:
        raise ValueError(f"{activations_dir} holds no layer files")
    return layers, np.load(activations_dir / "layer_1.npy", mmap_mode="r").shape[0]


def rotated_direction(values: np.ndarray, seed: int) -> np.ndarray:
    """A random unit direction in a layer, after each channel is standardised. float64 (nodes,).

    ``values`` is (channels, nodes). Without the standardising, a layer whose
    channel scales differ several-fold (the plain model) gives directions that
    are mostly a noisy copy of its few widest channels. Channels are scaled
    one by one rather than whitened jointly: whitening would also give equal
    weight to the lowest-variance principal directions, and a null that is
    hard to label because it is mostly noise would flatter the channels.
    A channel that never varies carries nothing and gets no weight.
    """
    return blend(values, np.random.default_rng(seed).standard_normal(len(values)))


def blend(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """A weighted sum of a layer's standardised channels, the weights scaled to unit length. float64 (nodes,)."""
    weights = np.asarray(weights, dtype=np.float64).copy()
    # one channel at a time: a real layer is (256, 316952) float32, and a float64 copy of all of it is not needed
    mean = np.array([np.asarray(row, dtype=np.float64).mean() for row in values])
    std = np.array([np.asarray(row, dtype=np.float64).std() for row in values])
    weights[std == 0] = 0.0
    weights /= np.linalg.norm(weights)
    z = np.zeros(values.shape[1])
    for weight, centre, spread, row in zip(weights, mean, std, values):
        if weight:
            z += (weight / spread) * (np.asarray(row, dtype=np.float64) - centre)
    return z


@lru_cache(maxsize=4)
def principal_weights(layer_file: str) -> np.ndarray:
    """A layer's principal directions as weights over its standardised channels: (channels, channels), row k the k-th largest.

    They are the eigenvectors of the channels' correlation matrix over all
    nodes. A channel that never varies takes no part. The sign of a direction
    is arbitrary; it is fixed here so that its largest weight is positive, so
    the same file always gives the same unit.
    """
    values = np.load(layer_file).astype(np.float32)
    values -= values.mean(axis=1, keepdims=True)
    std = values.std(axis=1, keepdims=True)
    live = (std > 0).ravel()
    values[live] /= std[live]
    correlation = (values[live] @ values[live].T).astype(np.float64) / values.shape[1]
    _, vectors = np.linalg.eigh(correlation)
    weights = np.zeros((int(live.sum()), len(values)))
    weights[:, live] = vectors[:, ::-1].T
    flip = np.sign(weights[np.arange(len(weights)), np.abs(weights).argmax(axis=1)])
    return weights * flip[:, None]


def _spread(count: int, layers: int) -> list[int]:
    """``count`` layer numbers, as even across layers as it divides."""
    return [1 + i % layers for i in range(count)]


def shuffled_within_type(values: np.ndarray, types: np.ndarray, seed: int) -> np.ndarray:
    """``values`` dealt out again at random among nodes of the same type."""
    rng = np.random.default_rng(seed)
    out = np.empty_like(values)
    for t in np.unique(types):
        members = np.flatnonzero(types == t)
        out[members] = values[rng.permutation(members)]
    return out


def plan(
    models: dict[str, Path], random_init: dict[str, Path], per_stratum: int | None, rotated_per_model: int,
    random_init_per_model: int, duplicate_fraction: float, seed: int, batch_size: int = 8, type_shuffled_per_model: int = 0,
    principal_per_layer: int = 0, principal_random_init_per_layer: int = 0,
) -> list[Unit]:
    """Choose the units, shuffle them into rows, and deal them into batches.

    ``principal_per_layer`` takes the leading principal directions of every
    layer of every trained model, and ``principal_random_init_per_layer`` of
    every untrained one. They are not drawn at random, so asking for them
    leaves every other choice a seed makes unchanged.

    ``per_stratum`` channels are drawn for each layer of each model (all of
    them when it is None). Duplicates are drawn from those channels, half
    repeated on the same half of the nodes and half on the complementary half.
    Batches interleave the models, and a duplicate never shares a batch with
    its original, since a batch is one agent.
    """
    if not 0.0 <= duplicate_fraction < 1.0:
        raise ValueError(f"duplicate_fraction must be in [0, 1), got {duplicate_fraction}")
    missing = sorted(set(random_init) - set(models))
    if missing:
        raise ValueError(f"random-initialisation runs for models that are not being labelled: {missing}")
    rng = np.random.default_rng(seed)
    chosen: list[Unit] = []
    for model, directory in models.items():
        layers, channels = layer_count(directory)
        for layer in range(1, layers + 1):
            picked = range(channels) if per_stratum is None else sorted(rng.choice(channels, per_stratum, replace=False))
            chosen += [Unit(layer, -1, "channel", model, channel=int(c)) for c in picked]
        chosen += [Unit(layer, -1, "rotated", model, seed=int(rng.integers(2**31))) for layer in _spread(rotated_per_model, layers)]
        by_layer = np.bincount(_spread(type_shuffled_per_model, layers), minlength=layers + 1)
        for layer in range(1, layers + 1):
            chosen += [Unit(layer, -1, "type_shuffled", model, channel=int(c), seed=int(rng.integers(2**31)))
                       for c in sorted(rng.choice(channels, by_layer[layer], replace=False))]
    for model, directory in random_init.items():
        layers, channels = layer_count(directory)
        by_layer = np.bincount(_spread(random_init_per_model, layers), minlength=layers + 1)
        for layer in range(1, layers + 1):
            chosen += [Unit(layer, -1, "random_init", model, channel=int(c))
                       for c in sorted(rng.choice(channels, by_layer[layer], replace=False))]
    for kind, sources, count in (("principal", models, principal_per_layer), ("principal_random_init", random_init, principal_random_init_per_layer)):
        for model, directory in sources.items():
            for layer in range(1, layer_count(directory)[0] + 1):
                chosen += [Unit(layer, -1, kind, model, channel=k) for k in range(count)]

    real = [i for i, unit in enumerate(chosen) if unit.kind == "channel"]
    repeats = rng.choice(real, round(duplicate_fraction * len(real)), replace=False)
    same_half = len(repeats) // 2
    copies = [(int(i), position >= same_half) for position, i in enumerate(repeats)]  # (original, flipped)

    # rows: shuffle within each layer, so an index carries nothing
    slots = list(range(len(chosen))) + [original for original, _ in copies]
    is_copy = [None] * len(chosen) + copies
    row: dict[int, int] = {}  # position in ``slots`` -> index in its layer
    for layer in sorted({unit.layer for unit in chosen}):
        positions = [p for p, source in enumerate(slots) if chosen[source].layer == layer]
        for index, p in enumerate(rng.permutation(positions)):
            row[int(p)] = index
    units = []
    for p, source in enumerate(slots):
        unit = replace(chosen[source], index=row[p])
        if is_copy[p] is not None:
            unit = replace(unit, flipped=is_copy[p][1], duplicate_of=row[source])
        units.append(unit)
    return _deal(units, batch_size, rng)


def _deal(units: list[Unit], batch_size: int, rng: np.random.Generator) -> list[Unit]:
    """Batches that interleave the models and keep a duplicate away from its original."""
    by_model: dict[str, list[Unit]] = {}
    for unit in units:
        by_model.setdefault(unit.model, []).append(unit)
    queues = [[group[i] for i in rng.permutation(len(group))] for group in by_model.values()]
    order = []
    while any(queues):
        order += [queue.pop() for queue in queues if queue]
    batch = [i // batch_size for i in range(len(order))]

    def partner(unit: Unit) -> tuple[int, int] | None:
        return None if unit.duplicate_of is None else (unit.layer, unit.duplicate_of)

    where = {(unit.layer, unit.index): i for i, unit in enumerate(order)}
    for i, unit in enumerate(order):
        if partner(unit) is None or batch[where[partner(unit)]] != batch[i]:
            continue
        # swap with a unit of the same model, in another batch, that the swap would not pair up either
        for j, other in enumerate(order):
            if other.model != unit.model or batch[j] == batch[i] or partner(other) is not None:
                continue
            if any(partner(o) == (other.layer, other.index) for o in order):
                continue
            order[i], order[j] = other, unit
            where[(unit.layer, unit.index)], where[(other.layer, other.index)] = j, i
            break
        else:
            raise ValueError(f"cannot keep the duplicate {unit.name} out of its original's batch; use more units or smaller batches")
    return [replace(unit, batch=batch[i]) for i, unit in enumerate(order)]


def source_values(unit: Unit, models: dict[str, Path], random_init: dict[str, Path], types: np.ndarray | None = None) -> np.ndarray:
    """A unit's values at every node, on its own scale. float64 (nodes,). ``types`` is each node's primary type, for type_shuffled."""
    directory = (random_init if unit.kind in UNTRAINED else models)[unit.model]
    layer = np.load(directory / f"layer_{unit.layer}.npy", mmap_mode="r")
    if unit.kind == "rotated":
        return rotated_direction(layer, unit.seed)
    if unit.kind in ("principal", "principal_random_init"):
        return blend(layer, principal_weights(str(directory / f"layer_{unit.layer}.npy"))[unit.channel])
    values = np.asarray(layer[unit.channel], dtype=np.float64)
    if unit.kind == "type_shuffled":
        if types is None:
            raise ValueError("a type_shuffled unit needs every node's primary type")
        return shuffled_within_type(values, types, unit.seed)
    return values


def materialise(units: list[Unit], models: dict[str, Path], random_init: dict[str, Path], out_dir: Path,
                types: np.ndarray | None = None) -> list[Unit]:
    """Write the blind store; returns the units with their source mean and standard deviation filled in."""
    out_dir.mkdir(parents=True, exist_ok=True)
    done = []
    flipped: dict[str, list[bool]] = {}
    for layer in sorted({unit.layer for unit in units}):
        rows = sorted((unit for unit in units if unit.layer == layer), key=lambda unit: unit.index)
        if [unit.index for unit in rows] != list(range(len(rows))):
            raise ValueError(f"layer {layer} rows are not 0..{len(rows) - 1}")
        first = source_values(rows[0], models, random_init, types)
        store = np.lib.format.open_memmap(out_dir / f"layer_{layer}.npy", mode="w+", dtype=np.float32, shape=(len(rows), len(first)))
        for unit in rows:
            z = first if unit is rows[0] else source_values(unit, models, random_init, types)
            mean, std = float(z.mean()), float(z.std())
            if std == 0:
                raise ValueError(f"unit {unit.name} ({unit.kind} {unit.model} {unit.channel}) never varies; it cannot be labelled")
            store[unit.index] = (z - mean) / std
            done.append(replace(unit, mean=mean, std=std))
        store.flush()
        flipped[str(layer)] = [unit.flipped for unit in rows]
    (out_dir / "flipped.json").write_text(json.dumps(flipped) + "\n")
    batches: dict[int, list[str]] = {}
    for unit in sorted(done, key=lambda unit: (unit.batch, unit.layer, unit.index)):
        batches.setdefault(unit.batch, []).append(unit.name)
    (out_dir / "batches.json").write_text(json.dumps([batches[b] for b in sorted(batches)], indent=1) + "\n")
    return done


def load_flipped(activations_dir: Path) -> dict[tuple[int, int], bool]:
    """Which units of a blind store are shown the complementary half; empty for an ordinary activations directory."""
    path = activations_dir / "flipped.json"
    if not path.exists():
        return {}
    return {(int(layer), index): bool(flag) for layer, flags in json.loads(path.read_text()).items() for index, flag in enumerate(flags)}


def write_key(path: Path, units: list[Unit], settings: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**settings, "units": [asdict(unit) for unit in units]}, indent=1) + "\n")


def load_key(path: Path) -> dict[tuple[int, int], Unit]:
    return {(entry["layer"], entry["index"]): Unit(**entry) for entry in json.loads(path.read_text())["units"]}


def _named_paths(pairs: list[str], what: str) -> dict[str, Path]:
    out = {}
    for pair in pairs:
        name, _, path = pair.partition("=")
        if not name or not path:
            raise SystemExit(f"{what} takes NAME=DIRECTORY, got {pair!r}")
        if name in out:
            raise SystemExit(f"{what} {name} is given twice")
        out[name] = Path(path)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a blind unit store for labelling, and its key")
    parser.add_argument("--model", action="append", required=True, metavar="NAME=DIR", help="a trained model's activations; repeat per model")
    parser.add_argument("--random-init", action="append", default=[], metavar="NAME=DIR",
                        help="the same architecture's activations with untrained weights (extract --random-init-seed)")
    parser.add_argument("--per-stratum", type=int, default=None, help="channels per layer per model; omit for every channel")
    parser.add_argument("--rotated-per-model", type=int, required=True)
    parser.add_argument("--random-init-per-model", type=int, required=True)
    parser.add_argument("--type-shuffled-per-model", type=int, default=0,
                        help="real channels with their values shuffled among nodes of the same type; needs --inputs-dir")
    parser.add_argument("--inputs-dir", type=Path, default=None, help="the GAT inputs, for node types")
    parser.add_argument("--principal-per-layer", type=int, default=0, help="leading principal directions of each layer of each trained model")
    parser.add_argument("--principal-random-init-per-layer", type=int, default=0,
                        help="the same for each untrained model given with --random-init")
    parser.add_argument("--duplicate-fraction", type=float, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="the blind store, which labellers read")
    parser.add_argument("--key", type=Path, required=True, help="where the key goes; must be outside --out-dir")
    args = parser.parse_args(argv)

    if args.out_dir.resolve() in args.key.resolve().parents:
        raise SystemExit("the key must not be inside the blind store: labellers read that directory")
    models, random_init = _named_paths(args.model, "--model"), _named_paths(args.random_init, "--random-init")
    if (args.random_init_per_model or args.principal_random_init_per_layer) and not random_init:
        raise SystemExit("untrained units need --random-init activations")
    types = None
    if args.type_shuffled_per_model:
        if args.inputs_dir is None:
            raise SystemExit("--type-shuffled-per-model needs --inputs-dir, for node types")
        from cleangat.features import load_node_table

        types = load_node_table(args.inputs_dir).primary_type
    units = plan(models, random_init, args.per_stratum, args.rotated_per_model, args.random_init_per_model,
                 args.duplicate_fraction, args.seed, args.batch_size, args.type_shuffled_per_model,
                 args.principal_per_layer, args.principal_random_init_per_layer)
    units = materialise(units, models, random_init, args.out_dir, types)
    write_key(args.key, units, {
        "seed": args.seed, "models": {k: str(v) for k, v in models.items()},
        "random_init": {k: str(v) for k, v in random_init.items()},
    })
    counts = {kind: sum(unit.kind == kind and unit.duplicate_of is None for unit in units) for kind in KINDS}
    counts["duplicates"] = sum(unit.duplicate_of is not None for unit in units)
    print(json.dumps({"units": len(units), **counts, "batches": max(unit.batch for unit in units) + 1}), flush=True)


if __name__ == "__main__":
    main()
