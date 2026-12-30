"""A label-free readout of a run's layers, small enough to bring back from the cluster.

For each layer of each activation directory: how many effective directions
it has, how much of its variation the 16 largest hold, and which nodes sit
at each end of its three largest directions. A layer file is about 325 MB;
this writes a few hundred kilobytes, and what the end nodes are is worked
out locally from their indices.

``--exclude-nodes`` restricts everything to the other nodes. A run trained
without those nodes leaves them connected to nothing, so their activations
say nothing about the model, and a run trained with them has to be read over
the same nodes to be compared.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.directions import participation_ratio, spectrum, standardise

TOP = 16


def layer_readout(values: np.ndarray, kept: np.ndarray, leading: int = 3, ends: int = 2000) -> dict:
    """``values`` is (channels, nodes); ``kept`` the global indices of the nodes to read it over."""
    z = standardise(values[:, kept])
    eigenvalues, vectors = spectrum(z)
    out = {"effective_directions": participation_ratio(eigenvalues), "top_share": float(eigenvalues[:TOP].sum() / eigenvalues.sum()), "leading": []}
    for k in range(leading):
        order = np.argsort(-(vectors[:, k].astype(np.float32) @ z))
        out["leading"].append({"share": float(eigenvalues[k] / eigenvalues.sum()),
                               "high": kept[order[:ends]].tolist(), "low": kept[order[::-1][:ends]].tolist()})
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Effective directions and the ends of the largest directions, per layer")
    parser.add_argument("--activations", type=Path, required=True, nargs="+", help="directories holding layer_{k}.npy")
    parser.add_argument("--exclude-nodes", type=Path, default=None)
    parser.add_argument("--layers", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = {}
    for directory in args.activations:
        result[str(directory)] = {}
        for layer in args.layers:
            values = np.load(directory / f"layer_{layer}.npy")
            kept = np.ones(values.shape[1], dtype=bool)
            if args.exclude_nodes is not None:
                kept[np.load(args.exclude_nodes)] = False
            result[str(directory)][str(layer)] = layer_readout(values, np.flatnonzero(kept))
            print(f"read {directory} layer {layer}", flush=True)
    args.output.write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
