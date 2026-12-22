"""A copy of a GAT inputs directory with the text embeddings replaced by noise.

The control for "how much of what the layers hold comes from the text". Each
node keeps its category flags and its edges, and gets a fixed random vector
where its SapBERT embedding was. The vector still tells nodes apart, like a
frozen random embedding table, so a model can still memorise a node; what it
loses is everything the text said about which nodes are alike.

Every random vector is scaled to the mean length of the real embeddings, so
the model's input layer sees the same scale and nothing about a node's text
survives, not even how long its embedding was.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

TEXT_FILE = "text_embeddings.npy"


def random_embeddings(real: np.ndarray, seed: int, chunk: int = 32768) -> np.ndarray:
    """Noise with the shape and dtype of ``real``: each row a random direction, all rows the mean length of the real rows."""
    rng = np.random.default_rng(seed)
    total = sum(float(np.linalg.norm(np.asarray(real[start:start + chunk], dtype=np.float32), axis=1).sum()) for start in range(0, len(real), chunk))
    length = total / len(real)
    out = np.empty(real.shape, dtype=real.dtype)
    for start in range(0, len(real), chunk):
        block = rng.standard_normal((min(chunk, len(real) - start), real.shape[1]), dtype=np.float32)
        out[start:start + chunk] = (block * (length / np.linalg.norm(block, axis=1, keepdims=True))).astype(real.dtype)
    return out


def build(inputs_dir: Path, output_dir: Path, seed: int) -> dict:
    if output_dir.exists():
        raise FileExistsError(output_dir)
    real = np.load(inputs_dir / TEXT_FILE, mmap_mode="r")
    output_dir.mkdir(parents=True)
    for path in sorted(inputs_dir.iterdir()):
        if path.name not in (TEXT_FILE, "text_embeddings.json"):
            shutil.copy2(path, output_dir / path.name)
    noise = random_embeddings(real, seed)
    np.save(output_dir / TEXT_FILE, noise)
    info = {"model": None, "random": True, "seed": seed, "source": str(inputs_dir), "dtype": str(noise.dtype), "shape": list(noise.shape),
            "row_length": float(np.linalg.norm(noise[:1000].astype(np.float32), axis=1).mean())}
    (output_dir / "text_embeddings.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Copy GAT inputs with the text embeddings replaced by fixed random vectors")
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    print(json.dumps(build(args.inputs_dir, args.output_dir, args.seed), indent=2))


if __name__ == "__main__":
    main()
