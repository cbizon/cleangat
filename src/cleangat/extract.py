"""Write every unit's activation at every node, for one checkpoint.

A unit is (layer, channel). The value written is ``z``: the layer's output
after LayerNorm, when it is on, and before the ELU. ``ELU(z)`` is exact from
``z``, so nothing is lost, and the negative pole stays readable, which is the
point of using ELU rather than ReLU.

Layer 0 is the input projection, not a message-passing layer. It is kept
because attribution runs back into it, but the inventory of units to label is
layers 1..L, i.e. 3 x 256 = 768 for the default model.

Files, per checkpoint:
  - ``layer_{k}.npy``: float32 (channels, nodes), channel-major, so one
    channel across all nodes is a single contiguous ~1.3 MB read and the whole
    file can be memory-mapped.
  - ``final_embeddings.npy``: float32 (nodes, hidden), node-major, what the
    scorer reads.
  - ``channel_stats.npz``: per channel mean, std, min, max and quantiles.
  - ``top_nodes.npz``: for each unit, the nodes where it is most positive and
    most negative, with their values. This is what channel labeling starts
    from, and both poles are kept deliberately.
  - ``manifest.json``: checkpoint, config, shapes and conventions.

Activations come from full neighborhoods (no sampling), so a unit is a
deterministic function of the graph.

Several checkpoints can be given at once, which is the normal case: the
design asks whether channels grow by recursive generalization or absorb
unrelated things, and that needs the trajectory, not one model. Each one gets
a subdirectory named after its checkpoint file, and they share one load of the
inputs and the message graph.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from cleangat.graph_data import build_message_graph, load_inputs, without_nodes
from cleangat.inference import DEFAULT_MAX_BLOCK_EDGES, full_forward
from cleangat.model import GATLinkPredictor, ModelConfig

QUANTILES = (0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999)
DEFAULT_TOP_K = 200


@dataclass
class ChannelSummary:
    stats: dict[str, np.ndarray]
    top_index: np.ndarray
    top_value: np.ndarray
    bottom_index: np.ndarray
    bottom_value: np.ndarray


def summarize_layer(values: torch.Tensor, top_k: int) -> ChannelSummary:
    """Per-channel statistics and extreme nodes for one layer's (nodes, channels)."""
    k = min(top_k, values.shape[0])
    top = values.topk(k, dim=0)
    bottom = values.topk(k, dim=0, largest=False)
    quantiles = torch.quantile(values.float(), torch.tensor(QUANTILES, device=values.device), dim=0)
    stats = {
        "mean": values.mean(dim=0),
        "std": values.std(dim=0),
        "min": values.min(dim=0).values,
        "max": values.max(dim=0).values,
        "frac_positive": (values > 0).float().mean(dim=0),
        **{f"q{q}": quantiles[i] for i, q in enumerate(QUANTILES)},
    }
    return ChannelSummary(
        stats={name: value.cpu().numpy().astype(np.float32) for name, value in stats.items()},
        top_index=top.indices.t().cpu().numpy().astype(np.int32),
        top_value=top.values.t().cpu().numpy().astype(np.float32),
        bottom_index=bottom.indices.t().cpu().numpy().astype(np.int32),
        bottom_value=bottom.values.t().cpu().numpy().astype(np.float32),
    )


def load_model(checkpoint_path: Path, device: torch.device, random_init_seed: int | None = None) -> tuple[GATLinkPredictor, dict]:
    """The checkpoint's model; or, with ``random_init_seed``, its architecture with untrained weights.

    The untrained model is the labelling null: whatever its channels can be
    labelled with, message passing over this graph gives without learning.
    """
    saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if random_init_seed is None:
        model = GATLinkPredictor(ModelConfig(**saved["model_config"])).to(device)
        model.load_state_dict(saved["model_state"])
    else:
        generator_state = torch.get_rng_state()
        torch.manual_seed(random_init_seed)
        model = GATLinkPredictor(ModelConfig(**saved["model_config"])).to(device)
        torch.set_rng_state(generator_state)
    model.eval()
    return model, saved


def excluded_nodes(saved: dict) -> Path | None:
    """The file of nodes a checkpoint's run left out, if it left any out."""
    path = saved["train_config"].get("exclude_nodes")
    return None if path is None else Path(path)


def code_version() -> str | None:
    """The commit staged alongside the package, when stage.sh recorded one.

    ASHE pods have no git and no network, so the staging step writes the
    commit into the tree it copies. Without it there is no way to tell which
    code produced an activation file, and a stale copy on the PVC is
    invisible until a job fails on arguments it doesn't know.
    """
    commit = Path(__file__).resolve().parents[2] / "COMMIT"
    return commit.read_text().strip() if commit.exists() else None


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract(
    inputs_dir: Path,
    checkpoint_path: Path,
    output_dir: Path,
    device: torch.device,
    top_k: int = DEFAULT_TOP_K,
    max_block_edges: int = DEFAULT_MAX_BLOCK_EDGES,
    random_init_seed: int | None = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    model, saved = load_model(checkpoint_path, device, random_init_seed)
    # The layers are read on the graph the model was trained on.
    inputs = without_nodes(load_inputs(inputs_dir), excluded_nodes(saved))
    graph = build_message_graph(inputs.triples["train"], inputs.num_nodes, inputs.num_relations)
    if model.config.in_dim != inputs.feature_dim:
        raise ValueError(f"Checkpoint expects {model.config.in_dim} input features, inputs have {inputs.feature_dim}")

    text = torch.from_numpy(inputs.text).to(device)
    categories = torch.from_numpy(inputs.categories).to(device)
    summaries: dict[int, ChannelSummary] = {}
    layer_files: list[str] = []

    def write_layer(index: int, values: torch.Tensor) -> None:
        name = f"layer_{index}.npy"
        np.save(output_dir / name, values.t().contiguous().cpu().numpy().astype(np.float32))
        layer_files.append(name)
        summaries[index] = summarize_layer(values, top_k)

    embeddings = full_forward(model, text, categories, graph, device, on_layer=write_layer, max_block_edges=max_block_edges)
    np.save(output_dir / "final_embeddings.npy", embeddings.cpu().numpy().astype(np.float32))

    np.savez(
        output_dir / "channel_stats.npz",
        **{f"layer_{layer}_{name}": value for layer, s in summaries.items() for name, value in s.stats.items()},
    )
    np.savez(
        output_dir / "top_nodes.npz",
        **{
            f"layer_{layer}_{name}": getattr(s, name)
            for layer, s in summaries.items()
            for name in ("top_index", "top_value", "bottom_index", "bottom_value")
        },
    )

    manifest = {
        "checkpoint": str(checkpoint_path),
        "epoch": saved.get("epoch") if random_init_seed is None else None,
        "weights": "trained" if random_init_seed is None else f"random initialisation, seed {random_init_seed}",
        "inputs_dir": str(inputs_dir),
        "code_commit": code_version(),
        "nodes_tsv_sha256": file_digest(inputs_dir / "nodes.tsv"),
        "num_nodes": inputs.num_nodes,
        "model_config": saved["model_config"],
        "activation_point": "pre-ELU, post-LayerNorm" if model.config.layernorm else "pre-ELU",
        "layer_0_is": "input projection, not a message-passing layer",
        "units": {"layers": model.config.layers, "channels": model.config.hidden, "total": model.config.layers * model.config.hidden},
        "layer_files": sorted(layer_files),
        "layer_file_layout": "float32 (channels, nodes), channel-major",
        "final_embeddings": "float32 (nodes, hidden), node-major",
        "top_k": top_k,
        "message_graph": {
            "edges": int(len(graph.src)),
            "source": "training edges only, both directions, plus one self-loop per node",
            "num_message_types": graph.num_message_types,
        },
        "quantiles": list(QUANTILES),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Extract unit activations for a checkpoint")
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, nargs="+", help="one or more checkpoints")
    parser.add_argument("--output-dir", type=Path, required=True, help="a subdirectory is made per checkpoint")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--max-block-edges", type=int, default=DEFAULT_MAX_BLOCK_EDGES)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--random-init-seed", type=int, default=None,
                        help="extract from each checkpoint's architecture with untrained weights (the labelling null)")
    args = parser.parse_args(argv)
    from cleangat.train import pick_device

    device = pick_device(args.device)
    if args.random_init_seed is not None and len(args.checkpoint) > 1:
        raise SystemExit("--random-init-seed takes one checkpoint: it reads only the architecture, so several would overwrite each other")
    for checkpoint in args.checkpoint:
        stem = checkpoint.stem if args.random_init_seed is None else f"random_init_seed_{args.random_init_seed}"
        manifest = extract(
            args.inputs_dir, checkpoint, args.output_dir / stem, device, args.top_k, args.max_block_edges, args.random_init_seed
        )
        print(json.dumps({k: v for k, v in manifest.items() if k not in ("quantiles", "layer_files")}), flush=True)


if __name__ == "__main__":
    main()
