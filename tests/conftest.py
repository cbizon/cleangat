"""A small synthetic input set, in the layout build-gat-inputs writes."""

import numpy as np
import pytest

NUM_NODES = 60
NUM_RELATIONS = 4
TEXT_DIM = 8
NUM_CATEGORIES = 5


def write_inputs(directory, num_nodes=NUM_NODES, num_relations=NUM_RELATIONS, num_edges=600, seed=0):
    """Write text_embeddings.npy, node_categories.npy, edges.npz and nodes.tsv."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    np.save(directory / "text_embeddings.npy", rng.standard_normal((num_nodes, TEXT_DIM)).astype(np.float16))
    np.save(directory / "node_categories.npy", (rng.random((num_nodes, NUM_CATEGORIES)) > 0.6).astype(np.uint8))

    src = rng.integers(0, num_nodes, num_edges)
    dst = rng.integers(0, num_nodes, num_edges)
    rel = rng.integers(0, num_relations, num_edges)
    keep = src != dst
    src, dst, rel = src[keep], dst[keep], rel[keep]
    # every relation must appear, so RelationPools can corrupt it
    src = np.concatenate([src, np.arange(num_relations)])
    dst = np.concatenate([dst, np.arange(num_relations) + num_relations])
    rel = np.concatenate([rel, np.arange(num_relations)])
    key = np.unique((src.astype(np.int64) * num_relations + rel) * num_nodes + dst)
    src = (key // num_nodes // num_relations).astype(np.int32)
    rel = ((key // num_nodes) % num_relations).astype(np.int32)
    dst = (key % num_nodes).astype(np.int32)

    lo, hi = np.minimum(src, dst).astype(np.int64), np.maximum(src, dst).astype(np.int64)
    pairs, inverse = np.unique(lo * num_nodes + hi, return_inverse=True)
    pair_split = np.zeros(len(pairs), dtype=np.uint8)
    order = rng.permutation(len(pairs))
    tenth = max(len(pairs) // 10, 1)
    pair_split[order[:tenth]] = 1
    pair_split[order[tenth : 2 * tenth]] = 2
    np.savez(directory / "edges.npz", src=src, dst=dst, edge_type=rel, split=pair_split[inverse])
    (directory / "nodes.tsv").write_text("index\tid\n" + "".join(f"{i}\tN:{i}\n" for i in range(num_nodes)))
    return directory


@pytest.fixture
def inputs_dir(tmp_path):
    return write_inputs(tmp_path / "inputs")


@pytest.fixture
def checkpoint(inputs_dir, tmp_path):
    """A 3-layer, 8-channel model trained for one epoch on the synthetic inputs."""
    from cleangat.train import TrainConfig, train

    output = tmp_path / "run"
    train(
        TrainConfig(
            inputs_dir=inputs_dir, output_dir=output, epochs=1, batch_size=64, hidden=8, heads=2, layers=3,
            fanouts=[3, 2, 2], eval_every=0, max_block_edges=50, device="cpu",
        )
    )
    return output / "checkpoint_epoch_0001.pt"
