import json

import numpy as np
import pytest

from cleangat import random_features


def _real(rows=500, columns=16, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((rows, columns)) * rng.uniform(0.5, 3.0, (rows, 1))).astype(np.float16)


def test_random_embeddings_keep_the_scale_and_nothing_else():
    real = _real()
    noise = random_features.random_embeddings(real, seed=0, chunk=128)
    assert noise.shape == real.shape and noise.dtype == real.dtype
    lengths = np.linalg.norm(noise.astype(np.float32), axis=1)
    mean_real = np.linalg.norm(real.astype(np.float32), axis=1).mean()
    assert np.allclose(lengths, mean_real, rtol=2e-3)  # every row the same length: float16 rounding only
    assert abs(np.corrcoef(noise.astype(np.float32).ravel(), real.astype(np.float32).ravel())[0, 1]) < 0.05
    assert np.array_equal(noise, random_features.random_embeddings(real, seed=0, chunk=128))
    assert not np.array_equal(noise, random_features.random_embeddings(real, seed=1, chunk=128))


def test_chunking_does_not_change_the_scale():
    real = _real()
    a = np.linalg.norm(random_features.random_embeddings(real, 0, chunk=64).astype(np.float32), axis=1).mean()
    b = np.linalg.norm(random_features.random_embeddings(real, 0, chunk=10_000).astype(np.float32), axis=1).mean()
    assert a == pytest.approx(b, rel=1e-3)


def test_build_copies_everything_but_the_text(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    np.save(source / "text_embeddings.npy", _real())
    (source / "text_embeddings.json").write_text('{"model": "real"}')
    (source / "nodes.tsv").write_text("id\tname\nA\ta\n")
    np.save(source / "node_categories.npy", np.ones((500, 3), dtype=np.uint8))
    target = tmp_path / "random"
    info = random_features.build(source, target, seed=3)
    assert sorted(p.name for p in target.iterdir()) == ["node_categories.npy", "nodes.tsv", "text_embeddings.json", "text_embeddings.npy"]
    assert (target / "nodes.tsv").read_text() == (source / "nodes.tsv").read_text()
    assert not np.array_equal(np.load(target / "text_embeddings.npy"), np.load(source / "text_embeddings.npy"))
    assert info["random"] is True and info["seed"] == 3 and json.loads((target / "text_embeddings.json").read_text()) == info
    with pytest.raises(FileExistsError):
        random_features.build(source, target, seed=3)
