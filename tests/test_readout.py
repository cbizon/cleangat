import json

import numpy as np

from cleangat import readout


def test_layer_readout_counts_directions_and_finds_the_ends():
    rng = np.random.default_rng(0)
    source = rng.standard_normal(500)
    source[:40] += 6  # nodes 0-39 sit at one end of the one real direction
    values = np.outer(rng.standard_normal(12), source) + 0.05 * rng.standard_normal((12, 500))
    kept = np.arange(500)
    out = readout.layer_readout(values, kept, leading=1, ends=40)
    assert out["effective_directions"] < 1.5 and out["top_share"] > 0.99
    assert set(range(40)) in (set(out["leading"][0]["high"]), set(out["leading"][0]["low"]))
    restricted = readout.layer_readout(values, np.arange(40, 500), leading=1, ends=20)
    assert min(restricted["leading"][0]["high"] + restricted["leading"][0]["low"]) >= 40  # indices stay global


def test_cli_reads_every_layer_of_every_directory(tmp_path):
    rng = np.random.default_rng(0)
    for run in ("a", "b"):
        (tmp_path / run).mkdir()
        for layer in (1, 2):
            np.save(tmp_path / run / f"layer_{layer}.npy", rng.standard_normal((6, 80)).astype(np.float32))
    np.save(tmp_path / "out.npy", np.arange(10))
    readout.main(["--activations", str(tmp_path / "a"), str(tmp_path / "b"), "--exclude-nodes", str(tmp_path / "out.npy"),
                  "--layers", "1", "2", "--output", str(tmp_path / "r.json")])
    result = json.loads((tmp_path / "r.json").read_text())
    assert set(result) == {str(tmp_path / "a"), str(tmp_path / "b")} and set(result[str(tmp_path / "a")]) == {"1", "2"}
    assert min(result[str(tmp_path / "a")]["1"]["leading"][0]["high"]) >= 10
