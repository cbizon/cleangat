import numpy as np
import pytest
import torch
from torch.nn import functional as F

from cleangat.sae import SAEConfig, encode, load_sae, main, save_sae, train_sae, unit_length


def planted(rows=4000, dim=16, directions=24, active=2, seed=0):
    """Rows that are sums of a few of more directions than there are dimensions."""
    generator = torch.Generator().manual_seed(seed)
    dictionary = F.normalize(torch.randn(directions, dim, generator=generator), dim=1)
    code = torch.zeros(rows, directions).scatter(1, torch.rand(rows, directions, generator=generator).topk(active, dim=1).indices, 1 + torch.rand(rows, active, generator=generator))
    return code @ dictionary, dictionary


def test_planted_directions_are_recovered():
    x, dictionary = planted()
    sae, log = train_sae(x, SAEConfig(features=48, k=2, steps=1500, batch_size=512, learning_rate=3e-3, k_aux=8, dead_after=50))
    assert log[-1]["unexplained"] < 0.15
    found = (F.normalize(sae.decoder.detach(), dim=1) @ dictionary.T).max(dim=0).values
    assert float(found.median()) > 0.95


def test_codes_are_sparse_positive_and_rebuild_the_rows():
    x, _ = planted(rows=300)
    config = SAEConfig(features=32, k=3, steps=60, batch_size=100)
    sae, _ = train_sae(x, config)
    code, rebuilt = encode(sae, x, batch=64)
    assert code.shape == (300, 32) and np.diff(code.indptr).max() <= 3 and code.data.min() > 0
    np.testing.assert_allclose(sae.bias.detach().numpy() + code @ sae.decoder.detach().numpy(), rebuilt.numpy(), atol=1e-4)
    np.testing.assert_allclose(sae.decoder.detach().norm(dim=1).numpy(), 1, atol=1e-5)


def test_no_steps_leaves_the_random_start(tmp_path):
    x, _ = planted(rows=200)
    config = SAEConfig(features=8, k=2, steps=0, batch_size=50)
    first, log = train_sae(x, config)
    second, _ = train_sae(x, config)
    assert log == [] and torch.equal(first.decoder, second.decoder) and torch.equal(first.decoder, first.encoder)
    save_sae(first, config, log, {"checkpoint": "c"}, tmp_path / "s.pt")
    loaded, saved = load_sae(tmp_path / "s.pt")
    assert torch.equal(loaded.decoder, first.decoder) and saved["settings"]["checkpoint"] == "c"


def test_bad_inputs_are_refused(tmp_path):
    with pytest.raises(ValueError, match="zero vector"):
        unit_length(torch.zeros(2, 3))
    torch.save({"kind": "kge"}, tmp_path / "k.pt")
    with pytest.raises(ValueError, match="not a sparse autoencoder"):
        load_sae(tmp_path / "k.pt")
    with pytest.raises(FileExistsError):
        main(["--checkpoint", str(tmp_path / "none.pt"), "--output", str(tmp_path / "k.pt")])


def test_training_can_be_restricted_to_some_nodes(tmp_path):
    from cleangat.kge import build_kge

    config = {"model": "distmult", "num_nodes": 50, "num_relations": 3, "dim": 6, "margin": 9.0, "node_init": None}
    torch.manual_seed(0)
    torch.save({"kind": "kge", "model_state": build_kge(**config).state_dict(), "model_config": config}, tmp_path / "c.pt")
    np.save(tmp_path / "rows.npy", np.arange(0, 50, 2))
    main(["--checkpoint", str(tmp_path / "c.pt"), "--output", str(tmp_path / "s.pt"), "--train-nodes", str(tmp_path / "rows.npy"), "--features", "4", "--k", "1", "--steps", "3", "--batch-size", "10"])
    assert load_sae(tmp_path / "s.pt")[1]["settings"]["rows"] == 25
