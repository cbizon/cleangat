import json

import numpy as np
import pytest

from cleangat import directions
from cleangat.directions import alignment, analyse_layer, excess_kurtosis, main, page, participation_ratio, random_blends, spectrum, standardise
from cleangat.features import build_graph_facts
from tests.conftest import write_inputs


def test_participation_ratio_counts_equal_directions():
    assert participation_ratio(np.ones(256)) == pytest.approx(256.0)
    assert participation_ratio(np.array([5.0, 0.0, 0.0])) == pytest.approx(1.0)
    assert participation_ratio(np.array([1.0, 1.0, 0.0, 0.0])) == pytest.approx(2.0)


def test_spectrum_finds_how_many_things_a_layer_is_doing():
    rng = np.random.default_rng(0)
    sources = rng.standard_normal((3, 20000))  # three independent things
    mixing = rng.standard_normal((40, 3))
    z = standardise(mixing @ sources + 0.01 * rng.standard_normal((40, 20000)))  # forty channels that are mixes of them
    values, vectors = spectrum(z)
    assert values[:3].sum() / values.sum() > 0.99 and 1.0 < participation_ratio(values) <= 3.01
    assert np.allclose(vectors.T @ vectors, np.eye(40), atol=1e-8)
    assert np.all(np.diff(values) <= 1e-9)  # largest first
    independent = standardise(rng.standard_normal((40, 20000)))
    assert participation_ratio(spectrum(independent)[0]) > 35


def test_standardise_rejects_a_dead_channel():
    values = np.random.default_rng(0).standard_normal((4, 100))
    z = standardise(values)
    assert np.allclose(z.mean(axis=1), 0, atol=1e-6) and np.allclose(z.std(axis=1), 1, atol=1e-5)
    values[2] = 3.0
    with pytest.raises(ValueError, match="never vary"):
        standardise(values)


def test_excess_kurtosis_separates_selective_units_from_bell_curves():
    rng = np.random.default_rng(0)
    bell = rng.standard_normal(200000)
    selective = np.zeros(200000)
    selective[:2000] = 10.0  # 1% of nodes far out, the rest at zero
    flat = rng.uniform(-1, 1, 200000)
    kurtosis = excess_kurtosis(np.stack([bell, selective, flat]))
    assert abs(kurtosis[0]) < 0.1 and kurtosis[1] > 50 and kurtosis[2] == pytest.approx(-1.2, abs=0.05)


def test_alignment_is_one_for_a_principal_direction_and_low_for_a_blend():
    rng = np.random.default_rng(0)
    z = standardise(rng.standard_normal((30, 5)) @ rng.standard_normal((5, 20000)) + 0.3 * rng.standard_normal((30, 20000)))
    values, vectors = spectrum(z)
    assert alignment(vectors[:, :3].T, values, vectors) == pytest.approx(np.ones(3))
    blends = random_blends(200, 30, rng)
    assert np.allclose(np.linalg.norm(blends, axis=1), 1.0)
    share = alignment(blends, values, vectors)
    assert np.all((share > 0) & (share <= 1)) and np.median(share) < 0.9


def test_analyse_layer_and_page_on_a_small_graph(tmp_path, monkeypatch):
    inputs = write_inputs(tmp_path / "inputs", num_nodes=400, num_edges=4000)
    facts = build_graph_facts(inputs)
    text = np.load(inputs / "text_embeddings.npy")
    rng = np.random.default_rng(0)
    values = rng.standard_normal((12, 3)) @ rng.standard_normal((3, 400)) + 0.2 * rng.standard_normal((12, 400))
    out = analyse_layer(values, facts, text, rng, leading=4, sampled=6, ends=40, listed=20)
    assert 1.0 < out["effective_directions"] < 4.0 and len(out["eigenvalues"]) == 12
    assert set(out["kinds"]) == {"channel", "principal", "blend"}
    assert len(out["kinds"]["channel"]["alignment"]) == 12  # every channel, not only the sampled ones
    assert len(out["kinds"]["principal"]["kurtosis"]) == 4 and len(out["kinds"]["principal"]["likeness"]) == 8  # two poles each
    assert out["kinds"]["principal"]["alignment"] == pytest.approx([1.0] * 4)
    assert len(out["leading"]) == 4 and out["leading"][0]["share"] >= out["leading"][1]["share"]
    assert 0 < out["leading"][0]["high"]["type_share"] <= 1 and len(out["leading"][0]["low"]["examples"]) == 3

    # the page and figures, from a result with every model variant and one layer
    result = {variant: {"1": out} for variant in directions.VARIANTS}
    (tmp_path / "directions.json").write_text(json.dumps(result))
    main([f"--output={tmp_path / 'directions.json'}", f"--docs-dir={tmp_path / 'docs'}"])
    written = (tmp_path / "docs" / "directions.md").read_text()
    assert written == page(json.loads((tmp_path / "directions.json").read_text()))
    assert "| Layer | Plain, trained | Plain, untrained | Residual, trained | Residual, untrained |" in written
    for name in ("directions-spectrum", "directions-kurtosis", "directions-likeness"):
        assert (tmp_path / "docs" / "figures" / f"{name}.png").stat().st_size > 5_000
