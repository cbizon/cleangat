import numpy as np
import pytest

from cleangat import basis
from cleangat.directions import standardise


@pytest.fixture(scope="module")
def layer():
    """12 channels over 4000 nodes: 3 real directions, one of them set by node type, mixed into the channels."""
    rng = np.random.default_rng(0)
    types = rng.integers(0, 4, 4000)
    typed = np.array([-1.5, -0.5, 0.5, 1.5])[types] + 0.1 * rng.standard_normal(4000)
    sources = np.vstack([3 * typed, 2 * rng.standard_normal(4000), rng.standard_normal(4000)])
    mixing = rng.standard_normal((12, 3))
    return standardise(mixing @ sources + 0.05 * rng.standard_normal((12, 4000))), types, sources


def test_fitted_covariance_gives_each_channel_its_r2_against_type(layer):
    z, types, _ = layer
    fitted = basis.fitted_covariance(z, types, None, basis.reference_gram(types, None))
    means = np.vstack([z[:, types == t].mean(axis=1) for t in range(4)])  # (types, channels)
    by_hand = ((means[types] - 0) ** 2).mean(axis=0)  # variance of the type means; channels have variance 1
    assert np.allclose(np.diag(fitted), by_hand, atol=1e-4)  # channels are float32


def test_text_columns_add_to_the_reference(layer):
    z, types, sources = layer
    text = sources[1:2].T  # one text column carrying the second real direction
    with_text = basis.fitted_covariance(z, types, text, basis.reference_gram(types, text))
    without = basis.fitted_covariance(z, types, None, basis.reference_gram(types, None))
    assert (np.diag(with_text) >= np.diag(without) - 1e-9).all() and np.diag(with_text).mean() > np.diag(without).mean() + 0.05


def test_layer_r2_is_the_same_in_every_basis_and_spread_is_not(layer):
    z, types, _ = layer
    cell = basis.spread(z, types, None, basis.reference_gram(types, None), np.random.default_rng(1), bases=20)
    assert cell["layer_r2"] == pytest.approx(cell["principal_weighted_r2"], abs=1e-6)
    assert cell["principal_sd"] > cell["channel_sd"]  # one direction holds the typed part; the mixed channels share it out
    assert 0 <= cell["channel_sd_above"] <= 1 and len(cell["channel"]) == 12


def test_random_basis_is_orthonormal():
    q = basis.random_basis(9, np.random.default_rng(0))
    assert np.allclose(q @ q.T, np.eye(9))


def test_composition_is_exact_when_fitted_parts_do_not_overlap():
    # Two channels of variance 1, each an even mix of two principal directions with eigenvalues 1.5 and 0.5.
    values, vectors = np.array([1.5, 0.5]), np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
    assert np.allclose(basis.composition(values, vectors, np.array([0.8, 0.2])), [0.75 * 0.8 + 0.25 * 0.2] * 2)


def test_overlap_finds_a_shared_subspace_that_single_directions_miss():
    rng = np.random.default_rng(0)
    sources = rng.standard_normal((4, 6000)) * np.array([[1.2], [1.1], [1.0], [0.9]])  # close eigenvalues: the axes are arbitrary
    noise = lambda: 0.3 * rng.standard_normal((20, 6000))
    a = standardise(rng.standard_normal((20, 4)) @ sources + noise())
    b = standardise(rng.standard_normal((20, 4)) @ sources + noise())
    scores = basis.overlap(b, a, np.random.default_rng(1), sizes=(4,), draws=5)["4"]
    assert scores["subspace"] > 0.8 and scores["subspace"] > scores["best_single"] + 0.1
    assert scores["all_channels"] >= scores["subspace"] - 1e-6
    unrelated = standardise(rng.standard_normal((20, 4)) @ rng.standard_normal((4, 6000)) + noise())
    assert basis.overlap(b, unrelated, np.random.default_rng(1), sizes=(4,), draws=5)["4"]["subspace"] < 0.05


def test_page_and_pairs_cover_every_comparison():
    assert len(basis.pairs()) == 4 * 3 + 2 * 3 + 3
    cell = {"layer_r2": 0.5, "principal_sd": 0.3, "channel_sd": 0.1, "random_basis_sd": 0.1, "random_basis_sd_range": [0.09, 0.11],
            "predicted_correlation": 0.9, "predicted_error": 0.02}
    result = {"spread": {v: {layer: {name: cell for name in basis.REFERENCES} for layer in ("1", "2", "3")} for v in basis.VARIANTS},
              "overlap": [{"what": what, "target": list(t), "predictor": list(p),
                           "sizes": {k: {"best_single": 0.2, "subspace": 0.7, "random_blends": 0.3, "all_channels": 0.9} for k in ("4", "16")}}
                          for what, t, p in basis.pairs()]}
    text = basis.page(result)
    assert "| Plain, trained | 1 | 0.50 | 0.300 | 0.100 | 0.100 (0.090 to 0.110) |" in text
    assert "| Plain, trained, layer 2 | Plain, trained, layer 1 | 0.20 | 0.70 | 0.30 | 0.90 |" in text
    assert "**Trained from untrained, leading 16 directions**" in text
