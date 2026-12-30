import numpy as np
import pytest

from cleangat import stable
from cleangat.directions import standardise


def _mix(sources, rng, channels=10, noise=0.02):
    return standardise((rng.standard_normal((channels, sources.shape[0])) @ sources
                        + noise * rng.standard_normal((channels, sources.shape[1]))).astype(np.float32))


@pytest.fixture(scope="module")
def runs():
    """Three sets of sources over 6000 nodes: 2 there before training, 3 both seeds learn, 2 only the first seed has."""
    rng = np.random.default_rng(0)
    old, common, mine, theirs = (rng.standard_normal((n, 6000)) for n in (2, 3, 2, 2))
    return {"untrained": _mix(old, rng), "first": _mix(np.vstack([old, common, mine]), rng), "second": _mix(np.vstack([old, common, theirs]), rng)}


def test_fitted_recovers_an_exact_linear_map_and_leaves_an_uncorrelated_residual():
    rng = np.random.default_rng(1)
    predictors = rng.standard_normal((4, 3000)).astype(np.float32)
    noise = rng.standard_normal((2, 3000)).astype(np.float32)
    targets = (rng.standard_normal((2, 4)).astype(np.float32) @ predictors) + noise
    fit = stable.fitted(targets, predictors)
    assert np.abs(stable.cross(targets - fit, predictors)).max() / 3000 < 1e-4  # the residual is orthogonal to the predictors
    assert np.allclose(stable.fitted(fit, predictors), fit, atol=1e-3)  # fitting twice changes nothing


def test_fitted_copes_with_collinear_predictors():
    rng = np.random.default_rng(2)
    base = rng.standard_normal((2, 2000)).astype(np.float32)
    doubled = np.vstack([base, base])  # every predictor appears twice
    assert np.allclose(stable.fitted(base, doubled), base, atol=1e-3)


def test_parts_add_up_and_are_uncorrelated(runs):
    parts = stable.split(runs["first"], runs["untrained"], runs["second"])
    assert np.allclose(sum(parts.values()), runs["first"], atol=1e-4)
    for a, b in (("before", "shared"), ("before", "own"), ("shared", "own")):
        assert np.abs(stable.cross(parts[a], parts[b])).max() / 6000 < 1e-3
    assert sum(v["share"] for v in stable.account(parts).values()) == pytest.approx(1.0)


def test_split_counts_the_sources_each_part_holds(runs):
    accounts = stable.account(stable.split(runs["first"], runs["untrained"], runs["second"]))
    assert [accounts[p]["above_floor"] for p in stable.PARTS] == [2, 3, 2]
    assert all(accounts[p]["share"] > 0.1 for p in stable.PARTS)
    assert accounts["shared"]["effective_directions"] <= 3.01


def test_nothing_is_shared_with_an_unrelated_run_and_everything_with_a_copy(runs):
    rng = np.random.default_rng(3)
    unrelated = _mix(rng.standard_normal((5, 6000)), rng)
    assert stable.account(stable.split(runs["first"], runs["untrained"], unrelated))["shared"]["share"] < 0.01
    assert stable.account(stable.split(runs["first"], runs["untrained"], runs["first"]))["own"]["share"] < 1e-6


def test_strict_reference_stacks_types_text_and_layers():
    types = np.array([0, 2, 1, 2])
    text = np.arange(8, dtype=np.float16).reshape(4, 2)
    layer = np.ones((3, 4), dtype=np.float32)
    reference = stable.strict_reference(types, text, [layer, layer])
    assert reference.shape == (3 + 2 + 6, 4) and reference.dtype == np.float32
    assert reference[:3].sum(axis=0).tolist() == [1, 1, 1, 1] and reference[2].tolist() == [0, 1, 0, 1]
    assert reference[3:5].T.tolist() == text.tolist()


class _Nodes:
    def __init__(self, n):
        self.primary_type = np.arange(n) % 3
        self.type_names = ["Gene", "Disease", "Pathway"]
        self.prefixes = np.array(["NCBIGene", "MONDO", "SMPDB"], dtype=object)[self.primary_type]
        self.names = np.array([f"node|{i}" for i in range(n)], dtype=object)


class _Facts:
    def __init__(self, n):
        self.nodes = _Nodes(n)


def test_describe_and_page(runs, tmp_path):
    from cleangat.basis import reference_gram

    facts = _Facts(6000)
    types = facts.nodes.primary_type
    text = np.random.default_rng(4).standard_normal((6000, 3)).astype(np.float16)
    grams = {"type": reference_gram(types, None), "type and text": reference_gram(types, text)}
    parts = stable.split(runs["first"], runs["untrained"], runs["second"])
    directions = stable.describe(parts, types, text, grams, facts, count=4, ends=50)
    assert len(directions) == 4 and directions[0]["share"] >= directions[1]["share"]
    assert all(0.2 < d["reproduced"] <= 1 + 1e-6 for d in directions[:3])  # the same channels also carry the seed's own sources
    copy = stable.describe(stable.split(runs["first"], runs["untrained"], runs["first"]), types, text, grams, facts, count=2, ends=50)
    assert all(d["reproduced"] == pytest.approx(1.0, abs=1e-4) for d in copy)  # nothing is the seed's own when the other run is a copy
    assert directions[3]["share"] < 1e-3  # and there is no fourth
    assert all(0 <= d["type_r2"] <= d["type_and_text_r2"] + 1e-6 for d in directions[:3])

    accounts = stable.account(parts)
    row = {"model": "plain", "layer": 1, "directions": directions,
           **{key: accounts for key in ("first from second", "second from first", "strict", "other architecture", "no text")}}
    result = {"layers": [row]}
    text_out = stable.page(result)
    share = f"{accounts['shared']['share']:.0%}"
    assert f"| Plain | 1 | Second seed | {accounts['before']['share']:.0%} | {share} |" in text_out
    assert "| Plain | 1 | Stricter | Second seed |" in text_out and "node/" in text_out and "node|" not in text_out
    import matplotlib

    matplotlib.use("Agg")
    stable.figure_parts(result, tmp_path / "parts.png")
    assert (tmp_path / "parts.png").stat().st_size > 0
