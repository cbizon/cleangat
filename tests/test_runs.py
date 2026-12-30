import numpy as np

from cleangat import runs
from cleangat.directions import standardise


def _mixed(sources, rng, channels=20, noise=0.2):
    return standardise(rng.standard_normal((channels, sources.shape[0])) @ sources + noise * rng.standard_normal((channels, sources.shape[1])))


def test_channel_match_tells_a_shared_basis_from_a_shared_space():
    rng = np.random.default_rng(0)
    sources = rng.standard_normal((6, 5000))
    a = _mixed(sources, rng)
    same_basis = standardise(a + 0.1 * rng.standard_normal(a.shape))  # the same channels, a little noise
    same_space = _mixed(sources, rng)  # the same six sources, mixed into channels afresh
    paired = runs.channel_match(a, same_basis, np.random.default_rng(1), draws=3)
    unpaired = runs.channel_match(a, same_space, np.random.default_rng(1), draws=3)
    assert paired["best_channel"] > 0.9 and paired["best_channel"] > paired["best_random_direction"] + 0.2
    assert unpaired["all_channels"] > 0.8  # the space is shared
    assert unpaired["best_channel"] < unpaired["all_channels"] - 0.2  # but no single channel carries a target channel
    assert abs(unpaired["best_channel"] - unpaired["best_random_direction"]) < 0.15  # and channels do no better than arbitrary axes


def test_comparisons_use_only_known_runs_and_cover_both_models():
    listed = runs.comparisons()
    assert all(target in runs.RUNS and predictor in runs.RUNS for _, target, predictor in listed)
    assert {what for what, _, _ in listed} == {"the first seed from the second", "with text from without", "without text from with",
                                               "no text: trained from untrained"}
    assert sum(target.startswith("plain") for _, target, _ in listed) == sum(target.startswith("residual") for _, target, _ in listed)


def test_page_lists_every_run_and_comparison():
    end = {"type": "Gene", "type_share": 0.5, "source": "NCBIGene", "source_share": 0.5, "examples": ["a", "b|c", "d"]}
    layer = {"effective_directions": 20.0, "top_share": 0.6, "type_r2": 0.2, "type_and_text_r2": 0.5,
             "leading": [{"share": 0.1, "high": end, "low": end}]}
    result = {"layers": {run: {str(n): layer for n in runs.LAYERS} for run in runs.RUNS},
              "comparisons": [{"what": what, "target": target, "predictor": predictor, "layer": n,
                               "directions": {str(runs.TOP): {"best_single": 0.2, "subspace": 0.7, "random_blends": 0.3, "all_channels": 0.9}},
                               "channels": {"best_channel": 0.25, "best_random_direction": 0.22, "all_channels": 0.8}}
                              for what, target, predictor in runs.comparisons() for n in runs.LAYERS]}
    text = runs.page(result)
    assert "| Plain, second seed | 2 | 20 | 60% | 0.20 | 0.50 |" in text
    assert "| Plain, first seed | Plain, second seed | 1 | 0.20 | 0.70 | 0.30 | 0.25 | 0.22 | 0.80 |" in text
    assert "**Residual, no text, layer 3**" in text and "b/c" in text and "no text, untrained, layer" not in text
