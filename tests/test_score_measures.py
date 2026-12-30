"""The measures a label is scored on, each against a unit built to have a known answer."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cleangat import score
from cleangat.features import build_graph_facts
from cleangat.replace import fit_mask
from cleangat.rules import predict
from cleangat.score import (
    blinding_check, block_removed_precision, computed_verdict, duplicate_agreement, label_precision, load_thresholds,
    median_difference, null_comparison, pole_added_r2, redundancy, shuffled_within_type, source_held_out, text_probe_residual, type_values,
)
from tests.conftest import write_inputs

NODES = 6000
THRESHOLDS = {"added_r2": 0.02, "precision_lift": 3.0, "block_share": 0.6, "text_added_r2": 0.05, "type_r2": 0.5,
              "redundancy_r": 0.8, "min_ablation_kl": 1e-4, "shuffle_z": 3.0}


@pytest.fixture(scope="module")
def facts(tmp_path_factory):
    """6,000 nodes in three types; a third of the genes come from a source of their own, BLOCK."""
    built = build_graph_facts(write_inputs(tmp_path_factory.mktemp("big") / "inputs", num_nodes=NODES, num_edges=60000))
    index = np.arange(NODES)
    gene = built.nodes.primary_type == built.nodes.type_id("Gene")
    prefixes = np.where(gene & (index % 9 == 0), "BLOCK", np.where(gene, "HGNC", "OTHER")).astype(object)
    return replace(built, nodes=replace(built.nodes, prefixes=prefixes))


@pytest.fixture(scope="module")
def fit():
    return fit_mask(NODES, 0)


def _noise(seed, scale=0.05):
    return scale * np.random.default_rng(seed).standard_normal(NODES)


def _gene(facts):
    return (facts.nodes.primary_type == facts.nodes.type_id("Gene")).astype(np.float64)


HUBS = {"positive": {"text": "hubs", "rule": {"log1p": {"degree": {}}}}, "negative": None}
GENE_HUBS = {"positive": {"text": "gene hubs", "rule": {"mul": [{"type": "Gene"}, {"log1p": {"degree": {}}}]}}, "negative": None}
GENES = {"positive": {"text": "genes", "rule": {"type": "Gene"}}, "negative": None}
BLOCK = {"positive": {"text": "the block", "rule": {"prefix": "BLOCK"}}, "negative": None}
BLOCK_HUBS = {"positive": {"text": "block hubs", "rule": {"mul": [{"prefix": "BLOCK"}, {"log1p": {"degree": {}}}]}}, "negative": None}


def _precision(label, facts, z, fit):
    return label_precision(label, facts, z, fit, predict(label, facts, z, fit).coefficients)["positive"]


def test_precision_is_scored_on_the_half_the_labeller_never_saw(facts, fit):
    z = np.log1p(facts.degree) + _noise(0)
    stats = _precision(HUBS, facts, z, fit)
    # degree is a whole number, so the rule ties where the unit does not: well short of 100%, far above 1%
    assert stats["precision_at_top"] > 0.6 and stats["in_sample"] > 0.6
    assert stats["judged_on"] == int((~fit).sum() * 0.01)  # the target is the held-out half's strongest 1%
    assert set(stats["by_threshold"]) == {"0.001", "0.01", "0.05"}
    assert stats["by_threshold"]["0.01"] == stats["precision_at_top"]
    # a unit that is noise on the held-out half and the rule on the fitting half: only the in-sample number is fooled
    fooled = np.where(fit, z, np.random.default_rng(1).standard_normal(NODES))
    stats = _precision(HUBS, facts, fooled, fit)
    assert stats["in_sample"] > 0.6 and stats["precision_at_top"] < 0.2


def test_within_type_precision_gives_nothing_for_naming_the_type(facts, fit):
    # every strong node is a gene, and among genes the unit follows degree
    z = _gene(facts) * (3.0 + np.log1p(facts.degree)) + _noise(2)
    named, ordered = _precision(GENES, facts, z, fit), _precision(GENE_HUBS, facts, z, fit)
    (row,) = ordered["within_type"]
    assert row["type"] == "Gene" and row["share_of_target"] == 1.0
    assert row["base_rate"] == pytest.approx(row["target"] / ((~fit) & (_gene(facts) > 0)).sum())
    assert ordered["lift"] == row["lift"] and row["precision_at_top"] > 0.6
    # naming the type is constant inside it: about the base rate there, though far above 1% over the whole graph
    assert named["within_type"][0]["lift"] < 4 and ordered["lift"] > 5 * max(named["lift"], 1.0)
    # the base rate it is read against inside the type is the target's share of the genes, three times the graph's 1%
    assert named["within_type"][0]["base_rate"] > 2.5 * named["base_rate"]


def test_a_rule_that_names_nothing_in_the_poles_type_scores_zero_there(facts, fit):
    z = _gene(facts) * (3.0 + np.log1p(facts.degree)) + _noise(3)
    diseases = {"positive": {"text": "disease hubs", "rule": {"mul": [{"type": "Disease"}, {"log1p": {"degree": {}}}]}}, "negative": None}
    stats = _precision(diseases, facts, z, fit)
    assert stats["within_type"][0] | {"judged_on": 0, "precision_at_top": 0.0, "lift": 0.0} == stats["within_type"][0]
    assert stats["lift"] == 0.0


def test_precision_with_the_block_removed(facts, fit, monkeypatch):
    monkeypatch.setattr(score, "MIN_TARGET", 5)  # the held-out target here is 29 nodes, most of them in the block
    in_block = (facts.nodes.prefixes == "BLOCK").astype(np.float64)
    # the pole is the block and nothing else: with it gone there is no target left to ask about
    stats = _precision(BLOCK, facts, 5.0 * in_block + _noise(4), fit)
    # the block is far bigger than the target and the rule cannot order it, so it is right as often as the target fills the block
    assert stats["precision_at_top"] > 5 * stats["base_rate"]
    assert stats["block_removed"] == {"source": "BLOCK", "share": 1.0, "testable": False, "target": 0}

    # a pole that is hubs everywhere, most of them in the block: a rule about hubs still works outside it,
    # a rule that names the block has nothing to say there
    z = np.log1p(facts.degree) * (1.0 + 0.05 * in_block) + _noise(5)
    hubs, block = _precision(HUBS, facts, z, fit)["block_removed"], _precision(BLOCK, facts, z, fit)["block_removed"]
    assert hubs["source"] == "BLOCK" and hubs["testable"] and hubs["target"] >= score.MIN_TARGET
    assert hubs["precision_at_top"] > 0.5 and hubs["lift"] > 10
    assert block["testable"] and block["lift"] == 0.0 and block["judged_on"] == 0


def test_block_removed_drops_the_source_from_target_and_candidates(facts, fit):
    held = ~fit
    z = np.log1p(facts.degree) + _noise(6)
    high = np.zeros(NODES, bool)
    high[np.flatnonzero(held)[np.argsort(-z[held])[:150]]] = True
    out = block_removed_precision(facts, held, high, np.ones(NODES, bool), z)
    rest = held & (facts.nodes.prefixes != out["source"])
    assert out["target"] == int((high & rest).sum()) and out["base_rate"] == pytest.approx((high & rest).sum() / rest.sum())
    assert out["precision_at_top"] == 1.0  # ranked by the unit itself


def test_source_split_credits_a_slope_that_carries_and_nothing_else(facts, fit):
    in_block = (facts.nodes.prefixes == "BLOCK").astype(np.float64)
    degree = np.log1p(facts.degree)
    # the block is strongest, and inside it as everywhere the unit follows degree
    z = 2.0 * in_block + degree + _noise(7)
    carried = source_held_out(HUBS, facts, z, fit)["positive"]
    assert carried["source"] == "BLOCK" and carried["testable"]
    assert carried["added_r2"] > 0.8 and carried["nodes"] == int((~fit & (in_block > 0)).sum())
    # naming the block is constant inside it, and zero outside: nothing to carry in, nothing added
    named = source_held_out(BLOCK, facts, z, fit)["positive"]
    assert named["testable"] and named["added_r2"] == pytest.approx(0.0, abs=1e-9)
    # the random split, by contrast, pays the block's name in full
    assert predict(BLOCK, facts, 2.0 * in_block + _noise(8), fit).held_out_r2 > 0.9
    assert source_held_out(BLOCK, facts, 2.0 * in_block + _noise(8), fit)["positive"]["added_r2"] == pytest.approx(0.0, abs=1e-9)


def test_source_split_says_when_it_cannot_test_a_pole(facts, fit):
    in_block = (facts.nodes.prefixes == "BLOCK").astype(np.float64)
    # a slope that exists only inside the block: right or wrong, nothing outside can inform it
    z = in_block * (2.0 + np.log1p(facts.degree)) + _noise(9)
    inside = source_held_out(BLOCK_HUBS, facts, z, fit)["positive"]
    assert inside["source"] == "BLOCK" and inside["testable"] is False
    assert source_held_out({"positive": None, "negative": None}, facts, z, fit) == {}


def test_source_split_baseline_keeps_its_type_intercepts(facts, fit):
    """The held-out source is nearly a whole type; the baseline there must not collapse."""
    in_block = facts.nodes.prefixes == "BLOCK"
    z = 4.0 * _gene(facts) + _noise(10, scale=1.0)
    out = source_held_out(HUBS, facts, z, fit)["positive"]
    # inside one source every node is one type, so type explains nothing there and noise adds nothing
    assert set(facts.nodes.primary_type[in_block]) == {facts.nodes.type_id("Gene")}
    assert out["type_only_r2"] == pytest.approx(0.0, abs=1e-9) and abs(out["added_r2"]) < 0.02


def test_text_probe_matches_a_direct_fit(facts, fit):
    rng = np.random.default_rng(0)
    text = rng.standard_normal((NODES, 12)).astype(np.float16)
    types = facts.nodes.primary_type
    readable = text.astype(np.float64) @ rng.standard_normal(12) + 2.0 * types + 0.1 * rng.standard_normal(NODES)
    opaque = rng.standard_normal(NODES)
    left = text_probe_residual(text, types, fit, np.stack([readable, opaque]), chunk=1000)

    design = np.concatenate([np.eye(3)[types], text.astype(np.float64)], axis=1)
    for target, got in zip((readable, opaque), left):
        coef, *_ = np.linalg.lstsq(design[fit], target[fit], rcond=None)
        direct = float(((target - design @ coef)[~fit] ** 2).sum())
        assert got == pytest.approx(direct, rel=1e-3)
    held = ~fit
    assert left[0] / ((readable[held] - readable[held].mean()) ** 2).sum() < 0.01  # the text explains it
    assert left[1] / ((opaque[held] - opaque[held].mean()) ** 2).sum() > 0.95  # and not what it cannot see


def test_shuffling_within_type_keeps_the_values_and_loses_the_nodes(facts, fit):
    z = _gene(facts) * 3.0 + np.log1p(facts.degree) + _noise(11)
    values, type_fit = predict(HUBS, facts, z, fit).values, type_values(facts, z, fit)
    shuffled = shuffled_within_type(values, type_fit, facts.nodes.primary_type, np.random.default_rng(0))
    for t in range(3):
        members = facts.nodes.primary_type == t
        assert np.allclose(np.sort(shuffled[members]), np.sort(values[members]))
    assert np.corrcoef(shuffled - type_fit, values - type_fit)[0, 1] < 0.1


def _pole(lift, block_share=0.1, outside=None):
    block = {"source": "X", "share": block_share, "testable": outside is not None}
    if outside is not None:
        block["lift"] = outside
    return {"lift": lift, "block_removed": block}


def _record(positive=None, negative=None, added=0.0, type_r2=0.2, text_added=0.0, verdict="feature"):
    precision = {name: pole for name, pole in (("positive", positive), ("negative", negative)) if pole is not None}
    return {"precision": precision, "added_r2": added, "type_only_r2": type_r2, "verdict": verdict,
            "text_probe": {"added_to_label": text_added}}


@pytest.mark.parametrize("record,verdict,poles", [
    (_record(_pole(8.0)), "feature", {"positive": "feature", "negative": "unclear"}),
    (_record(_pole(8.0, block_share=0.9)), "block", {"positive": "block", "negative": "unclear"}),
    (_record(_pole(8.0, block_share=0.9, outside=5.0)), "feature", {"positive": "feature", "negative": "unclear"}),
    (_record(_pole(8.0, block_share=0.9, outside=1.0)), "block", {"positive": "block", "negative": "unclear"}),
    (_record(_pole(8.0, block_share=0.9), _pole(4.0)), "feature", {"positive": "block", "negative": "feature"}),
    (_record(_pole(1.5), text_added=0.2), "text", {"positive": "text", "negative": "text"}),
    (_record(_pole(1.5), type_r2=0.8), "type", {"positive": "type", "negative": "type"}),
    (_record(None, None), "unclear", {"positive": "unclear", "negative": "unclear"}),
])
def test_computed_verdicts(record, verdict, poles):
    out = computed_verdict(record, THRESHOLDS)
    assert (out["verdict"], out["pole_verdicts"]) == (verdict, poles)
    assert out["agrees_with_labeller"] == (verdict == "feature") and "beats_shuffle" not in out


def test_computed_verdict_flags_a_mass_shift_and_reads_the_replacement():
    shift = computed_verdict(_record(_pole(1.2), added=0.3), THRESHOLDS)
    assert shift["mass_shift"] and shift["verdict"] == "unclear"
    assert not computed_verdict(_record(_pole(8.0), added=0.3), THRESHOLDS)["mass_shift"]
    replaced = {**_record(_pole(8.0)), "replacement": {"mean": {"kl": 5e-4}},
                "replacement_contrasts": {"shuffled-label": {"delta": 4e-4, "se": 1e-4}}}
    assert computed_verdict(replaced, THRESHOLDS) | {"replacement_measurable": True, "beats_shuffle": True} == computed_verdict(replaced, THRESHOLDS)
    replaced["replacement"]["mean"]["kl"], replaced["replacement_contrasts"]["shuffled-label"]["delta"] = 5e-5, 1e-4
    weak = computed_verdict(replaced, THRESHOLDS)
    assert not weak["replacement_measurable"] and not weak["beats_shuffle"]


def test_thresholds_must_be_complete(tmp_path):
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(THRESHOLDS))
    assert load_thresholds(path) == THRESHOLDS
    path.write_text(json.dumps({**{k: v for k, v in THRESHOLDS.items() if k != "block_share"}, "extra": 1}))
    with pytest.raises(ValueError, match=r"missing \['block_share'\], unknown \['extra'\]"):
        load_thresholds(path)


def test_median_difference_covers_the_truth():
    rng = np.random.default_rng(0)
    out = median_difference(rng.normal(1.0, 1.0, 400), rng.normal(0.0, 1.0, 400), np.random.default_rng(1))
    assert out["interval"][0] < 1.0 < out["interval"][1] and out["interval"][0] > 0.5
    assert (out["n_first"], out["n_second"]) == (400, 400)
    same = median_difference(rng.normal(0.0, 1.0, 400), rng.normal(0.0, 1.0, 400), np.random.default_rng(1))
    assert same["interval"][0] < 0.0 < same["interval"][1]


def _unit(index, kind, model, added, lift, duplicate_of=None, flipped=False, guess=None):
    return {"layer": 1, "channel": index, "kind": kind, "model": model, "added_r2": added, "duplicate_of": duplicate_of,
            "flipped": flipped, "precision": {"positive": {"lift": lift}}, "guess": guess}


def test_null_comparison_is_per_model_and_leaves_duplicates_out():
    rng = np.random.default_rng(0)
    records = [_unit(i, "channel", "plain", 0.3 + 0.01 * rng.standard_normal(), 9.0) for i in range(30)]
    records += [_unit(100 + i, "rotated", "plain", 0.1 + 0.01 * rng.standard_normal(), 2.0) for i in range(12)]
    records += [_unit(200 + i, "random_init", "plain", 0.3 + 0.01 * rng.standard_normal(), 9.0) for i in range(40)]
    records += [_unit(300, "channel", "plain", -5.0, 0.0, duplicate_of=0)]  # would drag the median if it were counted
    records += [_unit(400 + i, "channel", "residual", 0.2, 5.0) for i in range(5)]
    out = null_comparison(records)
    assert set(out) == {"plain"}  # the residual model has no null to be read against
    rotated, untrained = out["plain"]["channel-rotated"], out["plain"]["channel-random_init"]
    assert rotated["added_r2"]["n_first"] == 30 and rotated["added_r2"]["difference"] == pytest.approx(0.2, abs=0.02)
    assert rotated["added_r2"]["interval"][0] > 0 and rotated["precision_lift"]["difference"] == 7.0
    assert untrained["added_r2"]["interval"][0] < 0 < untrained["added_r2"]["interval"][1]


def test_duplicate_agreement_by_arm():
    rng = np.random.default_rng(0)
    rule = rng.standard_normal(500)
    records = [_unit(0, "channel", "plain", 0, 0), _unit(1, "channel", "plain", 0, 0), _unit(2, "channel", "plain", 0, 0),
               _unit(3, "channel", "plain", 0, 0, duplicate_of=0), _unit(4, "channel", "plain", 0, 0, duplicate_of=1, flipped=True),
               _unit(5, "channel", "plain", 0, 0, duplicate_of=2, flipped=True), _unit(6, "channel", "plain", 0, 0, duplicate_of=9)]
    for record, verdict in zip(records, ("feature", "feature", "unclear", "feature", "block", "unclear", "feature")):
        record["computed"] = {"verdict": verdict}
    rules = {(1, 0): rule, (1, 3): 2.0 * rule, (1, 1): rule, (1, 4): rng.standard_normal(500),
             (1, 2): np.zeros(500), (1, 5): np.zeros(500), (1, 6): rule}
    out = duplicate_agreement(records, rules)
    assert out["pairs_missing_a_label"] == 1
    assert out["same"]["n"] == 1 and out["same"]["median_correlation"] == pytest.approx(1.0) and out["same"]["verdicts_match"] == 1.0
    complementary = out["complementary"]
    assert complementary["n"] == 2 and complementary["both_without_a_rule"] == 1  # two labels that both say nothing
    assert abs(complementary["median_correlation"]) < 0.2 and complementary["verdicts_match"] == 0.5


def test_blinding_check_scores_guesses_against_the_key():
    def guess(model, real):
        return {"model": model, "real": real}

    leaky = [_unit(i, "channel", m, 0, 0, guess=guess(m, True)) for i, m in enumerate(["plain", "residual"] * 12)]
    leaky += [_unit(50 + i, "rotated", "plain", 0, 0, guess=guess("plain", False)) for i in range(8)]
    out = blinding_check(leaky)
    assert out["model"]["accuracy"] == 1.0 and out["model"]["chance"] == 0.5 and out["model"]["p_value"] < 1e-6
    assert out["real"] == {"table": [[24, 0], [0, 8]], "balanced_accuracy": 1.0, "p_value": pytest.approx(out["real"]["p_value"])}
    assert out["real"]["p_value"] < 1e-6

    rng = np.random.default_rng(0)
    blind = [_unit(i, "channel" if i % 4 else "rotated", m, 0, 0, guess=guess(str(rng.choice(["plain", "residual"])), bool(rng.random() < 0.8)))
             for i, m in enumerate(["plain", "residual"] * 100)]
    out = blinding_check(blind)
    assert out["model"]["p_value"] > 0.05 and out["real"]["p_value"] > 0.05 and abs(out["real"]["balanced_accuracy"] - 0.5) < 0.1

    with pytest.raises(ValueError, match="no guess"):
        blinding_check(leaky + [_unit(99, "channel", "plain", 0, 0)])
    with pytest.raises(ValueError, match="not among"):
        blinding_check(leaky + [_unit(99, "channel", "plain", 0, 0, guess=guess("other", True))])


def test_redundancy_counts_distinct_labels_per_model():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal(2000), rng.standard_normal(2000)
    rows = [a, a + 0.1 * rng.standard_normal(2000), -a, b, np.zeros(2000), a, a]
    records = [_unit(i, "channel", "plain", 0, 0) for i in range(5)]
    records += [_unit(5, "rotated", "plain", 0, 0), _unit(6, "channel", "plain", 0, 0, duplicate_of=0)]
    for record, verdict in zip(records, ("feature", "feature", "block", "feature", "unclear", "feature", "feature")):
        record["computed"] = {"verdict": verdict}
    out = redundancy(records, np.stack(rows), threshold=0.8)
    # three labels say the same thing (one with the sign turned), one says another; the null, the duplicate and the empty label are left out
    assert out == {"plain": {"labels_with_a_rule": 4, "clusters": 2, "features": 3, "feature_clusters": 2}}
    assert records[0]["cluster"] == records[1]["cluster"] == records[2]["cluster"] != records[3]["cluster"]
    assert [records[i]["cluster"] for i in (4, 5, 6)] == [None, None, None]


def test_fit_is_split_by_pole(facts, fit):
    gene, degree = _gene(facts), np.log1p(facts.degree)
    disease = (facts.nodes.primary_type == facts.nodes.type_id("Disease")).astype(np.float64)
    # high among well-connected genes, low among well-connected diseases, twice as strongly
    z = gene * degree - 2.0 * disease * degree + _noise(12)
    label = {"positive": {"text": "gene hubs", "rule": {"mul": [{"type": "Gene"}, {"log1p": {"degree": {}}}]}},
             "negative": {"text": "disease hubs", "rule": {"mul": [{"type": "Disease"}, {"log1p": {"degree": {}}}]}}}
    whole = predict(label, facts, z, fit)
    parts = pole_added_r2(label, facts, z, fit, whole.held_out_r2)
    assert set(parts) == {"positive", "negative"} and parts["negative"] > 2 * parts["positive"] > 0
    # the two terms name different nodes, so here the parts add up to what the label adds
    assert parts["positive"] + parts["negative"] == pytest.approx(whole.held_out_r2 - whole.type_only_r2, abs=1e-6)
    # one pole labelled: it is the whole of what the label adds
    alone = {**label, "negative": None}
    fitted = predict(alone, facts, z, fit)
    assert pole_added_r2(alone, facts, z, fit, fitted.held_out_r2) == {"positive": pytest.approx(fitted.held_out_r2 - fitted.type_only_r2)}
    # two poles saying the same thing: each can stand in for the other, so each adds nothing alone
    same = {"positive": label["positive"], "negative": {"text": "the same", "rule": label["positive"]["rule"]}}
    both = pole_added_r2(same, facts, z, fit, predict(same, facts, z, fit).held_out_r2)
    assert abs(both["positive"]) < 1e-6 and abs(both["negative"]) < 1e-6
