import json

import numpy as np
import pytest

from cleangat import dossier
from cleangat.dossier import build_dossier, check, load_context, main, render_markdown, sample_units
from cleangat.extract import extract

CPU = __import__("torch").device("cpu")


@pytest.fixture
def activations(inputs_dir, checkpoint, tmp_path, monkeypatch):
    # the synthetic graph has 60 nodes, so show fewer than the real 200
    monkeypatch.setattr(dossier, "TOP", 10)
    monkeypatch.setattr(dossier, "MIN_SUPPORT", 2)
    out = tmp_path / "acts"
    extract(inputs_dir, checkpoint, out, CPU, top_k=5, max_block_edges=50)
    return out


def test_dossier_has_every_section(inputs_dir, activations, tmp_path):
    replacement = tmp_path / "replacement"
    replacement.mkdir()
    (replacement / "units.jsonl").write_text(json.dumps(
        {"layer": 2, "channel": 3, "modes": {"mean": {"kl": 0.01, "loss_delta": 0.002, "loss_delta_se": 0.001}}}) + "\n")
    ctx = load_context(inputs_dir, activations, replacement)
    d = build_dossier(ctx, "test", 2, 3)
    assert d["importance"]["mean"]["kl"] == 0.01
    assert -1.0 <= d["type_only_r2"] <= 1.0
    for pole in ("positive", "negative"):
        p = d[pole]
        members = [m for f in p["families"] for m in f["members"]]
        assert len(members) == 10  # TOP is patched to 10: every node is listed, none dropped
        assert len(p["families"]) == p["num_families"]
        sizes = [f["size"] for f in p["families"]]
        assert sizes == sorted(sizes, reverse=True)  # largest family leads
        assert all(f["size"] == len(f["members"]) for f in p["families"])
        assert sum(m["share"] for m in p["type_mix"]) == pytest.approx(1.0)
        assert all(ctx.fit[m["node"]] for m in members)  # held-out nodes stay hidden
        assert all(m["description"] for m in members)  # every node carries its text, not just ten
    assert all(c["r"] > 0 for c in d["correlations"]["positive"]) and all(c["r"] < 0 for c in d["correlations"]["negative"])
    assert d["within_type"] and "highest" in d["source_means"]
    assert set(d["middle"]) == {"99.0-99.9%", "90-99%", "45-55%", "1-10%", "0.1-1%"}
    page = render_markdown(d)
    assert "## Positive pole" in page and "Importance" in page and "type alone" in page
    assert "## Within the commonest types" in page and "source vocabulary" in page


def test_type_only_r2_is_one_for_a_unit_that_is_its_type(inputs_dir, activations):
    ctx = load_context(inputs_dir, activations, None)
    z = ctx.facts.nodes.primary_type.astype(np.float64) * 3.0
    assert dossier.type_only_r2(ctx, z) == pytest.approx(1.0)


def test_check_reports_fit_against_type_and_the_worst_residuals(inputs_dir, activations):
    ctx = load_context(inputs_dir, activations, None)
    label = {"positive": {"text": "hubs", "rule": {"log1p": {"degree": {}}}}, "negative": {"text": "deep", "rule": [{"depth": {}}]}}
    out = check(ctx, 1, 0, label, examples=3)
    assert set(out["poles"]) == {"positive", "negative"}
    assert out["added_by_label"] == pytest.approx(out["fit_r2"] - out["type_only_fit_r2"])
    assert out["added_by_label"] >= -1e-9  # type is free, so terms cannot make the fit worse
    under, over = out["under_predicted"], out["over_predicted"]
    assert len(under) == len(over) == 3
    assert under[0]["value"] - under[0]["predicted"] >= under[-1]["value"] - under[-1]["predicted"]
    assert over[0]["value"] - over[0]["predicted"] <= 0
    text = dossier.brief(out)
    assert "added by the label" in text and "under predicted" in text


def test_within_type_and_source_means(inputs_dir, activations):
    ctx = load_context(inputs_dir, activations, None)
    z = ctx.z(2, 1)
    blocks = dossier.within_type(ctx, z, [0, 1])
    assert [b["type"] for b in blocks] == ctx.facts.nodes.type_names[:2]
    assert all(c["r"] > 0 for b in blocks for c in b["positive"])
    means = dossier.source_means(ctx, z, min_nodes=5)
    assert means["highest"][0]["mean"] >= means["lowest"][0]["mean"]
    assert means["highest"][0]["group"].endswith(" / N")


def test_sample_units_is_reproducible_and_stratified():
    units = sample_units(seed=1, per_layer=4)
    assert units == sample_units(seed=1, per_layer=4)
    assert [layer for layer, _ in units] == [1] * 4 + [2] * 4 + [3] * 4


def test_main_writes_dossiers_and_checks_labels(inputs_dir, activations, tmp_path, capsys):
    common = [f"--inputs-dir={inputs_dir}", f"--activations-dir={activations}", "--run=test"]
    out = tmp_path / "dossiers"
    main(["write", *common, f"--out-dir={out}", "--units", "1:2", "--sample-per-layer", "1"])
    assert (out / "L1_C002.md").exists() and len(list(out.glob("*.json"))) == 4
    label = tmp_path / "label.json"
    label.write_text(json.dumps({"positive": {"text": "genes", "rule": {"type": "Gene"}}}))
    capsys.readouterr()
    main(["check", *common, "--unit=3:1", f"--label={label}", "--json"])
    assert "fit_r2" in json.loads(capsys.readouterr().out)
    main(["check", *common, "--unit=3:1", f"--label={label}"])
    assert capsys.readouterr().out.startswith("fit R²")
    label.write_text(json.dumps({"positive": {"text": "x", "rule": {"type": "Planet"}}}))
    with pytest.raises(SystemExit, match="label rejected"):
        main(["check", *common, "--unit=3:1", f"--label={label}"])


def test_term_contributions_and_suggest(inputs_dir, activations):
    ctx = load_context(inputs_dir, activations, None)
    z = ctx.z(2, 3)
    label = {"positive": {"text": "hubs and deep terms", "rule": [{"log1p": {"degree": {}}}, {"depth": {}}]}}
    out = check(ctx, 2, 3, label)
    contributions = out["term_contributions"]
    assert set(contributions) == {"positive[0]", "positive[1]"}
    assert all(v >= -1e-9 for v in contributions.values())  # removing a term cannot raise the fit
    single = {"positive": {"text": "hubs", "rule": {"log1p": {"degree": {}}}}}
    alone = check(ctx, 2, 3, single)["term_contributions"]["positive[0]"]
    assert alone == pytest.approx(check(ctx, 2, 3, single)["added_by_label"])
    rows = dossier.suggest(ctx, z, top=5)
    assert 0 < len(rows) <= 5 and rows == sorted(rows, key=lambda r: -r["added_r2"])
    assert all(r["added_r2"] >= 0 for r in rows)
    # every candidate says which pole it points to and how precisely it names it
    assert all(r["pole"] in ("positive", "negative") for r in rows)
    assert all(0.0 <= r["precision"] <= 1.0 and 0.0 <= r["recall"] <= 1.0 and r["names"] >= 0 for r in rows)
    # a suggested term, added as a label, adds about what was promised
    best = rows[0]
    got = check(ctx, 2, 3, {"positive": {"text": "t", "rule": best["term"]}})["added_by_label"]
    assert got == pytest.approx(best["added_r2"], abs=0.05)
    assert dossier.suggest(ctx, z, label=single, top=3)


def test_lookup_and_vocabulary(inputs_dir, activations):
    ctx = load_context(inputs_dir, activations, None)
    assert dossier.lookup(ctx, "N:7")[0]["id"] == "N:7"
    assert all("node 1" in r["name"] for r in dossier.lookup(ctx, "node 1"))
    # ranked so the best descendant_of roots come first, which degree alone buried
    counts = [r["descendants"] for r in dossier.lookup(ctx, "node")]
    assert counts == sorted(counts, reverse=True)
    vocab = dossier.vocabulary(ctx)
    assert "treats" in vocab["relations"] and "Gene" in vocab["types"] and vocab["prefixes"][0].startswith("N (")


def test_cli_suggest_lookup_vocab_and_stamp(inputs_dir, activations, tmp_path, capsys):
    common = [f"--inputs-dir={inputs_dir}", f"--activations-dir={activations}", "--run=test"]
    main(["vocab", *common])
    assert "relations" in json.loads(capsys.readouterr().out)
    main(["lookup", *common, "node 3"])
    assert "node 3" in capsys.readouterr().out
    main(["suggest", *common, "--unit=1:2"])
    assert capsys.readouterr().out.strip()
    label = tmp_path / "label.json"
    label.write_text(json.dumps({"positive": {"text": "hubs", "rule": {"log1p": {"degree": {}}}}}))
    main(["check", *common, "--unit=1:2", f"--label={label}", "--stamp"])
    capsys.readouterr()
    stamped = json.loads(label.read_text())
    assert {"fit_r2", "type_only_fit_r2"} <= set(stamped)
    main(["suggest", *common, "--unit=1:2", f"--label={label}"])
    assert capsys.readouterr().out.strip()


def test_family_report_covers_the_pole_and_explains_links(inputs_dir, activations, capsys):
    ctx = load_context(inputs_dir, activations, None)
    report = dossier.family_report(ctx, ctx.z(3, 2), +1, near_low=0.0)
    assert sum(f["size"] for f in report["families"]) == 10  # TOP is patched to 10
    for f in report["families"]:
        assert f["size"] == len(f["members"])
        if f["size"] > 1:
            assert all("best_cosine" in m for m in f["members"])
    assert all(r["families"][0] != r["families"][1] for r in report["near_misses"])
    text = dossier.render_families(report)
    assert "families over 10 nodes" in text and "near misses" in text
    main(["families", f"--inputs-dir={inputs_dir}", f"--activations-dir={activations}", "--run=t", "--unit=3:2", "--pole=negative"])
    assert "families over" in capsys.readouterr().out


def test_pole_accuracy_separates_precision_from_recall(inputs_dir, activations):
    ctx = load_context(inputs_dir, activations, None)
    z = np.zeros(ctx.facts.nodes.num_nodes)
    fit_nodes = np.flatnonzero(ctx.fit)
    strong = fit_nodes[:5]
    z[strong] = 10.0  # these are the unit's top nodes
    everything = {"text": "t", "rule": {"ge": [{"degree": {}}, -1]}}  # flags every node
    loose = dossier.pole_accuracy(ctx, z, everything, +1, quantile=0.2)
    # a rule that names everything has perfect recall and precision no better than the base rate
    assert loose["recall"] == pytest.approx(1.0)
    assert loose["precision"] == pytest.approx(loose["base_rate"])
    assert loose["nodes_the_rule_touches"] == len(fit_nodes)


def test_check_reports_precision_and_what_the_hits_share(inputs_dir, activations):
    ctx = load_context(inputs_dir, activations, None)
    out = check(ctx, 2, 3, {"positive": {"text": "genes", "rule": {"type": "Gene"}}})
    stats = out["poles"]["positive"]
    assert 0.0 <= stats["precision"] <= 1.0 and 0.0 <= stats["recall"] <= 1.0
    # on this 60-node graph one node is already 3.6%, so the realized rate is above the nominal quantile
    assert dossier.HIGH_QUANTILE <= stats["base_rate"] < 0.1
    assert "hits_share" in stats
    text = dossier.brief(out)
    # the ordering-based figure leads, with the breadth figure beside it
    assert "PRECISION" in text and "base rate" in text and "it names" in text


def test_precision_at_top_does_not_punish_a_graded_rule(inputs_dir, activations):
    """A count that names many nodes but orders them perfectly should score 1.0 at its top."""
    ctx = load_context(inputs_dir, activations, None)
    degree = ctx.facts.degree.astype(np.float64)
    z = degree.copy()  # a unit that IS degree: the graded rule orders it exactly
    pole = {"text": "well connected", "rule": {"degree": {}}}
    out = dossier.pole_accuracy(ctx, z, pole, +1, quantile=0.2)
    # nodes of equal degree are tied, and a fair draw among them caps the score below 1
    assert out["precision_at_top"] >= 0.8 and out["tied_at_cut"] > 1
    # naming every node, plain precision can only reach the base rate, which is the flaw it answers
    assert out["precision"] == pytest.approx(out["base_rate"])
    assert out["precision_at_top"] > out["precision"]


def test_per_term_precision_uses_each_term_and_its_sign(inputs_dir, activations):
    ctx = load_context(inputs_dir, activations, None)
    z = ctx.z(1, 0)
    pole = {"text": "t", "rule": [{"log1p": {"degree": {}}}, {"depth": {}}]}
    stats = dossier.pole_accuracy(ctx, z, pole, +1, weights=[1.0, -1.0])
    assert len(stats["per_term"]) == 2
    assert all("precision_at_top" in t for t in stats["per_term"])


def test_check_warns_when_a_term_fits_the_other_way(inputs_dir, activations):
    """The commonest labelling mistake: a term written for one pole that pulls the other way."""
    ctx = load_context(inputs_dir, activations, None)
    z = ctx.facts.degree.astype(np.float64)  # degree rises with the unit
    backwards = {"negative": {"text": "hubs, wrongly placed", "rule": {"log1p": {"degree": {}}}}}
    assert check(ctx, 1, 0, backwards)["sign_warnings"], "a term pulling the wrong way must be flagged"
    assert "WARNING" in dossier.brief(check(ctx, 1, 0, backwards))
    right_way = {"positive": {"text": "hubs", "rule": {"log1p": {"degree": {}}}}}
    assert check(ctx, 1, 0, right_way)["sign_warnings"] == []


def test_precision_at_top_breaks_ties_fairly(inputs_dir, activations):
    """A flat yes-or-no rule must not score by where its nodes sit in the graph."""
    ctx = load_context(inputs_dir, activations, None)
    fit_nodes = np.flatnonzero(ctx.fit)
    z = np.zeros(ctx.facts.nodes.num_nodes)
    z[fit_nodes[-6:]] = 10.0  # the unit's strongest nodes are the LAST ones by index
    flat = np.zeros(len(z), bool)
    flat[fit_nodes[-12:]] = True  # a rule naming them, plus as many again, all tied
    high, _ = dossier.strongest_mask(ctx.fit, z, +1, quantile=0.2)
    out = dossier.selection_accuracy(ctx.fit, high, flat, flat.astype(float))
    assert out["tied_at_cut"] == 12
    # ordering ties by index would put the strongest last and score 0; a fair draw does not
    assert out["precision_at_top"] > 0.0


def test_check_warns_about_a_rule_that_names_nothing(inputs_dir, activations):
    """A rule matching no node reported a precision, which reads like a result."""
    ctx = load_context(inputs_dir, activations, None)
    # no node is both a Gene and a Disease, so this rule matches nothing
    label = {"positive": {"text": "nothing", "rule": {"and": [{"type": "Gene"}, {"type": "Disease"}]}}}
    result = check(ctx, 1, 0, label)
    assert any("names no node" in w for w in result["sign_warnings"])
    assert "WARNING" in dossier.brief(result)
    real = {"positive": {"text": "genes", "rule": {"type": "Gene"}}}
    assert not any("names no node" in w for w in check(ctx, 1, 0, real)["sign_warnings"])


def test_a_narrow_rule_is_judged_only_on_the_nodes_it_names(inputs_dir, activations):
    """Padding a narrow rule out to a fixed 1% would cap a perfect rule far below 100%."""
    ctx = load_context(inputs_dir, activations, None)
    fit_nodes = np.flatnonzero(ctx.fit)
    z = np.zeros(ctx.facts.nodes.num_nodes)
    strongest = fit_nodes[:6]
    z[strongest] = 10.0
    narrow = np.zeros(len(z), bool)
    narrow[strongest[:2]] = True  # names 2 of the 6, and every one is right
    high, _ = dossier.strongest_mask(ctx.fit, z, +1, quantile=0.2)
    out = dossier.selection_accuracy(ctx.fit, high, narrow, narrow.astype(float))
    assert out["judged_on"] == 2 and out["precision_at_top"] == pytest.approx(1.0)
    assert out["recall"] < 1.0  # it is narrow, and recall is what says so


def test_suggest_flags_a_term_that_only_shifts_a_mean(inputs_dir, activations):
    """A term buying R² while naming nodes no better than chance is not a detector."""
    ctx = load_context(inputs_dir, activations, None)
    z = ctx.z(2, 1)
    rows = dossier.suggest(ctx, z, top=15)
    assert all("mass_shift" in r for r in rows)
    _, base = dossier.strongest_mask(ctx.fit, z, +1)
    for r in rows:
        # the flag means exactly: it buys R², and it names nodes no better than twice chance
        assert r["mass_shift"] == (r["added_r2"] > 0.01 and r["precision_at_top"] < 2 * base)


def test_lookup_and_vocab_need_no_run_or_activations(inputs_dir, capsys):
    """They read only the graph, and an absent id must say so rather than look empty."""
    main(["lookup", f"--inputs-dir={inputs_dir}", "N:7", "GO:0000000"])
    out = capsys.readouterr().out
    assert "N:7" in out and "no node of that id" in out
    main(["vocab", f"--inputs-dir={inputs_dir}"])
    assert "relations" in json.loads(capsys.readouterr().out)


def test_a_pole_lists_every_node_with_its_text(inputs_dir, activations):
    """Showing a value-sorted sample once hid two thirds of a pole from its labeller."""
    ctx = load_context(inputs_dir, activations, None)
    d = build_dossier(ctx, "test", 2, 3)
    page = render_markdown(d)
    for pole in ("positive", "negative"):
        for m in [m for f in d[pole]["families"] for m in f["members"]]:
            assert m["name"] in page and m["id"] in page
        assert all(0.2 <= w["share"] <= 1.0 for w in d[pole]["shared_words"])
        assert sum(x["share"] for x in d[pole]["sources"]) <= 1.0001
    assert "does NOT mean a varied pole" in page
    # the section whose sign six labellers found misleading is gone
    assert "over-represented" not in page


def test_precision_cannot_beat_recall_and_the_bound_is_reported(inputs_dir, activations):
    """A rule is judged on as many nodes as the target holds, so recall bounds precision."""
    ctx = load_context(inputs_dir, activations, None)
    fit_nodes = np.flatnonzero(ctx.fit)
    # distinct values throughout, so "ranked perfectly" is unambiguous
    z = np.linspace(1.0, 0.0, ctx.facts.nodes.num_nodes)
    high, _ = dossier.strongest_mask(ctx.fit, z, +1, quantile=0.2)
    broad = np.zeros(len(z), bool)
    broad[fit_nodes] = True  # names everything: it reaches every strong node but orders none
    out = dossier.selection_accuracy(ctx.fit, high, broad, broad.astype(float))
    assert out["ceiling"] == out["recall"] == pytest.approx(1.0)
    assert out["precision_at_top"] <= out["ceiling"] + 1e-9
    # the same nodes, ordered by the unit itself, reach that bound
    perfect = dossier.selection_accuracy(ctx.fit, high, broad, z)
    assert perfect["precision_at_top"] == pytest.approx(perfect["ceiling"])
    assert perfect["precision_at_top"] > out["precision_at_top"]


def test_per_term_precision_judges_the_term_as_written(inputs_dir, activations):
    """A term whose fit opposes its pole was being judged on a single node."""
    ctx = load_context(inputs_dir, activations, None)
    z = ctx.facts.degree.astype(np.float64)
    pole = {"text": "t", "rule": [{"log1p": {"degree": {}}}, {"depth": {}}]}
    # a target of more than one node, which this 60-node fixture needs stating explicitly
    stats = dossier.pole_accuracy(ctx, z, pole, +1, quantile=0.3, weights=[1.0, -5.0])
    for t in stats["per_term"]:
        assert t["judged_on"] > 1  # not collapsed to one node by an opposing coefficient
        assert 0.0 <= t["precision_at_top"] <= 1.0


def test_every_value_shown_is_standardised(inputs_dir, activations):
    ctx = load_context(inputs_dir, activations, None)
    raw = np.load(activations / "layer_2.npy")[3].astype(np.float64)
    z = ctx.z(2, 3)
    assert z.mean() == pytest.approx(0.0, abs=1e-9) and z.std() == pytest.approx(1.0)
    assert np.allclose(z, (raw - raw.mean()) / raw.std())
    d = build_dossier(ctx, "test", 2, 3)
    assert set(d["distribution"]) == {"quantiles"}  # no mean, spread or sign share: those name the model
    shown = [m["value"] for pole in ("positive", "negative") for f in d[pole]["families"] for m in f["members"]]
    assert max(shown) == pytest.approx(z[ctx.fit].max(), abs=1e-3) and min(shown) == pytest.approx(z[ctx.fit].min(), abs=1e-3)
    assert "standardised" in render_markdown(d)


@pytest.fixture
def blind(activations, tmp_path):
    """A blind store over the test model in which every channel is repeated on the other half."""
    from cleangat.units import materialise, plan

    models = {"test": activations}
    units = materialise(plan(models, {}, per_stratum=4, rotated_per_model=3, random_init_per_model=0,
                             duplicate_fraction=0.99, seed=0), models, {}, tmp_path / "blind")
    return tmp_path / "blind", units


def test_a_flipped_unit_is_shown_the_other_half(inputs_dir, blind):
    store, units = blind
    ctx = load_context(inputs_dir, store, None)
    copy = next(u for u in units if u.flipped)
    for unit, half in ((copy, ~ctx.fit), (next(u for u in units if u.layer == copy.layer and u.index == copy.duplicate_of), ctx.fit)):
        d = build_dossier(ctx, "blind", unit.layer, unit.index)
        nodes = [m["node"] for pole in ("positive", "negative") for f in d[pole]["families"] for m in f["members"]]
        assert all(half[n] for n in nodes)
    # the two labellers of one unit see disjoint strongest lists, and each check fits on its own half
    label = {"positive": {"text": "hubs", "rule": {"log1p": {"degree": {}}}}, "negative": None}
    flipped, plain = check(ctx, copy.layer, copy.index, label), check(ctx, copy.layer, copy.duplicate_of, label)
    assert flipped["fit_r2"] != pytest.approx(plain["fit_r2"])
    assert all((~ctx.fit)[row["node"]] for row in flipped["under_predicted"])


def test_a_blind_store_cannot_be_read_with_a_replacement_sweep(inputs_dir, blind, tmp_path):
    store, _ = blind
    with pytest.raises(ValueError, match="blind store"):
        load_context(inputs_dir, store, tmp_path)


def test_a_rule_pointing_away_from_the_pole_is_judged_on_nothing():
    fit = np.ones(200, dtype=bool)
    high = np.zeros(200, dtype=bool)
    high[:2] = True
    flagged = np.ones(200, dtype=bool)
    out = dossier.selection_accuracy(fit, high, flagged, -np.arange(200.0) - 1.0)
    assert (out["precision_at_top"], out["judged_on"], out["tied_at_cut"]) == (0.0, 0, 0)
    assert dossier.selection_accuracy(fit, high, flagged, 200.0 - np.arange(200.0))["precision_at_top"] == 1.0


def test_a_negative_pole_term_is_ranked_by_its_own_value(inputs_dir, activations):
    """Signing a term by its pole judged every negative-pole term on no nodes: 0% whatever it named."""
    ctx = load_context(inputs_dir, activations, None)
    degree = np.log1p(ctx.facts.degree)
    z = -degree + 0.01 * np.random.default_rng(0).standard_normal(len(degree))
    pole = {"text": "hubs sit low", "rule": [{"log1p": {"degree": {}}}, {"type": "Gene"}]}
    stats = dossier.pole_accuracy(ctx, z, pole, sign=-1, quantile=0.2, weights=[-1.0, 0.0])
    by_degree, by_type = stats["per_term"]
    assert by_degree["judged_on"] > 0 and by_degree["precision_at_top"] >= 0.8  # the term that is the pole
    assert by_type["judged_on"] > 0 and by_type["precision_at_top"] < by_degree["precision_at_top"]
    # and the same term on the pole it does not describe picks out none of it
    wrong = dossier.pole_accuracy(ctx, z, pole, sign=+1, quantile=0.2, weights=[-1.0, 0.0])["per_term"][0]
    assert wrong["precision_at_top"] == 0.0


def test_suggest_scores_negative_candidates(inputs_dir, activations):
    ctx = load_context(inputs_dir, activations, None)
    z = -np.log1p(ctx.facts.degree) + 0.01 * np.random.default_rng(0).standard_normal(ctx.facts.nodes.num_nodes)
    negative = [row for row in dossier.suggest(ctx, z, top=40) if row["pole"] == "negative"]
    assert negative and all(row["judged_on"] > 0 for row in negative)


def test_a_full_pole_is_not_sized_in_the_check_output():
    fit = np.ones(1000, dtype=bool)
    high = np.zeros(1000, dtype=bool)
    high[:10] = True
    broad = dossier.selection_accuracy(fit, high, np.ones(1000, dtype=bool), 1000.0 - np.arange(1000.0))
    narrow = dossier.selection_accuracy(fit, high, np.arange(1000) < 4, (np.arange(1000) < 4).astype(float))
    assert broad["full_pole"] and not narrow["full_pole"] and narrow["judged_on"] == 4
    # the size of a full pole differs between the two halves of the nodes, so the check does not print it
    assert "10" not in dossier._judged(broad) and dossier._judged(narrow) == "4"


def test_counts_of_graph_facts_do_not_depend_on_the_half_shown(inputs_dir, blind):
    """A duplicate shown the complementary half must not print different counts from the rest of its batch."""
    store, units = blind
    ctx = load_context(inputs_dir, store, None)
    copy = next(u for u in units if u.flipped)
    flipped, plain = build_dossier(ctx, "blind", copy.layer, copy.index), build_dossier(ctx, "blind", copy.layer, copy.duplicate_of)

    def graph_counts(d):
        found = {}
        for block in d["within_type"]:
            found[("type", block["type"])] = block["nodes"]
        for side in ("highest", "lowest"):
            for group in d["source_means"][side]:
                found[("source", group["group"])] = group["nodes"]
        for row in d["correlations"]["positive"] + d["correlations"]["negative"]:
            found[("feature", json.dumps(row["feature"], sort_keys=True))] = row["nodes_with_any"]
        for pole in ("positive", "negative"):
            for mix in d[pole]["type_mix"]:
                found[("share", mix["type"])] = mix["graph_share"]
            assert d[pole]["wider"]["share"] == 0.01 and "nodes" not in d[pole]["wider"]
        return found

    a, b = graph_counts(flipped), graph_counts(plain)
    shared = set(a) & set(b)
    assert len(shared) >= 5 and all(a[k] == b[k] for k in shared)
    nodes = ctx.facts.nodes
    for (kind, name), count in a.items():
        if kind == "type":
            assert count == int((nodes.primary_type == nodes.type_id(name)).sum())  # the whole graph, not a half


def _stats(**changes):
    base = {"precision_at_top": 0.407, "judged_on": 1063, "full_pole": False, "tied_at_cut": 722, "precision": 0.407,
            "nodes_the_rule_touches": 1063, "names": 1063, "recall": 0.272, "ceiling": 0.272, "base_rate": 0.01, "per_term": [], "hits_share": []}
    return {**base, **changes}


def _brief(pole):
    return dossier.brief({"fit_r2": 0.2, "type_only_fit_r2": 0.1, "added_by_label": 0.1, "coefficients": {}, "poles": {"positive": pole},
                          "under_predicted": [], "over_predicted": []})


def test_the_at_best_bound_is_printed_only_where_it_holds():
    # a rule naming fewer nodes than a full pole is judged on the nodes it names and can beat its recall
    assert "at best" not in _brief(_stats())
    full = _brief(_stats(full_pole=True, judged_on=1589, precision_at_top=0.16))
    assert "at best 27.2%" in full and "PRECISION 16.0%" in full


def test_a_pole_judged_on_no_node_is_not_given_a_precision():
    text = _brief(_stats(precision_at_top=0.0, judged_on=0, tied_at_cut=0,
                         per_term=[{"precision_at_top": 0.0, "judged_on": 0, "precision": 0.081, "names": 15153, "recall": 0.77},
                                   {"precision_at_top": 0.084, "judged_on": 1589, "full_pole": True, "precision": 0.084, "names": 15153, "recall": 0.77}]))
    assert "positive: NOT SCORED" in text and "PRECISION 0.0%" not in text
    assert "term[0] alone: NOT SCORED" in text and "term[1] alone: PRECISION 8.4%" in text


def test_a_tiny_wrong_sign_coefficient_is_not_reported(inputs_dir, activations, monkeypatch):
    ctx = load_context(inputs_dir, activations, None)
    label = {"positive": {"text": "hubs", "rule": {"log1p": {"degree": {}}}}, "negative": None}
    monkeypatch.setattr(dossier, "predict", lambda *a, **k: _Fitted(ctx, -0.019))
    assert check(ctx, 1, 0, label, examples=1)["sign_warnings"] == []
    monkeypatch.setattr(dossier, "predict", lambda *a, **k: _Fitted(ctx, -0.4))
    (warning,) = check(ctx, 1, 0, label, examples=1)["sign_warnings"]
    assert "pulling the other way (coefficient -0.400)" in warning


class _Fitted:
    """A fit whose one coefficient is given, to exercise the warning at a chosen size."""

    def __init__(self, ctx, coefficient):
        self.values = np.zeros(ctx.facts.nodes.num_nodes)
        self.coefficients = {"positive[0]": coefficient}


def test_stamp_says_it_stamped(inputs_dir, activations, tmp_path, capsys):
    path = tmp_path / "L1_C000.json"
    path.write_text(json.dumps({"positive": {"text": "hubs", "rule": {"log1p": {"degree": {}}}}, "negative": None}))
    main(["check", f"--inputs-dir={inputs_dir}", f"--activations-dir={activations}", "--run=test", "--unit=1:0", f"--label={path}", "--stamp"])
    assert "STAMPED: label accepted" in capsys.readouterr().out and "fit_r2" in json.loads(path.read_text())
