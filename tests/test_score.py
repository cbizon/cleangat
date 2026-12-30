import json

import numpy as np
import pytest
import torch

from cleangat.extract import extract
from cleangat.features import build_graph_facts
from cleangat.replace import fit_mask
from cleangat.rules import predict
from cleangat.score import blind_sink, held_out_scores, load_labels, main, type_values
from cleangat.units import load_key, materialise, plan, write_key

CPU = torch.device("cpu")


def _label(layer, channel, **extra):
    return {"layer": layer, "channel": channel, "verdict": "feature",
            "positive": {"text": "hubs", "rule": {"log1p": {"degree": {}}}}, "negative": None, **extra}


@pytest.fixture
def setup(inputs_dir, checkpoint, tmp_path):
    acts = tmp_path / "acts"
    extract(inputs_dir, checkpoint, acts, CPU, top_k=5, max_block_edges=50)
    labels = tmp_path / "labels"
    labels.mkdir()
    for layer, channel in ((1, 2), (3, 0), (3, 5)):
        (labels / f"L{layer}_C{channel:03d}.json").write_text(json.dumps(_label(layer, channel)))
    return acts, labels


def test_load_labels_checks_the_unit_matches_the_file(tmp_path):
    (tmp_path / "L1_C002.json").write_text(json.dumps(_label(1, 3)))
    with pytest.raises(ValueError, match="labels unit 1:3"):
        load_labels(tmp_path)


def test_type_values_are_per_type_means_on_the_fitting_half(inputs_dir):
    facts = build_graph_facts(inputs_dir)
    fit = fit_mask(facts.nodes.num_nodes, 0)
    z = np.random.default_rng(0).standard_normal(facts.nodes.num_nodes)
    values = type_values(facts, z, fit)
    for t in range(len(facts.nodes.type_names)):
        members = facts.nodes.primary_type == t
        assert np.allclose(values[members], z[members & fit].mean())


def test_main_scores_held_out_fit_and_replacement(inputs_dir, checkpoint, setup, tmp_path):
    acts, labels = setup
    out = tmp_path / "scores.json"
    common = [f"--inputs-dir={inputs_dir}", f"--checkpoint={checkpoint}", f"--activations-dir={acts}",
              f"--labels-dir={labels}", f"--output={out}", "--device=cpu"]
    main(common + ["--no-replacement"])
    quick = json.loads(out.read_text())
    assert [(u["layer"], u["channel"]) for u in quick["units"]] == [(1, 2), (3, 0), (3, 5)]
    # precision travels with the fit: a label can name the right nodes while adding almost no R^2
    for unit in quick["units"]:
        assert set(unit["precision"]) == {"positive"}
        stats = unit["precision"]["positive"]
        assert 0.0 <= stats["precision"] <= 1.0 and 0.0 <= stats["precision_at_top"] <= 1.0
        assert stats["names"] > 0 and stats["base_rate"] > 0
    assert all(u["added_r2"] == pytest.approx(u["held_out_r2"] - u["type_only_r2"]) for u in quick["units"])
    assert "layers_together" not in quick

    main(common)
    full = json.loads(out.read_text())
    unit = full["units"][1]
    assert set(unit["replacement"]) == {"mean", "type", "label", "shuffled"}
    assert set(unit["replacement_contrasts"]) == {"shuffled-label", "mean-label"}
    assert unit["replacement"]["mean"]["recovered_kl"] in (0.0,) or np.isnan(unit["replacement"]["mean"]["recovered_kl"])
    together = full["layers_together"]
    assert set(together) == {"1", "3"} and together["3"]["channels"] == [0, 5]
    assert set(together["3"]) == {"channels", "mean", "type", "label", "shuffled"}
    assert together["3"]["mean"]["recovered"] == 0.0


def test_main_needs_labels(inputs_dir, checkpoint, setup, tmp_path):
    acts, _ = setup
    empty = tmp_path / "none"
    empty.mkdir()
    with pytest.raises(SystemExit, match="No labels"):
        main([f"--inputs-dir={inputs_dir}", f"--checkpoint={checkpoint}", f"--activations-dir={acts}",
              f"--labels-dir={empty}", f"--output={tmp_path / 'x.json'}", "--device=cpu"])


THRESHOLDS = {"added_r2": 0.02, "precision_lift": 3.0, "block_share": 0.6, "text_added_r2": 0.05, "type_r2": 0.5,
              "redundancy_r": 0.8, "min_ablation_kl": 1e-4, "shuffle_z": 3.0}


@pytest.fixture
def blind(inputs_dir, checkpoint, tmp_path):
    """A blind store over two "models" (the test checkpoint under two names) and an untrained copy, every unit labelled."""
    acts, untrained = tmp_path / "acts", tmp_path / "untrained"
    extract(inputs_dir, checkpoint, acts, CPU, top_k=5, max_block_edges=50)
    extract(inputs_dir, checkpoint, untrained, CPU, top_k=5, max_block_edges=50, random_init_seed=1)
    models, random_init = {"a": acts, "b": acts}, {"a": untrained}
    units = materialise(plan(models, random_init, per_stratum=2, rotated_per_model=1, random_init_per_model=2,
                             duplicate_fraction=0.5, seed=0), models, random_init, tmp_path / "blind")
    write_key(tmp_path / "key.json", units, {"seed": 0})
    labels = tmp_path / "labels"
    labels.mkdir()
    for unit in units:
        label = _label(unit.layer, unit.index, guess={"model": unit.model, "real": unit.kind == "channel"})
        (labels / f"L{unit.layer}_C{unit.index:03d}.json").write_text(json.dumps(label))
    (tmp_path / "thresholds.json").write_text(json.dumps(THRESHOLDS))
    return acts, tmp_path / "blind", tmp_path / "key.json", labels, tmp_path / "thresholds.json", units


def test_blind_scoring_reads_the_key(inputs_dir, checkpoint, blind, tmp_path):
    _, store, key, labels, thresholds, units = blind
    out = tmp_path / "scores.json"
    common = [f"--inputs-dir={inputs_dir}", f"--checkpoint={checkpoint}", f"--activations-dir={store}",
              f"--labels-dir={labels}", f"--output={out}", "--device=cpu"]
    with pytest.raises(ValueError, match="needs its key"):
        main(common + ["--no-replacement"])
    with pytest.raises(SystemExit, match="--model must name"):
        main(common + [f"--key={key}"])
    main(common + [f"--key={key}", "--model=a", f"--thresholds={thresholds}"])
    scores = json.loads(out.read_text())
    by_unit = {(u["layer"], u["channel"]): u for u in scores["units"]}
    assert len(by_unit) == len(units)
    for unit in units:
        record = by_unit[(unit.layer, unit.index)]
        assert (record["kind"], record["model"], record["source_channel"], record["flipped"]) == (unit.kind, unit.model, unit.channel, unit.flipped)
        # only model a's real channels go into model a; nulls, the other model and duplicates do not
        replaced = unit.kind == "channel" and unit.model == "a" and unit.duplicate_of is None
        assert ("replacement" in record) == replaced
        assert set(record["text_probe"]) == {"r2", "added_to_type", "label_then_probe_r2", "added_to_label"}
        assert record["computed"]["verdict"] in {"feature", "block", "text", "type", "unclear"}
        assert ("beats_shuffle" in record["computed"]) == replaced
    assert scores["blinding"]["model"]["accuracy"] == 1.0  # the fixture's guesses are the key
    assert scores["blinding"]["real"]["balanced_accuracy"] == 1.0
    copies = [u for u in units if u.duplicate_of is not None]
    assert scores["duplicates"]["same"]["n"] + scores["duplicates"]["complementary"]["n"] == len(copies)
    assert scores["duplicates"]["complementary"]["n"] == sum(u.flipped for u in copies)
    # the same rule on the same unit, fitted on the same half, is the same prediction
    assert all(p["correlation"] == pytest.approx(1.0) for p in scores["duplicates"]["same"]["pairs"])
    assert set(scores["nulls"]["a"]) == {"channel-rotated", "channel-random_init"} and set(scores["nulls"]["b"]) == {"channel-rotated"}
    assert set(scores["redundancy"]) == {"a", "b"} and scores["thresholds"] == THRESHOLDS
    replaced_channels = {(u.layer, u.channel) for u in units if u.kind == "channel" and u.model == "a" and u.duplicate_of is None}
    assert {(int(k), c) for k, v in scores["layers_together"].items() for c in v["channels"]} == replaced_channels


def test_blind_predictions_return_to_the_channels_own_scale(inputs_dir, blind):
    acts, store, key_path, labels, _, _ = blind
    facts = build_graph_facts(inputs_dir)
    fit = fit_mask(facts.nodes.num_nodes, 0)
    key = load_key(key_path)
    sent = {}
    sink, accepted = blind_sink(lambda layer, channel, mode, values: sent.__setitem__((layer, channel, mode), values), key, "a")
    held_out_scores(load_labels(labels), facts, store, fit, sink, key)
    assert accepted and {place for place in accepted.values()} == {(layer, channel) for layer, channel, _ in sent}
    for name, (layer, channel) in accepted.items():
        raw = np.load(acts / f"layer_{layer}.npy")[channel].astype(np.float64)
        direct = predict(_label(*name), facts, raw, fit).values  # the same label fitted to the channel itself
        assert np.allclose(sent[(layer, channel, "label")], direct, atol=1e-4 * raw.std())
        assert np.allclose(sent[(layer, channel, "type")], type_values(facts, raw, fit), atol=1e-4 * raw.std())
