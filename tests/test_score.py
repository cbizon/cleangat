import json

import numpy as np
import pytest
import torch

from cleangat.extract import extract
from cleangat.features import build_graph_facts
from cleangat.replace import fit_mask
from cleangat.score import load_labels, main, type_values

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
    assert set(unit["replacement"]) == {"mean", "type", "label"}
    assert unit["replacement"]["mean"]["recovered_kl"] in (0.0,) or np.isnan(unit["replacement"]["mean"]["recovered_kl"])
    together = full["layers_together"]
    assert set(together) == {"1", "3"} and together["3"]["channels"] == [0, 5]
    assert set(together["3"]) == {"channels", "mean", "type", "label"}
    assert together["3"]["mean"]["recovered"] == 0.0


def test_main_needs_labels(inputs_dir, checkpoint, setup, tmp_path):
    acts, _ = setup
    empty = tmp_path / "none"
    empty.mkdir()
    with pytest.raises(SystemExit, match="No labels"):
        main([f"--inputs-dir={inputs_dir}", f"--checkpoint={checkpoint}", f"--activations-dir={acts}",
              f"--labels-dir={empty}", f"--output={tmp_path / 'x.json'}", "--device=cpu"])
