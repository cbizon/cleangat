"""The dashboard builder, run on the outputs of the whole pipeline over the synthetic graph."""

import json

import pytest
import torch

from cleangat import dashboard_data, dossier, replace, score
from cleangat.extract import extract


@pytest.fixture
def pipeline(inputs_dir, checkpoint, tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard_data, "RUNS", {"tiny": "checkpoint_epoch_0001"})
    monkeypatch.setattr(dossier, "TOP", 10)
    monkeypatch.setattr(dossier, "MIN_SUPPORT", 2)
    data = tmp_path / "data"
    acts = data / "activations" / "tiny" / "checkpoint_epoch_0001"
    extract(inputs_dir, checkpoint, acts, torch.device("cpu"), top_k=5, max_block_edges=50)
    common = [f"--inputs-dir={inputs_dir}", f"--checkpoint={checkpoint}", "--device=cpu"]
    replace.main(common + [f"--output-dir={data / 'replacement' / 'tiny' / 'checkpoint_epoch_0001'}", "--num-loss-triples=40",
                           "--num-rank-triples=10", "--max-block-edges=50", "--whole-layers", "--weak-fractions", "0.9", "0.922",
                           "--units", "all"])
    labels = data / "labels" / "tiny"
    dossier.main(["write", f"--inputs-dir={inputs_dir}", f"--activations-dir={acts}", "--run=tiny",
                  f"--out-dir={labels / 'dossiers'}", "--units", "1:1", "3:4"])
    (labels / "labels").mkdir(parents=True)
    for layer, channel in ((1, 1), (3, 4)):
        (labels / "labels" / f"L{layer}_C{channel:03d}.json").write_text(json.dumps({
            "layer": layer, "channel": channel, "verdict": "feature", "summary": "s", "confidence": "low", "evidence": "e",
            "pole_verdicts": {"positive": "feature", "negative": None},
            "positive": {"text": "hubs", "rule": {"log1p": {"degree": {}}}}, "negative": None,
        }))
    score.main(common + [f"--activations-dir={acts}", f"--labels-dir={labels / 'labels'}", f"--output={labels / 'scores.json'}"])
    return data


def test_build_writes_units_labels_and_layers(inputs_dir, pipeline, tmp_path):
    out = tmp_path / "dashboard"
    counts = dashboard_data.build(pipeline, inputs_dir, out)
    assert counts == {"units": 24, "labels": 2, "layers": 3}
    units = json.loads((out / "units.json").read_text())
    assert sum(u["labelled"] for u in units) == 2
    labelled = next(u for u in units if u["unit"] == "3:4")
    assert labelled["verdict"] == "feature" and "label_recovered_kl" in labelled
    assert labelled["key"] == "tiny/3:4" and len({u["key"] for u in units}) == len(units)
    assert all(0 < u["pos_purity"] <= 1 and u["pos_families"] >= 1 for u in units)
    labels = json.loads((out / "labels.json").read_text())
    assert labels[0]["positive_text"] == "hubs" and labels[0]["negative_text"] is None
    assert json.loads(labels[0]["positive_rule"]) == {"log1p": {"degree": {}}}
    assert json.loads(labels[0]["positive_families"])[0]["family_size"] >= 1
    layers = json.loads((out / "layers.json").read_text())
    assert [row["layer"] for row in layers] == [1, 2, 3]
    assert layers[2]["labelled_units"] == 1 and "together_label_recovered_kl" in layers[2]
    assert "labelled_units" not in layers[1]  # no labels at layer 2
    # undefined ratios are null, never NaN, so the files stay valid JSON
    assert "NaN" not in (out / "units.json").read_text() + (out / "layers.json").read_text()


def test_build_without_labels(inputs_dir, pipeline, tmp_path):
    (pipeline / "labels" / "tiny" / "scores.json").unlink()
    counts = dashboard_data.build(pipeline, inputs_dir, tmp_path / "d")
    assert counts == {"units": 24, "labels": 0, "layers": 3}


def test_build_families_lists_every_top_node_with_its_family(inputs_dir, pipeline, tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard_data, "TOP", 10)
    monkeypatch.setattr(dashboard_data, "NEAR_LOW", -1.0)  # call every split a near miss, so the file is exercised
    counts = dashboard_data.build_families(pipeline, inputs_dir, tmp_path / "d")
    assert counts == {"tiny_1": 160, "tiny_2": 160, "tiny_3": 160}  # 8 channels x 2 poles x 10 nodes
    assert sorted(f.name for f in (tmp_path / "d").glob("families_*")) == [f"families_tiny_{l}_0.json" for l in (1, 2, 3)]
    members = json.loads((tmp_path / "d" / "families_tiny_3_0.json").read_text())
    pole = [m for m in members if m["key"] == "tiny/3:4" and m["pole"] == "negative"]
    assert [m["rank"] for m in pole] == list(range(1, 11))
    assert all(m["size"] == sum(o["family"] == m["family"] for o in pole) for m in pole)
    assert all((m["closest"] is None) == (m["size"] == 1) for m in pole)
    near = json.loads((tmp_path / "d" / "near_tiny_3_0.json").read_text())
    assert near and all(n["family_a"] != n["family_b"] for n in near if n["key"] == "tiny/3:4")
