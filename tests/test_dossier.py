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
        assert sum(f["family_size"] for f in p["families"]) <= 10
        assert p["num_families"] >= len(p["families"]) >= 1
        assert sum(m["share"] for m in p["type_mix"]) == pytest.approx(1.0)
        assert all(ctx.fit[f["node"]] for f in p["families"])  # held-out nodes stay hidden
    values = [f["value"] for f in d["positive"]["families"]]
    assert values == sorted(values, reverse=True)
    assert d["correlations"]["positive"][0]["r"] >= d["correlations"]["negative"][0]["r"]
    assert set(d["middle"]) == {"99.0-99.9%", "90-99%", "45-55%", "1-10%", "0.1-1%"}
    page = render_markdown(d)
    assert "## Positive pole" in page and "Importance" in page and "type alone" in page


def test_type_only_r2_is_one_for_a_unit_that_is_its_type(inputs_dir, activations):
    ctx = load_context(inputs_dir, activations, None)
    z = ctx.facts.nodes.primary_type.astype(np.float64) * 3.0
    assert dossier.type_only_r2(ctx, z) == pytest.approx(1.0)


def test_check_reports_fit_misses_and_false_alarms(inputs_dir, activations):
    ctx = load_context(inputs_dir, activations, None)
    label = {"positive": {"text": "genes", "rule": {"type": "Gene"}}, "negative": {"text": "hubs", "rule": {"ge": [{"degree": {}}, 25]}}}
    out = check(ctx, 1, 0, label, examples=3)
    assert set(out["poles"]) == {"positive", "negative"}
    pos = out["poles"]["positive"]
    assert 0.0 <= pos["share_of_top_200_the_rule_covers"] <= 1.0
    assert all(m["type"] != "Gene" for m in pos["missed"])
    assert all(f["type"] == "Gene" for f in pos["false_alarms"]) and len(pos["false_alarms"]) <= 3
    assert out["fit_r2"] <= 1.0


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
    main(["check", *common, "--unit=3:1", f"--label={label}"])
    assert "fit_r2" in json.loads(capsys.readouterr().out)
    label.write_text(json.dumps({"positive": {"text": "x", "rule": {"type": "Planet"}}}))
    with pytest.raises(SystemExit, match="label rejected"):
        main(["check", *common, "--unit=3:1", f"--label={label}"])
