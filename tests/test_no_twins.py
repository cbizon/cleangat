import json

import numpy as np
import pytest

from cleangat import no_twins
from cleangat.graph_data import load_inputs


def test_averages_count_a_relation_once_and_skip_thin_ones():
    reciprocal = np.concatenate([np.full((30, 2), 1.0), np.full((20, 2), 0.5), np.full((5, 2), 0.1)])
    rel = np.repeat([0, 1, 2], [30, 20, 5])
    out = no_twins.averages(reciprocal, rel)
    assert out["edges"] == 55 and out["relations"] == 2
    assert out["relation"] == pytest.approx(0.75)
    assert out["edge"] == pytest.approx((30 + 10 + 0.5) / 55)
    assert no_twins.averages(reciprocal[:0], rel[:0])["edge"] is None


def _ranks(path, triples, rng):
    np.savez(path, src=triples.src, rel=triples.rel, dst=triples.dst,
             ranks=rng.integers(1, 10, (len(triples), 2)), rivals=np.full((len(triples), 2), 9))
    return path


def test_compute_and_page(inputs_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(no_twins, "LIPID_RELATIONS", ("treats",))
    monkeypatch.setattr(no_twins, "MIN_RELATION_TRIPLES", 1)
    monkeypatch.setattr(no_twins.averages, "__defaults__", (1,))
    valid = load_inputs(inputs_dir).triples["valid"]
    rng = np.random.default_rng(0)
    kept = valid.take(np.arange(0, len(valid), 2))
    files = {"baseline": _ranks(tmp_path / "b.npz", valid, rng), "first": _ranks(tmp_path / "f.npz", kept, rng),
             "no_twins": _ranks(tmp_path / "n.npz", kept, rng)}
    result = json.loads(json.dumps(no_twins.compute(inputs_dir, **files, sample=1000)))
    assert result["baseline"]["all"]["edges"] == len(valid) and result["first"]["all"]["edges"] == len(kept)
    for run in ("baseline", "first", "no_twins"):
        assert result[run]["twin"]["edges"] + result[run]["no_twin"]["edges"] == result[run]["all"]["edges"]
    text = no_twins.page(result)
    assert "Trained without twins" in text and "## 3. By relation" in text


def test_compute_refuses_runs_ranked_on_different_edges(inputs_dir, tmp_path):
    valid = load_inputs(inputs_dir).triples["valid"]
    rng = np.random.default_rng(0)
    files = {"baseline": _ranks(tmp_path / "b.npz", valid, rng), "first": _ranks(tmp_path / "f.npz", valid, rng),
             "no_twins": _ranks(tmp_path / "n.npz", valid.take(np.arange(len(valid))[::-1]), rng)}
    with pytest.raises(ValueError, match="same edges"):
        no_twins.compute(inputs_dir, **files)
