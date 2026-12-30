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
    np.save(tmp_path / "excluded.npy", np.array([], dtype=np.int64))
    monkeypatch.setattr(no_twins, "TWIN_OVERLAP", 0.0)  # every edge counts as having a twin, so no group is empty
    nodes = list(range(30))
    layer = {"effective_directions": 3.0, "top_share": 0.9, "leading": [{"share": 0.5, "high": nodes, "low": nodes[::-1]}]}
    (tmp_path / "readout.json").write_text(json.dumps({f"/x/{run}/checkpoint_epoch_0012": {"1": layer}
                                                         for run in ("residual_layernorm", "residual_layernorm_no_twins")}))
    (tmp_path / "metrics.jsonl").write_text(json.dumps({"epoch": 1, "loss": 0.3, "valid": {"mrr": 0.2, "relation_mean_mrr": 0.25,
                                                                                         "relations_averaged": 3, "num_triples": 40}}) + "\n")
    result = json.loads(json.dumps(no_twins.compute(inputs_dir, **files, readout=tmp_path / "readout.json", log=tmp_path / "metrics.jsonl",
                                                    excluded=tmp_path / "excluded.npy", sample=1000)))
    assert sum(g["number"] for g in result["kept_and_lost"]) == len(kept)
    for run in ("first", "no_twins"):
        assert sum(b["edges"] for b in result["overlap_curve"][run]) == len(kept)
    no_twins.figure_overlap(result["overlap_curve"], tmp_path / "overlap.png")
    assert (tmp_path / "overlap.png").stat().st_size
    assert set(result["layers"]) == {"residual_layernorm", "residual_layernorm_no_twins"}
    assert 0 <= result["layers"]["residual_layernorm"]["1"]["leading"][0]["high"]["family_share"] <= 1
    assert result["baseline"]["all"]["edges"] == len(valid) and result["first"]["all"]["edges"] == len(kept)
    for run in ("baseline", "first", "no_twins"):
        assert result[run]["twin"]["edges"] + result[run]["no_twin"]["edges"] == result[run]["all"]["edges"]
    text = no_twins.page(result)
    assert "Trained without the families" in text and "## 3. By relation" in text
    assert "## 4. The layers" in text and "| 1 | 0.300 | 0.200 | 0.250 |" in text and "## 6." not in text
    curve = {run: result["overlap_curve"]["first"] for run in no_twins.RUN_TITLES}
    thinnings = {"edges": 10, "sampled": 10, "curve": curve, "by_full_overlap": curve, "all": dict.fromkeys(curve, 0.2), "own_twin_share": dict.fromkeys(curve, 0.5)}
    assert "## 6. Thinning at 50%" in no_twins.page(result, thinnings)


def test_compute_refuses_runs_ranked_on_different_edges(inputs_dir, tmp_path):
    valid = load_inputs(inputs_dir).triples["valid"]
    rng = np.random.default_rng(0)
    files = {"baseline": _ranks(tmp_path / "b.npz", valid, rng), "first": _ranks(tmp_path / "f.npz", valid, rng),
             "no_twins": _ranks(tmp_path / "n.npz", valid.take(np.arange(len(valid))[::-1]), rng)}
    with pytest.raises(ValueError, match="same edges"):
        no_twins.compute(inputs_dir, **files, readout=tmp_path / "none.json", log=tmp_path / "none.jsonl", excluded=tmp_path / "none.npy")


def test_by_overlap_puts_each_edge_in_its_tenth():
    bins = no_twins.by_overlap(np.array([0.0, 0.05, 0.55, 1.0]), np.array([0.2, 0.4, 0.5, 1.0]))
    assert [b["edges"] for b in bins] == [2, 0, 0, 0, 0, 1, 0, 0, 0, 1]
    assert bins[0]["mrr"] == pytest.approx(0.3) and bins[1]["mrr"] is None and bins[9]["mrr"] == 1.0


def test_compare_thinnings_reads_each_run_against_its_own_graph(inputs_dir, tmp_path):
    valid = load_inputs(inputs_dir).triples["valid"]
    np.save(tmp_path / "out.npy", np.arange(0, 10))
    kept = valid.take(np.flatnonzero(~(np.isin(valid.src, np.arange(10)) | np.isin(valid.dst, np.arange(10)))))
    ranks = {run: _ranks(tmp_path / f"{run}.npz", kept, np.random.default_rng(i)) for i, run in enumerate(no_twins.RUN_TITLES)}
    excluded = {"first": None, "no_twins": tmp_path / "out.npy", "no_twins_050": tmp_path / "out.npy"}
    result = json.loads(json.dumps(no_twins.compare_thinnings(inputs_dir, ranks, excluded, sample=1000)))
    for run in no_twins.RUN_TITLES:
        assert sum(b["edges"] for b in result["curve"][run]) == len(kept) == result["edges"]
        assert [b["edges"] for b in result["by_full_overlap"][run]] == [b["edges"] for b in result["by_full_overlap"]["first"]]
    no_twins.figure_overlap(result["curve"], tmp_path / "three.png")
    assert (tmp_path / "three.png").stat().st_size
    ranks["no_twins"] = _ranks(tmp_path / "other.npz", valid, np.random.default_rng(5))
    with pytest.raises(ValueError, match="same edges"):
        no_twins.compare_thinnings(inputs_dir, ranks, excluded)
