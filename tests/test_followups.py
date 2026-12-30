import json

import numpy as np

from cleangat import followups


def _bins(**values):
    return [{"low": i / 10, "high": (i + 1) / 10, "edges": 500} | {key: level * (i + 1) / 10 for key, level in values.items()} for i in range(10)]


def _held_out():
    return {"sampled": 5000, "with_twin": 0.5, "median_overlap": 0.45, "by_overlap": _bins()}


def _scores(names):
    return {name: {"mrr": 0.4, "mrr_no_stand_in": 0.3, "by_overlap": _bins(mrr=0.9)} for name in names}


def _files():
    group = {"gat": 0.39, "lookup": 0.26, "gap": 0.13}
    variant = {"twin_share": 0.07, "groups": {"all": group}, "not_gained_by_original_overlap": _bins(gat=0.9, lookup=0.7)}
    names = {name for kind in followups.KINDS for name, _ in followups.variants(kind)}
    robokop = [key for key, _, _ in followups.LADDER] + list(followups.FITS) + ["lookup_gat", "lookup_distmult"]
    runs = ["here/robokop/distmult_normal", "models/distmult_lr0.001", "models/distmult_lr0.01", "models/mlp_lr0.001", "models/mlp_lr0.01",
            "here/robokop/mlp_xavier_lr0.001", "here/robokop/mlp_xavier_lr0.01"]
    files = {
        "graph_surgery/clones.json": {"variants": {name: variant for name in names}},
        "graph_surgery/fb15k237_all_025.json": {"held_out": _held_out()},
        "distmult/lookalikes_robokop.json": {"scores": _scores(robokop)},
        "distmult/lookalikes_fb15k237.json": {"scores": _scores(["vectors_xavier_L0_distmult", "vectors_xavier_L3_distmult"])},
        "distmult/runs.json": {name: {"ranked": {"mrr": 0.4}} for name in runs},
    }
    thinned = {f"{key}_{graph}": {"mrr": 0.2} for key in ("lookup", "gat_text", "gat_random") for graph in ("full", "thinned")}
    files |= {f"graph_surgery/robokop_{name}.json": {"held_out": _held_out(), "edges": {"valid": 1000}, "scores": thinned} for name in followups.THINNINGS}
    files |= {f"distmult/train_fit/train_ranks_{key}.json": {"mrr": 0.6} for key in followups.FITS}
    files |= {f"other_graphs/models/{graph}.json": {"held_out": _held_out()} for graph in ("fb15k237", "robokop")}
    return files


def test_variants_start_from_the_unchanged_graph():
    assert followups.variants("all")[0] == ("fb15k237_seed0", 0)
    assert followups.variants("train")[2] == ("fb15k237_train_025", 25)


def test_bins_leave_out_thin_ones():
    rows = _bins(mrr=1.0)
    rows[3]["edges"] = 49
    x, y = followups._bins(rows, "mrr")
    assert len(x) == len(y) == 9 and not np.isclose(x, 0.35).any()


def test_every_figure_is_written_from_the_command_line(tmp_path, capsys):
    for name, content in _files().items():
        path = tmp_path / "data" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content))
    followups.main(["--data-dir", str(tmp_path / "data"), "--figures-dir", str(tmp_path / "figures")])
    written = sorted(p.name for p in (tmp_path / "figures").iterdir())
    assert written == [f"followup-{name}.png" for name in ("bystanders", "clones", "distributions", "fit", "ladder", "layers", "own-lookup", "start", "thinned")]
    assert all((tmp_path / "figures" / name).stat().st_size > 10_000 for name in written)
    assert "wrote 9 figures" in capsys.readouterr().out
