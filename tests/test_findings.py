import json

from cleangat import findings


def _score(level):
    return {"mrr": level, "mrr_with_twin": 1.5 * level, "mrr_without_twin": 0.5 * level,
            "by_overlap": [{"low": i / 10, "high": (i + 1) / 10, "edges": 500, "mrr": level * (i + 1) / 10} for i in range(10)],
            "by_degree": {"lower": [{"low": low, "high": 2 * low or 1, "edges": 400, "mrr": level} for low in (0, 1, 2, 4, 8)]}}


def _result():
    runs = ("similarity", "rotate_lr0.001", "rotate_lr0.01", "distmult_lr0.001", "distmult_lr0.01", "free_L0", "free_L3", "gat")
    bins = [{"low": i / 10, "high": (i + 1) / 10, "edges": 500} for i in range(10)]
    return {"held_out": {"sampled": 5000, "with_twin": 0.5, "by_overlap": bins}, "scores": {run: _score(0.1 + 0.04 * i) for i, run in enumerate(runs)}}


def test_the_better_run_is_taken_and_a_model_that_reads_text_never_is():
    results = {"robokop": _result(), "hetionet": _result()}
    assert findings.best(results, "hetionet", ("rotate_lr0.001", "rotate_lr0.01")) == results["hetionet"]["scores"]["rotate_lr0.01"]
    # the GAT over fixed vectors scores highest in both, but on ROBOKOP those vectors are text
    assert findings.best(results, "hetionet", findings.MODELS["gat"][2]) == results["hetionet"]["scores"]["gat"]
    assert findings.best(results, "robokop", findings.MODELS["gat"][2]) == results["robokop"]["scores"]["free_L3"]


def test_every_figure_is_written_from_the_command_line(tmp_path, capsys):
    data = tmp_path / "data"
    files = {f"clean_models/{'primekg_reversed' if graph == 'primekg' else graph}.json": _result() for graph in findings.GRAPHS}
    rules = {key: {"mrr": mrr, "no_twin": mrr / 2} for key, mrr in
             (("lookup", 0.37), ("distmult", 0.24), ("counting/5/max", 0.1), ("counting/100/max", 0.2), ("counting/100/max+0.3", 0.3), ("counting/100/max+3.0", 0.35))}
    files |= {f"distmult_rules_clean/robokop/scores_{split}.json": {"scores": rules} for split in ("valid", "test")}
    for name, content in files.items():
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        (data / name).write_text(json.dumps(content))
    findings.main(["--data-dir", str(data), "--figures-dir", str(tmp_path / "figures")])
    written = sorted(path.name for path in (tmp_path / "figures").iterdir())
    assert written == [f"findings-{name}.png" for name in ("curves", "degree", "graphs", "layers", "models", "rules")]
    assert all((tmp_path / "figures" / name).stat().st_size > 10_000 for name in written) and "wrote 6 figures" in capsys.readouterr().out
