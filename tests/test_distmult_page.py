import json

import pytest

from cleangat import distmult_page as page
from cleangat.evaluate import main as evaluate_main
from cleangat.kge import KGEConfig, train_kge
from cleangat.synthesis import BLUE, ORANGE
from cleangat.train import TrainConfig, train


@pytest.fixture
def roots(inputs_dir, tmp_path):
    train_kge(KGEConfig(inputs_dir=inputs_dir, output_dir=tmp_path / "a" / "small" / "distmult", model="distmult", dim=8, epochs=3, batch_size=64, eval_triples=20, eval_candidates=10, device="cpu"))
    train(TrainConfig(inputs_dir=inputs_dir, output_dir=tmp_path / "b", epochs=2, batch_size=64, hidden=8, heads=2, layers=1, fanouts=[3], eval_every=2, eval_triples=20,
                      eval_candidates=10, scorer="distmult", device="cpu"))
    run = tmp_path / "a" / "small" / "distmult"
    evaluate_main(["--inputs-dir", str(inputs_dir), "--best-of", str(run), "--split", "valid", "--num-candidates", "10", "--device", "cpu",
                   "--output", str(run / "valid_ranks_best.json"), "--ranks-output", str(run / "valid_ranks_best.npz")])
    return {"kge": tmp_path / "a", "gat": tmp_path / "b"}


def test_collect_finds_every_run_with_its_settings_log_and_ranked_score(roots):
    runs = page.collect(roots)
    assert set(runs) == {"kge/small/distmult", "gat"}
    kge, gat = runs["kge/small/distmult"], runs["gat"]
    assert kge["settings"]["model"] == "distmult" and kge["settings"]["dim"] == 8 and kge["epochs_run"] == 3 and len(kge["log"]) == 3
    assert kge["best"]["valid_mrr"] == max(row["valid_mrr"] for row in kge["log"])
    assert kge["ranked"]["epoch"] == kge["best"]["epoch"] and page.score_of(kge) == kge["ranked"]["mrr"]
    assert gat["settings"]["scorer"] == "distmult" and gat["settings"]["layers"] == 1 and gat["ranked"] is None
    assert [row["valid_mrr"] is None for row in gat["log"]] == [True, False] and page.score_of(gat) == gat["best"]["valid_mrr"]


def test_a_run_without_a_settings_file_is_collected_with_empty_settings(roots):
    (roots["gat"] / "config.json").unlink()
    assert page.collect(roots)["gat"]["settings"] == {} and page.collect(roots)["gat"]["epochs_run"] == 2


def test_collect_refuses_a_root_with_no_runs(tmp_path):
    with pytest.raises(FileNotFoundError, match="No run under"):
        page.collect({"empty": tmp_path})


def test_the_command_line_writes_the_collected_runs(roots, tmp_path, capsys):
    page.main(["collect", "--roots", *(f"{name}={path}" for name, path in roots.items()), "--output", str(tmp_path / "out" / "runs.json")])
    assert set(json.loads((tmp_path / "out" / "runs.json").read_text())) == {"kge/small/distmult", "gat"}
    assert "epochs_run" in capsys.readouterr().out
    with pytest.raises(ValueError, match="NAME=DIR"):
        page.main(["collect", "--roots", "nowhere", "--output", str(tmp_path / "x.json")])


def _scores(level):
    by_overlap = [{"low": b / 10, "high": (b + 1) / 10, "edges": 100 if b else 10, "mrr": level * (b + 1) / 10} for b in range(10)]
    by_degree = [{"low": 2**b, "high": 2 ** (b + 1), "edges": 200, "edges_with_twin": 50, "mrr_without_twin": level / (b + 1)} for b in range(5)]
    return {"by_overlap": by_overlap, "by_degree": {"lower": [{"low": 0, "high": 1, "edges": 3, "edges_with_twin": 0, "mrr_without_twin": 0.0}] + by_degree}}


def test_every_figure_is_drawn(tmp_path):
    page.figure_ladder([("DistMult", ORANGE, 0.54, 0.26), ("GAT", BLUE, 0.39, None)], "A title", tmp_path / "ladder.png", "MRR")
    page.figure_curves({"a": _scores(1.0), "b": _scores(0.5)}, [("a", "DistMult", ORANGE, "-"), ("b", "GAT", BLUE, "--")], "Curves", tmp_path / "curves.png")
    cells = {"FB15k-237": {(start, scorer, layers): 0.3 + 0.05 * layers for start in ("xavier", "normal") for scorer in ("mlp", "distmult") for layers in (0, 1, 3)},
             "Hetionet": {("xavier", "distmult", 3): 0.4, ("normal", "mlp", 3): 0.2}}
    page.figure_grid(cells, tmp_path / "grid.png")
    page.figure_sizes({"ROBOKOP": {"sizes": {16: 0.33, 64: 0.45, 256: 0.54}, "gat": 0.39, "lookup": 0.37}}, tmp_path / "sizes.png")
    log = [{"epoch": e, "loss": 0.5 / e, "valid_mrr": None if e % 2 else 0.1 * e} for e in range(1, 7)]
    page.figure_training([("DistMult", ORANGE, "-", log), ("GAT", BLUE, "-", log[:3])], tmp_path / "training.png")
    rows = [{"low": 0.0, "high": 0.0, "pairs": 5, "median": 0.0, "q25": -0.1, "q75": 0.1}] + [
        {"low": b / 10, "high": (b + 1) / 10, "pairs": 5 if b != 4 else 0} | ({"median": b / 10, "q25": b / 10 - 0.05, "q75": b / 10 + 0.05} if b != 4 else {}) for b in range(10)]
    page.figure_likeness({"vectors": {"distmult": {"by_overlap": rows}}}, [("distmult", "DistMult", ORANGE, "-")], tmp_path / "likeness.png")
    relations = {"relations": [{"name": f"relation {i}", "held_out_edges": 100 * (i + 1), "both_ways": float(i == 0), "pool_overlap": 0.3 * (i % 2),
                                "mrr": {"distmult": 0.5, "rotate": 0.4 + 0.05 * i, "gat": 0.6 - 0.1 * i}} for i in range(4)]}
    page.figure_relations(relations, tmp_path / "relations.png", shown=3)
    for name in ("ladder", "curves", "grid", "sizes", "training", "likeness", "relations"):
        assert (tmp_path / f"{name}.png").stat().st_size > 5000


def _run(settings, epochs_run, mrr, ranked=True):
    log = [{"epoch": e, "loss": 0.5 / e, "seconds": 1.0, "valid_mrr": mrr * e / epochs_run} for e in range(1, epochs_run + 1)]
    return {"settings": settings, "epochs_run": epochs_run, "log": log, "best": log[-1],
            "ranked": {"epoch": epochs_run, "mrr": mrr, "hits_at_1": 0.1, "hits_at_10": 0.5, "num_triples": 10} if ranked else None}


def test_a_figure_label_says_which_epoch_an_unfinished_run_is_shown_at():
    runs = {"here/robokop/gat_distmult": _run({"epochs": 20}, 2, 0.38, ranked=False), "models/distmult_lr0.001": _run({"epochs": 50}, 50, 0.54),
            "models/residual_layernorm": _run({}, 20, 0.39)}
    assert page.epochs_note(runs, "here/robokop/gat_distmult", {"gat_distmult": 2}) == " [epoch 2 of 20]"
    assert page.epochs_note(runs, "models/distmult_lr0.001", {}) == "" and page.epochs_note(runs, None, {}) == ""
    assert page.epochs_note(runs, "models/residual_layernorm", {}) == "" and page.epochs_note(runs, "here/robokop/absent", {}) == ""
    with pytest.raises(KeyError):
        page.epochs_note(runs, "here/robokop/gat_distmult", {})  # ranked before it finished, but nobody recorded at which epoch


def test_grid_cells_are_keyed_by_start_scorer_and_layers_and_a_run_from_before_the_option_started_large():
    runs = {"here/fb15k237/vectors_xavier_L0_distmult": _run({"node_vector_init": "xavier", "scorer": "distmult", "layers": 0, "epochs": 5}, 5, 0.59),
            "here/fb15k237/vectors_L3_mlp": _run({"scorer": "mlp", "layers": 3, "epochs": 5}, 5, 0.47),
            "here/hetionet/vectors_xavier_L3_mlp": _run({"node_vector_init": "xavier", "scorer": "mlp", "layers": 3, "epochs": 5}, 3, 0.3, ranked=False),
            "here/fb15k237/distmult_dim16": _run({"dim": 16, "epochs": 5}, 5, 0.38)}
    assert page.grid_cells(runs, "fb15k237") == {("xavier", "distmult", 0): 0.59, ("normal", "mlp", 3): 0.47}
    assert page.grid_cells(runs, "hetionet") == {("xavier", "mlp", 3): pytest.approx(0.3)}


def test_the_figures_command_draws_every_figure_and_names_what_is_not_there_yet(tmp_path, capsys):
    data, out = tmp_path / "data", tmp_path / "figures"
    data.mkdir()
    runs = {"models/distmult_lr0.001": _run({"epochs": 50, "dim": 256}, 50, 0.54), "vectors/kge/fb15k237/distmult_lr0.001": _run({"epochs": 600, "dim": 256}, 600, 0.59),
            "here/robokop/distmult_dim16": _run({"epochs": 50, "dim": 16}, 50, 0.35), "here/fb15k237/distmult_dim16": _run({"epochs": 600, "dim": 16}, 600, 0.38),
            "here/fb15k237/vectors_xavier_L0_distmult": _run({"node_vector_init": "xavier", "scorer": "distmult", "layers": 0, "epochs": 5}, 5, 0.59),
            "here/robokop/gat_distmult": _run({"epochs": 20}, 2, 0.38, ranked=False), "models/residual_layernorm": _run({}, 20, 0.39)}
    scored = lambda level: _scores(level) | {"mrr": level / 2, "mrr_without_twin": level / 4}
    robokop = {key: scored(level) for key, level in (("distmult", 1.0), ("gat", 0.7), ("similarity", 0.6), ("gat_distmult", 0.7), ("lookup_distmult", 0.8))}
    rows = [{"low": 0.0, "high": 0.0, "pairs": 5, "median": 0.0, "q25": -0.1, "q75": 0.1}, {"low": 0.9, "high": 1.0, "pairs": 5, "median": 0.9, "q25": 0.8, "q75": 1.0}]
    files = {"runs.json": runs, "lookalikes_robokop.json": {"scores": robokop}, "lookalikes_fb15k237.json": {"scores": {"gat": scored(0.7), "similarity": scored(0.5)}},
             "interim_epochs.json": {"gat_distmult": 2}, "likeness.json": {"vectors": {name: {"by_overlap": rows} for name in ("distmult", "gat", "mlp", "rotate", "svd")}},
             "relations.json": {"relations": [{"name": "treats", "held_out_edges": 100, "both_ways": 0.0, "pool_overlap": 0.0, "mrr": {"distmult": 0.5, "rotate": 0.4, "gat": 0.3}}]}}
    for name, content in files.items():
        (data / name).write_text(json.dumps(content))
    page.main(["figures", "--data-dir", str(data), "--output-dir", str(out)])
    assert sorted(p.name for p in out.glob("*.png")) == [f"distmult-{name}.png" for name in ("curves", "grid", "ladder", "likeness", "lookups", "relations", "sizes", "training")]
    printed = capsys.readouterr().out
    assert "Left out" in printed and "lookup_gat" in printed and "gat_node_vectors" in printed and "'distmult'" not in printed
    missing = page.figures(data, out)
    assert "similarity" not in missing and "here/robokop/gat_vectors_xavier_text_distmult" in missing
