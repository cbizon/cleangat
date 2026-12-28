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
