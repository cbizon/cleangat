import json

import numpy as np
import pytest

from cleangat import tracin
from cleangat.evaluate import main as evaluate
from cleangat.graph_data import Triples
from cleangat.tracin import KINDS
from cleangat.tracin_report import compare, leads, load_trace, main, middles, nearest_degree
from tests.test_tracin import cloned  # noqa: F401


@pytest.fixture
def traced(cloned, tmp_path):  # noqa: F811
    """The unchanged graph and its cloned version, each traced and ranked."""
    runs = {}
    for name, inputs, extra in (("source", tmp_path / "source", []), ("cloned", cloned, [f"--eval-exclude-nodes={cloned / 'clones.npy'}"])):
        run = tmp_path / f"run_{name}"
        tracin.main([f"--inputs-dir={inputs}", f"--output-dir={run}", "--dim=8", "--epochs=6", "--batch-size=64", "--learning-rate=0.01", "--eval-candidates=10", "--device=cpu",
                     "--targets=15", "--keep-every=2", "--single-edges", "--negative-filter=all", *extra])
        left_out = [extra[0].replace("eval", "candidates")] if extra else []
        evaluate([f"--inputs-dir={inputs}", f"--best-of={run}", "--split=valid", "--device=cpu", "--num-candidates=10", f"--ranks-output={run / 'ranks.npz'}", *left_out])
        runs[name] = (inputs, run)
    return runs


def test_leads_subtract_the_mean_wrong_answer_and_mark_edges_without_one():
    lead, has = leads(np.array([[5.0], [1.0], [2.0], [4.0]]), np.array([0, 1, 0, 0]), 2)
    assert lead[0, 0] == 2.0 and has.tolist() == [True, False]


def test_split_adds_up_to_the_lead(traced, tmp_path):
    inputs, run = traced["cloned"]
    main(["split", f"--inputs-dir={inputs}", f"--run={run}", f"--ranks={run / 'ranks.npz'}", "--epoch=6", f"--output={tmp_path / 'out' / 'split.json'}"])
    got = json.loads((tmp_path / "out" / "split.json").read_text())
    assert got["epoch"] == 6
    group = got["groups"]["all"]
    assert group["edges"] == 15 and 0 < group["mrr"] <= 1
    trace = load_trace(run)
    summed = trace["credit"][-1].sum(axis=(1, 2, 3))
    by_hand = np.mean([summed[i] - summed[15:][trace["owner"][15:] == i].mean() for i in range(15)])
    assert sum(np.sum(v) for v in group["lead"].values()) == pytest.approx(by_hand, rel=1e-4)
    # held-out edges are shielded in these runs, their wrong answers are not
    assert np.sum(group["edge"]["false_self"]) == 0 and np.sum(group["wrong_answer"]["false_self"]) < 0
    assert sum(g["edges"] for name, g in got["groups"].items() if name != "all") == 15


def test_compare_shares_add_up_and_different_edges_are_an_error(traced, tmp_path):
    (_, before), (inputs, after) = traced["source"], traced["cloned"]
    main(["compare", f"--inputs-dir={inputs}", "--runs", str(before), str(after), "--ranks", str(before / "ranks.npz"), str(after / "ranks.npz"), f"--output={tmp_path / 'compare.json'}"])
    got = json.loads((tmp_path / "compare.json").read_text())
    assert set(got["kinds"]) == set(KINDS) and sum(k["share_of_variance"] for k in got["kinds"].values()) == pytest.approx(1)
    assert sum(k["mean_change"] for k in got["kinds"].values()) == pytest.approx(got["mean_lead"][1] - got["mean_lead"][0])
    one, two = load_trace(before), load_trace(after)
    two["src"] = two["src"] + 1
    with pytest.raises(ValueError, match="same edges"):
        compare(one, two, (6, 6), (np.zeros(15), np.zeros(15)))


def test_ranks_that_miss_a_traced_edge_are_an_error(traced, tmp_path):
    inputs, run = traced["source"]
    with np.load(run / "ranks.npz") as saved:
        np.savez(tmp_path / "short.npz", **{k: saved[k][:3] for k in ("src", "rel", "dst", "ranks")})
    with pytest.raises(ValueError, match="every traced edge"):
        main(["split", f"--inputs-dir={inputs}", f"--run={run}", f"--ranks={tmp_path / 'short.npz'}", f"--output={tmp_path / 'x.json'}"])


def test_middles_finds_paths_that_were_planted():
    """S = 0 and O = 1. The best far ends, 2-3 at S and 10-11 at O, are all joined; the others are not."""
    at_s, at_o = np.arange(2, 8), np.arange(10, 16)
    joined = [(a, b) for a in (2, 3) for b in (10, 11)]
    # spare edges to 20.. give every far end the same number of edges
    spare = [(n, 20 + k) for n in [*range(4, 8), *range(12, 16)] for k in range(2)]
    pairs = np.array([(0, x) for x in at_s] + [(s, 1) for s in at_o] + joined + spare)
    train = Triples(pairs[:, 0], np.zeros(len(pairs), dtype=np.int64), pairs[:, 1])
    trace = {"src": np.array([0]), "dst": np.array([1]), "edges": np.array(1), "edge_target": np.zeros(12, dtype=np.int32), "edge_end": np.repeat([0, 1], 6).astype(np.int8),
             "edge_position": np.arange(12), "edge_credit": np.array([5, 4, 1, 1, 1, 1] * 2, dtype=np.float32)}
    got = middles(trace, train, 30, top=2)
    assert got["targets"] == 1 and got["best"]["joined"] == 1.0 and got["degree"]["joined"] == 0.0 and got["random"]["joined"] < 1.0
    assert middles(trace, train, 30, top=2)["random"] == got["random"]


def test_nearest_degree_does_not_use_a_candidate_twice():
    degree = np.array([10, 10, 9, 100, 1])
    got = nearest_degree(np.array([0, 1]), np.array([2, 3, 4]), degree, np.random.default_rng(0))
    assert got[0] == 2 and got[1] in (3, 4)


def test_the_command_reports_middles(traced, tmp_path, monkeypatch):
    monkeypatch.setattr("cleangat.tracin_report.TOP", 2)
    inputs, run = traced["source"]
    main(["split", f"--inputs-dir={inputs}", f"--run={run}", "--middles", f"--output={tmp_path / 'm.json'}"])
    got = json.loads((tmp_path / "m.json").read_text())["middles"]
    assert got["targets"] > 0 and 0 <= got["random"]["joined"] <= 1


def test_twins_splits_every_model_over_the_same_edges(traced, tmp_path, monkeypatch):
    monkeypatch.setattr("cleangat.tracin_report.TWIN_OVERLAP", 0.1)  # the small graph has no overlap of a half
    inputs, run = traced["source"]
    main(["twins", f"--inputs-dir={inputs}", "--ranks", f"a={run / 'ranks.npz'}", f"b={run / 'ranks.npz'}", f"--output={tmp_path / 'twins.json'}"])
    got = json.loads((tmp_path / "twins.json").read_text())
    a, share = got["models"]["a"], got["with_twin"]
    assert a == got["models"]["b"] and 0 < share < 1
    assert a["all"] == pytest.approx(share * a["twin"] + (1 - share) * a["no_twin"])


def test_collect_reads_each_run_with_its_own_rank_files(tmp_path):
    def run(path, mrrs):
        path.mkdir(parents=True)
        (path / "metrics.jsonl").write_text("".join(json.dumps({"epoch": i + 1, **({"valid": {"mrr": m}} if m else {})}) + "\n" for i, m in enumerate(mrrs)))

    def ranks(path, mrr):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"mrr": mrr, "hits_at_1": 0, "hits_at_10": 0, "relation_mean_mrr": 0, "num_triples": 1, "epoch": 2}))

    run(tmp_path / "runs" / "train_plain" / "seed0", [None, 0.3, 0.2])
    ranks(tmp_path / "ranks" / "train_plain" / "seed0.json", 0.31)
    ranks(tmp_path / "ranks" / "train_plain" / "seed0-test.json", 0.32)
    run(tmp_path / "traces" / "robokop_all_pairs", [0.1])
    ranks(tmp_path / "ranks" / "robokop" / "all_pairs_test.json", 0.41)
    (tmp_path / "ranks" / "robokop" / "count_all.json").write_text('{"swaps": 3}')
    run(tmp_path / "tuning" / "x", [0.5])
    main(["collect", f"--root={tmp_path}", f"--output={tmp_path / 'all.json'}"])
    got = json.loads((tmp_path / "all.json").read_text())
    entry = got["rules"]["train_plain/seed0"]
    assert entry["best_epoch"] == 2 and entry["curve"] == [[2, 0.3], [3, 0.2]] and entry["valid"]["mrr"] == 0.31 and entry["test"]["mrr"] == 0.32
    assert got["robokop"]["robokop_all_pairs"]["test"]["mrr"] == 0.41 and "valid" not in got["robokop"]["robokop_all_pairs"]
    assert got["counts"] == {"all": {"swaps": 3}} and got["tuning"]["x"]["best_epoch"] == 1


def test_cloned_ends_groups_the_change_by_how_many_ends_have_a_clone(traced, tmp_path):
    (_, before), (inputs, after) = traced["source"], traced["cloned"]
    main(["cloned-ends", f"--inputs-dir={inputs}", f"--before={before / 'ranks.npz'}", "--ranks", f"after={after / 'ranks.npz'}", f"same={before / 'ranks.npz'}", f"--output={tmp_path / 'ends.json'}"])
    got = json.loads((tmp_path / "ends.json").read_text())
    with np.load(before / "ranks.npz") as a, np.load(after / "ranks.npz") as b:
        assert np.array_equal(a["src"], b["src"])
        change = (1 / b["ranks"] - 1 / a["ranks"]).mean(axis=1)
        ends = np.isin(a["src"], np.load(inputs / "clone_of.npy")).astype(int) + np.isin(a["dst"], np.load(inputs / "clone_of.npy"))
    assert got["edges"] == np.bincount(ends, minlength=3).tolist() and min(got["edges"]) > 0
    assert [row["mean"] for row in got["change"]["after"]] == pytest.approx([change[ends == k].mean() for k in range(3)])
    assert all(row["mean"] == 0 for row in got["change"]["same"])
