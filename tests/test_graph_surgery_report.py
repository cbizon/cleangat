import json

import numpy as np
import pytest

from cleangat.graph_data import Triples
from cleangat.graph_surgery import clone
from cleangat.graph_surgery_report import GROUPS, by_tenth, clone_stand_ins, compute_clones, group_means, main, tenths, training_log
from cleangat.similarity import GRID, VARIANTS, load_edges
from tests.conftest import write_inputs


def test_clone_stand_ins_are_the_edges_a_clone_copied():
    # nodes 0..3; node 0 is cloned as 4 and node 3 as 5
    train = Triples(np.array([4, 1, 2]), np.array([0, 0, 1]), np.array([1, 5, 5]))
    valid = Triples(np.array([0, 1, 2, 2]), np.array([0, 0, 0, 1]), np.array([1, 3, 3, 0]))
    gained = clone_stand_ins(train, valid, np.array([4, 5]), np.array([0, 3]), 6, 2)
    # (0,0,1) has (4,0,1); (1,0,3) has (1,0,5); (2,0,3) would need (2,0,5) but only (2,1,5) exists; (2,1,0) has no clone edge
    assert gained.tolist() == [True, True, False, False]


def test_group_means_and_tenths():
    reciprocal = {"gat": np.array([1.0, 0.5, 0.25, 0.0]), "lookup": np.array([0.5, 0.5, 0.75, 0.0])}
    out = group_means(reciprocal, {"first": np.array([True, True, False, False]), "none": np.zeros(4, dtype=bool)})
    assert out["first"] == {"edges": 2, "gat": 0.75, "lookup": 0.5, "gap": 0.25, "gap_se": pytest.approx(0.25)}
    assert out["none"] == {"edges": 0}
    assert tenths(np.array([0.0, 0.09, 0.1, 0.55, 1.0])).tolist() == [0, 0, 1, 5, 9]
    bins = by_tenth(reciprocal, np.array([0.05, 0.05, 0.95, 1.0]), np.array([True, False, True, True]))
    assert [b["edges"] for b in bins] == [1, 0, 0, 0, 0, 0, 0, 0, 0, 2] and bins[0]["gat"] == 1.0 and bins[9]["lookup"] == 0.375


def _rank_files(directory, name, valid, rng):
    np.savez(directory / f"{name}.npz", src=valid.src, rel=valid.rel, dst=valid.dst, ranks=rng.integers(1, 30, size=(len(valid), 2)).astype(float),
             rivals=np.full((len(valid), 2), 29))
    np.savez(directory / f"{name}-lookup.npz", src=valid.src, rel=valid.rel, dst=valid.dst, rank=rng.integers(1, 30, size=(len(valid), 2, len(VARIANTS), len(GRID))),
             rivals=np.full((len(valid), 2), 29))


def test_compute_clones_and_cli(tmp_path):
    source = write_inputs(tmp_path / "source", num_edges=1500)
    (source / "text_embeddings.json").write_text(json.dumps({"random": True, "seed": 0, "row_length": 3.0}))
    valid = load_edges(source)[0]["valid"]
    rng = np.random.default_rng(0)
    for directory in ("inputs", "ranks", "runs", "results"):
        (tmp_path / directory).mkdir()
    for name, copy in (("twins", "all"), ("bystanders", "train")):
        clone(source, tmp_path / "inputs" / name, share=1.0, copy=copy, keep=1.0)
    for name in ("original", "second_seed", "twins", "bystanders"):
        _rank_files(tmp_path / "ranks", name, valid, rng)
        (tmp_path / "runs" / name).mkdir()
        (tmp_path / "runs" / name / "metrics.jsonl").write_text("".join(json.dumps({"epoch": e, "seconds": 2.0} | ({"valid": {"mrr": 0.05 * e if e < 10 else 0.5}} if e % 5 == 0 else {})) + "\n"
                                                                    for e in range(1, 21)))
        (tmp_path / "results" / f"{name}.json").write_text(json.dumps({"node_structure": {"with_twin": 0.5}, "held_out": {"with_twin": 0.25}}))
    arguments = ["clones", "--source", str(source), "--inputs-root", str(tmp_path / "inputs"), "--ranks-dir", str(tmp_path / "ranks"), "--runs-dir", str(tmp_path / "runs"),
                 "--results-dir", str(tmp_path / "results"), "--originals", "original", "second_seed", "--variants", "twins", "bystanders", "--output", str(tmp_path / "out" / "clones.json")]
    main(arguments)
    result = json.loads((tmp_path / "out" / "clones.json").read_text())
    assert result["original"] == "original" and list(result["variants"]) == ["original", "second_seed", "twins", "bystanders"]
    original, twins, bystanders = (result["variants"][name] for name in ("original", "twins", "bystanders"))
    assert original["clones"] == 0 and original["groups"]["gained"]["edges"] == 0
    assert set(original["groups"]) == set(GROUPS)
    # with every node cloned and every edge kept, each validation edge has a clone stand-in whose overlap is high; bystanders give none
    assert twins["groups"]["gained"]["edges"] == len(valid) and twins["twin_share"] > 0.9 > original["twin_share"]
    assert bystanders["groups"]["gained"]["edges"] == 0 and bystanders["twin_share"] == pytest.approx(original["twin_share"], abs=0.1)
    assert twins["groups"]["no_twin_originally"]["edges"] == original["groups"]["no_twin"]["edges"]
    assert sum(b["edges"] for b in bystanders["not_gained_by_original_overlap"]) == len(valid) == sum(b["edges"] for b in twins["by_overlap"])
    assert sum(twins["overlap_shares"]) == pytest.approx(1.0)
    assert twins["training"] == {"epochs": 20, "best_epoch": 10, "best_logged_valid_mrr": 0.5, "best_in_last_tenth": False, "seconds_per_epoch": 2.0}
    assert training_log(tmp_path / "runs" / "twins")["best_epoch"] == 10
    # a rank file for other edges is refused
    np.savez(tmp_path / "ranks" / "twins.npz", src=valid.src[:-1], rel=valid.rel[:-1], dst=valid.dst[:-1], ranks=np.ones((len(valid) - 1, 2)), rivals=np.ones((len(valid) - 1, 2)))
    with pytest.raises(ValueError):
        main(arguments)
