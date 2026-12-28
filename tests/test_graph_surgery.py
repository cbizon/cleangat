import json

import numpy as np
import pytest

from cleangat.graph_data import Triples, load_excluded, load_inputs, triples_without_nodes
from cleangat.graph_surgery import clone, clone_edges, greedy_thinning, main
from cleangat.similarity import incidence, load_edges
from cleangat.twins import jaccard
from cleangat.relation_scores import neighbourhoods
from tests.conftest import NUM_NODES, write_inputs


def random_inputs(directory, **kwargs):
    """The synthetic inputs, marked as having fixed random node vectors."""
    write_inputs(directory, **kwargs)
    (directory / "text_embeddings.json").write_text(json.dumps({"random": True, "seed": 0, "row_length": 3.0}))
    return directory


@pytest.fixture
def source(tmp_path):
    return random_inputs(tmp_path / "source", num_nodes=NUM_NODES, num_edges=1500)


def keys(triples, num_nodes, num_relations=10):
    return set(((triples.src * num_relations + triples.rel) * num_nodes + triples.dst).tolist())


# --------------------------------------------------------------------------- cloning


def test_clone_edges_follow_one_coin_per_end():
    src, rel, dst = np.array([0, 0, 1, 2]), np.array([0, 1, 0, 0]), np.array([1, 2, 3, 3])
    added = clone_edges(src, rel, dst, np.ones(4, dtype=bool), np.array([0, 1]), 4, 1.0, np.random.default_rng(0))
    # node 0 is cloned as 4 and node 1 as 5; with keep = 1 every coin says take
    got = set(zip(added.src.tolist(), added.rel.tolist(), added.dst.tolist()))
    assert got == {(4, 0, 1), (4, 1, 2), (5, 0, 3), (0, 0, 5), (4, 0, 5)}


def test_clone_edges_leave_out_what_is_not_copied():
    src, rel, dst = np.array([0, 0]), np.array([0, 1]), np.array([1, 2])
    added = clone_edges(src, rel, dst, np.array([True, False]), np.array([0]), 3, 1.0, np.random.default_rng(0))
    assert list(zip(added.src.tolist(), added.rel.tolist(), added.dst.tolist())) == [(3, 0, 1)]


def test_a_clone_of_everything_keeps_its_share_and_stays_inside_its_source(source, tmp_path):
    out = tmp_path / "cloned"
    provenance = clone(source, out, share=1.0, copy="train", keep=0.9, seed=3)
    original, cloned = load_inputs(source), load_inputs(out)
    n = original.num_nodes
    assert cloned.num_nodes == n + provenance["clones"] and provenance["original_nodes"] == n
    clone_of = np.load(out / "clone_of.npy")
    assert np.array_equal(np.load(out / "clones.npy"), n + np.arange(len(clone_of)))
    # every clone edge is a training edge, and maps back onto a training edge of the original graph
    train = cloned.triples["train"]
    back = np.concatenate([np.arange(n), clone_of])
    assert keys(Triples(back[train.src], train.rel, back[train.dst]), n) == keys(original.triples["train"], n)
    # a clone's neighbourhood is a subset of its source's once the source's own clone neighbours are counted, so the overlap is about keep
    ptr, code = neighbourhoods(train, cloned.num_nodes)
    overlap = np.array([jaccard(ptr, code, int(s), n + i) for i, s in enumerate(clone_of) if ptr[s + 1] - ptr[s] >= 20])
    assert len(overlap) > 10 and 0.8 < overlap.mean() < 0.97
    assert provenance["edges_added_touching_two_clones"] > 0
    assert np.array_equal(cloned.categories[n:], original.categories[clone_of])
    assert np.array_equal(cloned.text[:n], original.text) and not np.array_equal(cloned.text[n:n + 5], original.text[:5])
    assert np.allclose(np.linalg.norm(cloned.text[n:].astype(np.float32), axis=1), 3.0, atol=0.01)


@pytest.mark.parametrize("copy", ["all", "train"])
def test_the_original_graph_is_what_is_left_without_the_clones(source, tmp_path, copy):
    out = tmp_path / "cloned"
    clone(source, out, share=0.5, copy=copy, seed=1)
    original, num_nodes, num_relations = load_edges(source)
    cloned, total, _ = load_edges(out)
    for name in ("valid", "test"):
        assert np.array_equal(cloned[name].src, original[name].src) and np.array_equal(cloned[name].dst, original[name].dst)
    back = triples_without_nodes(cloned, load_excluded(out / "clones.npy", total), total, num_relations)
    for name, part in original.items():
        assert np.array_equal(back[name].src, part.src) and np.array_equal(back[name].rel, part.rel) and np.array_equal(back[name].dst, part.dst)
    lines = (out / "nodes.tsv").read_text().splitlines()
    assert len(lines) == total + 1 and lines[num_nodes + 1].split("\t")[0] == str(num_nodes) and "clone of" in lines[-1]


def test_only_the_twin_variant_gives_a_clone_its_sources_held_out_edges(source, tmp_path):
    original, n, _ = load_edges(source)
    held = original["valid"]
    stand_ins = {}
    for copy in ("all", "train"):
        out = tmp_path / copy
        clone(source, out, share=1.0, copy=copy, keep=1.0, seed=0)
        train = load_edges(out)[0]["train"]
        clone_of = np.load(out / "clone_of.npy")
        back = np.concatenate([np.arange(n), clone_of])
        is_clone_edge = (train.src >= n) | (train.dst >= n)
        mapped = keys(Triples(back[train.src[is_clone_edge]], train.rel[is_clone_edge], back[train.dst[is_clone_edge]]), n)
        stand_ins[copy] = len(mapped & keys(held, n))
    cloned_ends = np.isin(held.src, clone_of) | np.isin(held.dst, clone_of)
    assert stand_ins["train"] == 0
    assert stand_ins["all"] == len(keys(held.take(np.flatnonzero(cloned_ends)), n)) > 0


def test_clone_refuses_text_inputs_bad_shares_and_an_existing_directory(source, tmp_path):
    with pytest.raises(ValueError, match="share and keep"):
        clone(source, tmp_path / "a", share=0.0)
    with pytest.raises(ValueError, match="copy must be"):
        clone(source, tmp_path / "b", share=0.5, copy="some")
    with pytest.raises(FileExistsError):
        clone(source, source, share=0.5)
    (source / "text_embeddings.json").write_text(json.dumps({"model": "sapbert"}))
    with pytest.raises(ValueError, match="fixed random vectors"):
        clone(source, tmp_path / "c", share=0.5)


# --------------------------------------------------------------------------- thinning


def test_greedy_thinning_keeps_one_of_a_set_of_identical_nodes():
    # six leaves that all point at hubs 6 and 7; nodes 8 and 9 have their own edges
    leaves = np.arange(6)
    train = Triples(np.concatenate([np.repeat(leaves, 2), [8, 9]]), np.zeros(14, dtype=np.int64), np.concatenate([np.tile([6, 7], 6), [10, 11]]))
    excluded = greedy_thinning(train, 12, threshold=0.5)
    # the two hubs are pointed at by the same six leaves, so they are identical too
    assert excluded.tolist() == [1, 2, 3, 4, 5, 7]
    # with a floor of three neighbours the leaves, which have two, are not compared
    assert greedy_thinning(train, 12, threshold=0.5, min_neighbours=3).tolist() == [7]


@pytest.mark.parametrize("threshold", [0.2, 0.5])
def test_no_two_kept_nodes_overlap_and_every_node_left_out_overlaps_a_kept_one(tmp_path, threshold):
    # few neighbours and one relation, so that many pairs of nodes overlap
    directory = write_inputs(tmp_path / "dense", num_nodes=40, num_relations=1, num_edges=260)
    triples, n, _ = load_edges(directory)
    train = Triples(triples["train"].src, triples["train"].rel, triples["train"].dst % 8)
    excluded = greedy_thinning(train, n, threshold, budget=50)  # a small budget, so the nodes are decided over several chunks
    matrix, _ = incidence(train, n)
    dense = matrix.toarray().astype(bool)
    overlap = lambda a, b: (dense[a] & dense[b]).sum() / max((dense[a] | dense[b]).sum(), 1)
    kept = np.setdiff1d(np.flatnonzero(dense.any(axis=1)), excluded)
    assert len(excluded) > 0
    assert all(overlap(a, b) < threshold for i, a in enumerate(kept) for b in kept[i + 1:])
    assert all(any(overlap(a, b) >= threshold for b in kept) for a in excluded)


def test_cli_clones_and_thins(source, tmp_path, capsys):
    main(["clone", "--inputs-dir", str(source), "--output-dir", str(tmp_path / "cloned"), "--share", "0.25", "--copy", "train"])
    provenance = json.loads((tmp_path / "cloned" / "provenance.json").read_text())
    assert provenance["copy"] == "train" and provenance["clones"] == round(0.25 * provenance["original_nodes"]) and '"clones"' in capsys.readouterr().out
    main(["thin", "--inputs-dir", str(tmp_path / "cloned"), "--output", str(tmp_path / "out" / "excluded.npy"), "--threshold", "0.7"])
    excluded = np.load(tmp_path / "out" / "excluded.npy")
    assert "nodes left out" in capsys.readouterr().out
    # leaving out look-alikes at 0.7 removes a node of most clone and source pairs
    assert len(excluded) >= provenance["clones"] // 2


def test_a_second_pass_thins_what_the_first_left_and_lists_both(source, tmp_path, capsys):
    main(["clone", "--inputs-dir", str(source), "--output-dir", str(tmp_path / "cloned"), "--share", "1.0", "--copy", "train", "--keep", "1.0"])
    first, second = tmp_path / "first.npy", tmp_path / "second.npy"
    main(["thin", "--inputs-dir", str(tmp_path / "cloned"), "--output", str(first), "--threshold", "0.6"])
    main(["thin", "--inputs-dir", str(tmp_path / "cloned"), "--output", str(second), "--threshold", "0.6", "--exclude-nodes", str(first)])
    assert set(np.load(first)) <= set(np.load(second))
    triples, n, r = load_edges(tmp_path / "cloned")
    left = triples_without_nodes(triples, np.load(second), n, r)["train"]
    # what the second pass leaves has nothing more to leave out: it found every pair the first pass's removals brought together
    third = greedy_thinning(triples_without_nodes(triples, np.load(first), n, r)["train"], n, 0.6)
    assert set(np.load(second)) == set(np.load(first)) | set(third.tolist())
    assert len(left) < len(triples["train"])
