import json
from pathlib import Path

import numpy as np
import pytest

from cleangat import kge, train
from cleangat.graph_data import KnownTriples, RelationPools, Triples, load_inputs, load_triple_file, pair_keys, triple_keys
from cleangat.graph_surgery import clone, scramble, scrambled_edges
from cleangat.negatives import clone_versions, count_false, main, overlap_pairs
from cleangat.similarity import load_edges
from cleangat.train import TrainConfig, check_resumable, negative_rules, sample_negatives
from cleangat.twins import jaccard
from cleangat.relation_scores import neighbourhoods
from tests.test_graph_surgery import random_inputs


def listed(triples):
    return list(zip(triples.src.tolist(), triples.rel.tolist(), triples.dst.tolist()))


@pytest.fixture
def cloned(tmp_path):
    source = random_inputs(tmp_path / "source", num_edges=900)
    clone(source, tmp_path / "cloned", share=0.5, copy="train", keep=0.9, seed=1)
    return tmp_path / "cloned"


def test_clone_versions_swap_each_end_and_both():
    edges = Triples(np.array([0, 1, 2]), np.array([0, 1, 0]), np.array([1, 2, 3]))
    # 0 is cloned as 4 and 1 as 5
    assert set(listed(clone_versions(edges, np.array([0, 1]), 4))) == {(4, 0, 1), (0, 0, 5), (4, 0, 5), (5, 1, 2)}


def test_held_out_edges_are_drawn_as_false_only_when_the_filter_is_training(cloned):
    triples, n, relations = load_edges(cloned)
    held_out = KnownTriples.from_triples([triples["valid"], triples["test"]], n, relations)
    pools = RelationPools.from_train(triples["train"], relations)
    seen = {}
    for name in ("all", "train"):
        known, pairs = negative_rules(triples, n, relations, name)
        drawn, unusable = sample_negatives(triples["train"], pools, known, 20, np.random.default_rng(0), near_duplicates=pairs)
        usable = drawn.take(np.flatnonzero(~unusable))
        seen[name] = held_out.contains(usable.src, usable.rel, usable.dst).sum()
        assert not KnownTriples.from_triples([triples["train"]], n, relations).contains(usable.src, usable.rel, usable.dst).any()
    assert seen["all"] == 0 and seen["train"] > 0


def test_an_unknown_filter_and_a_bad_pair_file_are_errors(cloned, tmp_path):
    triples, n, relations = load_edges(cloned)
    with pytest.raises(ValueError, match="Unknown negative_filter"):
        negative_rules(triples, n, relations, "none")
    for i, bad in enumerate((np.zeros((0, 2), dtype=int), np.array([1, 2]), np.array([[0, n]]))):
        np.save(tmp_path / f"{i}.npy", bad)
        with pytest.raises(ValueError, match="node indices"):
            negative_rules(triples, n, relations, near_duplicates=tmp_path / f"{i}.npy")
    np.savez(tmp_path / "edges.npz", src=[0], rel=[relations], dst=[1])
    with pytest.raises(ValueError, match="outside"):
        load_triple_file(tmp_path / "edges.npz", n, relations)


def test_the_files_written_for_a_cloned_graph_keep_their_edges_and_swaps_out(cloned, tmp_path):
    for command in (["clone-versions", "--of", "held-out"], ["clone-versions", "--of", "train"], ["clone-pairs"]):
        main([*command, "--inputs-dir", str(cloned), "--output", str(tmp_path / ("_".join(command).replace("--", "") + (".npy" if command == ["clone-pairs"] else ".npz")))])
    triples, n, relations = load_edges(cloned)
    pools = RelationPools.from_train(triples["train"], relations)
    pairs = np.load(tmp_path / "clone-pairs.npy")
    clone_of = np.load(cloned / "clone_of.npy")
    assert np.array_equal(pairs[:, 0], clone_of) and np.array_equal(pairs[:, 1], np.load(cloned / "clones.npy"))
    held, copied = (load_triple_file(tmp_path / f"clone-versions_of_{name}.npz", n, relations) for name in ("held-out", "train"))
    # every held-out version maps back to a held-out edge of the original
    back = np.concatenate([np.arange(int(pairs[0, 1])), clone_of])
    original = KnownTriples.from_triples([triples["valid"], triples["test"]], n, relations)
    assert original.contains(back[held.src], held.rel, back[held.dst]).all() and (np.maximum(held.src, held.dst) >= pairs[0, 1]).all()
    for path, versions in ((tmp_path / "clone-versions_of_held-out.npz", held), (tmp_path / "clone-versions_of_train.npz", copied)):
        spared = KnownTriples.from_triples([versions], n, relations)
        counts = []
        for never in (None, path):
            known, _ = negative_rules(triples, n, relations, never_false=never)
            drawn, unusable = sample_negatives(triples["train"], pools, known, 20, np.random.default_rng(0))
            drawn = drawn.take(np.flatnonzero(~unusable))
            counts.append(spared.contains(drawn.src, drawn.rel, drawn.dst).sum())
        assert counts[0] > 0 and counts[1] == 0


def test_near_duplicates_are_never_swapped_for_each_other(cloned, tmp_path):
    main(["clone-pairs", "--inputs-dir", str(cloned), "--output", str(tmp_path / "pairs.npy")])
    pairs = np.load(tmp_path / "pairs.npy")
    triples, n, relations = load_edges(cloned)
    free = count_false(triples, n, relations, pairs, negative_rules(triples, n, relations, "all"), num_negatives=20)
    spared = count_false(triples, n, relations, pairs, negative_rules(triples, n, relations, "all", near_duplicates=tmp_path / "pairs.npy"), num_negatives=20)
    assert free["swaps"] > 0 and spared["swaps"] == 0
    for counted in (free, spared):
        assert counted["false_edges"] + counted["left_out"] == 20 * counted["training_edges"]
        assert counted["held_out_edges"] == 0
    default = count_false(triples, n, relations, pairs, negative_rules(triples, n, relations), num_negatives=20)
    assert default["held_out_edges"] > 0  # the default draws held-out edges as false like any other absent edge


def test_a_swap_still_forbidden_after_every_round_is_left_out():
    # relation 0 has heads 0 and 1 only, which are near-duplicates, and one tail
    train_edges = Triples(np.array([0, 1]), np.array([0, 0]), np.array([2, 2]))
    known = KnownTriples.from_triples([Triples(np.array([0]), np.array([0]), np.array([2]))], 3, 1)
    pairs = pair_keys(np.array([0]), np.array([1]), 3)
    drawn, unusable = sample_negatives(train_edges.take(np.array([0])), RelationPools.from_train(train_edges, 1), known, 50, np.random.default_rng(0), near_duplicates=pairs)
    assert unusable.all()


def test_count_command_matches_the_function(cloned, tmp_path):
    main(["clone-pairs", "--inputs-dir", str(cloned), "--output", str(tmp_path / "pairs.npy")])
    main(["clone-versions", "--of", "held-out", "--inputs-dir", str(cloned), "--output", str(tmp_path / "versions.npz")])
    main(["count", "--inputs-dir", str(cloned), "--pairs", str(tmp_path / "pairs.npy"), "--versions", str(tmp_path / "versions.npz"), "--negative-filter", "train",
          "--output", str(tmp_path / "out" / "count.json")])
    counted = json.loads((tmp_path / "out" / "count.json").read_text())
    assert counted["versions"] > 0 and counted["held_out_edges"] > 0 and counted["swaps"] > 0


@pytest.mark.parametrize("threshold", [0.05, 0.3])
def test_overlap_pairs_are_the_pairs_at_or_above_the_threshold(cloned, tmp_path, threshold):
    triples, n, _ = load_edges(cloned)
    ptr, code = neighbourhoods(triples["train"], n)
    expected = {(a, b) for a in range(n) for b in range(a + 1, n) if jaccard(ptr, code, a, b) >= threshold}
    assert len(expected) > 0
    found = overlap_pairs(triples["train"], n, threshold, budget=500)
    assert len(found) == len(expected) and set(map(tuple, found.tolist())) == expected
    main(["overlap-pairs", "--threshold", str(threshold), "--inputs-dir", str(cloned), "--output", str(tmp_path / "p.npy")])
    assert np.array_equal(np.load(tmp_path / "p.npy"), overlap_pairs(triples["train"], n, threshold))


def test_scrambling_keeps_every_count_and_removes_the_likeness(cloned, tmp_path):
    provenance = scramble(cloned, tmp_path / "scrambled", seed=0)
    before, after = load_inputs(cloned), load_inputs(tmp_path / "scrambled")
    n0 = provenance["original_nodes"]
    is_added = lambda t: np.maximum(t.src, t.dst) >= n0
    old, new = before.triples["train"], after.triples["train"]
    assert listed(old.take(np.flatnonzero(~is_added(old)))) == listed(new.take(np.flatnonzero(~is_added(new))))
    for split in ("valid", "test"):
        assert listed(before.triples[split]) == listed(after.triples[split])
    added = old.take(np.flatnonzero(is_added(old)))
    moved = scrambled_edges(added, n0, np.random.default_rng(0))
    count = lambda t, end: np.unique(np.stack([getattr(t, end), t.rel]), axis=1, return_counts=True)
    for end in ("src", "dst"):
        assert all(np.array_equal(a, b) for a, b in zip(count(added, end), count(moved, end)))
    assert np.array_equal(np.sort((added.src >= n0) * 2 + (added.dst >= n0)), np.sort((moved.src >= n0) * 2 + (moved.dst >= n0)))
    final = new.take(np.flatnonzero(is_added(new)))
    key = triple_keys(final.src, final.rel, final.dst, after.num_nodes, after.num_relations)
    assert len(np.unique(key)) == len(key) == provenance["edges_added"] and len(added) == provenance["edges_added"] + provenance["edges_dropped_as_repeats_or_loops"]
    likeness = {}
    for name, graph in (("cloned", before), ("scrambled", after)):
        ptr, code = neighbourhoods(graph.triples["train"], graph.num_nodes)
        likeness[name] = np.mean([jaccard(ptr, code, a, b) for a, b in zip(np.load(cloned / "clone_of.npy"), np.load(cloned / "clones.npy"))])
    assert likeness["scrambled"] < 0.4 * likeness["cloned"]


@pytest.mark.parametrize("trainer", [train, kge])
def test_both_trainers_take_the_options_and_record_them(cloned, tmp_path, trainer):
    main(["clone-pairs", "--inputs-dir", str(cloned), "--output", str(tmp_path / "pairs.npy")])
    main(["clone-versions", "--of", "train", "--inputs-dir", str(cloned), "--output", str(tmp_path / "versions.npz")])
    model = ["--layers=0", "--fanouts", "--node-vectors", "--no-features", "--scorer=distmult", "--hidden=8"] if trainer is train else ["--model=distmult", "--dim=8"]
    trainer.main([*model, f"--inputs-dir={cloned}", f"--output-dir={tmp_path / 'run'}", "--epochs=1", "--batch-size=64", "--eval-candidates=10", "--device=cpu",
                  "--negative-filter=train", f"--never-false={tmp_path / 'versions.npz'}", f"--near-duplicates={tmp_path / 'pairs.npy'}", f"--eval-exclude-nodes={cloned / 'clones.npy'}"])
    config = json.loads((tmp_path / "run" / "config.json").read_text())
    assert config["negative_filter"] == "train" and config["near_duplicates"] == str(tmp_path / "pairs.npy") and config["never_false"] == str(tmp_path / "versions.npz")
    row = json.loads((tmp_path / "run" / "metrics.jsonl").read_text().splitlines()[0])
    clones = np.load(cloned / "clones.npy")
    valid = load_inputs(cloned).triples["valid"]
    assert row["valid"]["num_triples"] == len(valid) and not np.isin(valid.src, clones).any()


def test_the_default_options_do_not_leak_and_an_old_run_is_read_as_the_leaky_one_it_was():
    config = TrainConfig(inputs_dir=".", output_dir=".").to_dict()
    old = {key: value for key, value in config.items() if key != "negative_filter"}
    with pytest.raises(ValueError, match="negative_filter"):
        check_resumable({"train_config": old}, TrainConfig(inputs_dir=Path("."), output_dir=Path(".")))
    check_resumable({"train_config": old}, TrainConfig(inputs_dir=Path("."), output_dir=Path("."), negative_filter="all"))
    assert config["negative_filter"] == "train" and config["never_false"] is None and config["near_duplicates"] is None


def test_decoys_replace_the_validation_edges_and_are_true_nowhere(cloned, tmp_path):
    main(["decoys", "--inputs-dir", str(cloned), "--output", str(tmp_path / "decoys")])
    before, after = load_inputs(cloned), load_inputs(tmp_path / "decoys")
    known = KnownTriples.from_triples(list(before.triples.values()), before.num_nodes, before.num_relations)
    decoys = after.triples["valid"]
    assert 0 < len(decoys) <= len(before.triples["valid"]) and len(set(listed(decoys))) == len(decoys)
    assert not known.contains(decoys.src, decoys.rel, decoys.dst).any()
    for split in ("train", "test"):
        assert listed(before.triples[split]) == listed(after.triples[split])


def test_one_split_can_be_shielded_on_its_own(cloned, tmp_path):
    main(["split-edges", "--split", "valid", "--inputs-dir", str(cloned), "--output", str(tmp_path / "valid.npz")])
    triples, n, relations = load_edges(cloned)
    known, _ = negative_rules(triples, n, relations, "train", never_false=tmp_path / "valid.npz")
    for split, shielded in (("train", True), ("valid", True), ("test", False)):
        part = triples[split]
        assert known.contains(part.src, part.rel, part.dst).all() == shielded
