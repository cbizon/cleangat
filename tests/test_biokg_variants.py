import json

import numpy as np
import pytest

from cleangat.biokg_variants import (
    choose_cuts,
    drug_variants,
    exchange_partners,
    hidden_by_edge,
    main,
    merged,
    neighbour_matrix,
    only_relations,
    side_effect_relations,
    without_pairs,
    write_variant,
)
from cleangat.graph_data import Triples, load_inputs, pair_keys
from cleangat.similarity import load_edges

NAMES = ["drug-drug_cancer", "drug-drug_struct_sim", "function-function", "drug-drug_cryptorchidism", "drug-protein"]
NODES = 60


def both_ways(a, b, rel):
    return np.concatenate([a, b]), np.concatenate([rel, rel]), np.concatenate([b, a])


def toy(seed=0):
    """Drugs 0 to 29 with one or both side effects, a hierarchy among 30 to 59, and a few edges of the other relations."""
    rng = np.random.default_rng(seed)
    low, high = np.triu_indices(30, 1)
    drug = rng.random(len(low)) < 0.4
    a, b, first = low[drug], high[drug], rng.random(drug.sum()) < 0.7
    second = ~first | (rng.random(drug.sum()) < 0.5)
    parts = [both_ways(a[first], b[first], np.zeros(first.sum(), int)), both_ways(a[second], b[second], np.full(second.sum(), 3))]
    link = rng.random(len(low)) < 0.5
    parts += [both_ways(low[link] + 30, high[link] + 30, np.full(link.sum(), 2)), (np.arange(5), np.full(5, 1), np.arange(5, 10)), (np.arange(5), np.full(5, 4), np.arange(40, 45))]
    src, rel, dst = (np.concatenate([p[i] for p in parts]) for i in range(3))
    keys, pair = np.unique(pair_keys(src, dst, NODES), return_inverse=True)
    split = rng.choice(3, size=len(keys), p=[0.8, 0.1, 0.1])[pair]
    return {name: Triples(src[split == i], rel[split == i], dst[split == i]) for i, name in enumerate(("train", "valid", "test"))}


def rows(t):
    return sorted(zip(t.src.tolist(), t.rel.tolist(), t.dst.tolist()))


def together(triples):
    return sorted(sum((rows(t) for t in triples.values()), []))


def test_side_effects_leave_out_structural_similarity():
    assert side_effect_relations(NAMES).tolist() == [0, 3]


def test_only_relations_renumbers_and_keeps_the_splits():
    triples = toy()
    out = only_relations(triples, np.array([0, 3]))
    for name in triples:
        assert rows(out[name]) == sorted((s, {0: 0, 3: 1}[r], d) for s, r, d in rows(triples[name]) if r in (0, 3))


def test_merged_lists_each_pair_once_in_its_split():
    drugs = only_relations(toy(), np.array([0, 3]))
    out = merged(drugs, NODES)
    for name in drugs:
        assert rows(out[name]) == sorted({(s, 0, d) for s, _, d in rows(drugs[name])})


def test_hidden_by_edge_keeps_the_edges_and_hides_an_edge_with_its_reverse():
    drugs = only_relations(toy(), np.array([0, 3]))
    out = hidden_by_edge(drugs, NODES, np.random.default_rng(0))
    assert together(out) == together(drugs)
    for t in out.values():
        assert {(d, r, s) for s, r, d in rows(t)} == set(rows(t))
    in_train = {(s, d) for s, _, d in rows(out["train"])}
    assert any((s, d) in in_train for s, _, d in rows(out["valid"]))  # some hidden pairs are seen under their other relation


def test_exchange_partners_keeps_degrees_and_makes_no_repeats():
    a, b = (x[np.random.default_rng(0).random(435) < 0.3] for x in np.triu_indices(30, 1))
    x, y = exchange_partners(a, b, 30, np.random.default_rng(1))
    assert np.array_equal(np.bincount(np.r_[a, b], minlength=30), np.bincount(np.r_[x, y], minlength=30))
    assert (x != y).all() and len(np.unique(pair_keys(x, y, 30))) == len(a)
    assert len(np.intersect1d(pair_keys(x, y, 30), pair_keys(a, b, 30))) < 0.6 * len(a)
    with pytest.raises(ValueError, match="distinct"):
        exchange_partners(np.array([1, 2]), np.array([2, 1]), 30, np.random.default_rng(0))


def test_shuffled_drugs_keep_everything_but_who_is_joined_to_whom():
    drugs, _ = drug_variants(toy(), NAMES, NODES)["drugs"]
    out, _ = drug_variants(toy(), NAMES, NODES)["drugs_shuffled"]
    assert together(out) != together(drugs)
    everything = Triples(*(np.concatenate([getattr(t, f) for t in out.values()]) for f in ("src", "rel", "dst")))
    original = Triples(*(np.concatenate([getattr(t, f) for t in drugs.values()]) for f in ("src", "rel", "dst")))
    partners = lambda t: np.asarray(neighbour_matrix(t, NODES).sum(axis=1)).ravel()
    assert np.array_equal(partners(everything), partners(original))
    for name in drugs:
        assert np.array_equal(np.bincount(out[name].rel), np.bincount(drugs[name].rel))
        assert {(d, r, s) for s, r, d in rows(out[name])} == set(rows(out[name]))


def test_cuts_take_every_path_and_leave_the_other_end_alone():
    hierarchy = only_relations(toy(), np.array([2]))
    cuts = choose_cuts(hierarchy, NODES, np.random.default_rng(0), 4)
    assert len(cuts["edge"]) > 0
    before = neighbour_matrix(hierarchy["train"], NODES)
    paths, others = (neighbour_matrix(without_pairs(hierarchy, cuts["high"], cuts[key], NODES)["train"], NODES) for key in ("on_path", "off_path"))
    assert paths.sum() == others.sum() < before.sum()
    for i, edge in enumerate(cuts["edge"]):
        ends = {int(hierarchy["valid"].src[edge]), int(hierarchy["valid"].dst[edge])}
        mine = cuts["target"] == i
        (high,) = set(cuts["high"][mine].tolist())
        (low,) = ends - {high}
        between = set(before[low].indices) & set(before[high].indices)
        assert set(cuts["on_path"][mine].tolist()) == between and not set(cuts["off_path"][mine].tolist()) & set(before[low].indices)
        assert not set(paths[low].indices) & set(paths[high].indices)


def test_cut_edges_still_count_as_true():
    hierarchy = only_relations(toy(), np.array([2]))
    cuts = choose_cuts(hierarchy, NODES, np.random.default_rng(0), 4)
    out = without_pairs(hierarchy, cuts["high"], cuts["on_path"], NODES)
    assert together(out) == together(hierarchy) and rows(out["valid"]) == rows(hierarchy["valid"])


def test_main_writes_directories_the_other_modules_read(tmp_path):
    write_variant(toy(), NAMES, NODES, tmp_path / "graph")
    main(["--inputs-dir", str(tmp_path / "graph"), "--output-dir", str(tmp_path / "out"), "--targets", "3"])
    for name in ("drugs", "drugs_by_edge", "drugs_shuffled", "drugs_merged", "drugs_merged_shuffled", "functions", "functions_paths_cut", "functions_others_cut"):
        inputs, (triples, n, r) = load_inputs(tmp_path / "out" / name), load_edges(tmp_path / "out" / name)
        assert inputs.num_nodes == n == NODES and inputs.num_relations == r == len(json.loads((tmp_path / "out" / name / "edge_types.json").read_text()))
        assert all(rows(inputs.triples[split]) == rows(triples[split]) for split in triples)
    assert len(np.load(tmp_path / "out" / "cuts.npz")["edge"]) <= 3
