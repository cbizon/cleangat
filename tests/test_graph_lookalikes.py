import json

import numpy as np
import pytest

from cleangat.features import load_node_table, load_relation_names
from cleangat.graph_data import KnownTriples, Triples, load_inputs
from cleangat.graph_lookalikes import (
    MIN_RELATION_EDGES,
    align_ranks,
    by_degree,
    compute,
    describe_members,
    edge_degrees,
    held_out_sample,
    load_triples,
    main,
    node_structure,
    overlap_ignoring_direction,
    scores,
    similarity_ranks,
    twin_distribution,
)
from cleangat.lipids import edge_twins, neighbourhood_matrix


def test_load_triples_matches_load_inputs(inputs_dir):
    ours, theirs = load_triples(inputs_dir), load_inputs(inputs_dir).triples
    for name in theirs:
        assert np.array_equal(ours[name].src, theirs[name].src) and np.array_equal(ours[name].rel, theirs[name].rel)
        assert np.array_equal(ours[name].dst, theirs[name].dst)


def test_twin_distribution_bands_cover_every_node():
    out = twin_distribution(np.array([0, 0, 3, 12, 150, 5000]))
    shares = {band["label"]: band["share"] for band in out["bands"]}
    assert shares == {"no twin": pytest.approx(2 / 6), "1 to 9 twins": pytest.approx(1 / 6), "10 to 99 twins": pytest.approx(1 / 6),
                      "100 to 999 twins": pytest.approx(1 / 6), "1,000 or more twins": pytest.approx(1 / 6)}
    assert out["max"] == 5000 and out["median"] == 7.5


def star_graph(tmp_path):
    """Six leaves that all point at the same two hubs (identical neighbourhoods), and two nodes with their own edges."""
    from tests.conftest import write_inputs

    directory = write_inputs(tmp_path / "star", num_nodes=12)
    leaves, hubs = np.arange(6), np.array([6, 7])
    src = np.concatenate([np.repeat(leaves, 2), [8, 9]])
    dst = np.concatenate([np.tile(hubs, 6), [10, 11]])
    rel = np.zeros(len(src), dtype=np.int32)
    np.savez(directory / "edges.npz", src=src.astype(np.int32), dst=dst.astype(np.int32), edge_type=rel, split=np.zeros(len(src), dtype=np.uint8))
    return directory


def test_node_structure_finds_identical_leaves(tmp_path):
    directory = star_graph(tmp_path)
    nodes, names = load_node_table(directory), load_relation_names(directory)
    out = node_structure(load_triples(directory)["train"], nodes, names)
    assert out["nodes"] == 12 and out["nodes_with_training_edges"] == 12
    # the six leaves are twins of each other, and so are the two hubs; the other four nodes have none
    assert out["with_twin"] == pytest.approx(8 / 12) and out["with_exact_duplicate"] == pytest.approx(8 / 12)
    assert out["twin_counts"]["max"] == 5
    top = out["largest_duplicate_sets"][0]
    assert top["size"] == 6 and top["median_neighbours"] == 2
    assert {edge["share"] for edge in top["shared"]} == {1.0} and len(top["shared"]) == 2
    assert all(edge["edge"].startswith(f"{names[0]} to node") for edge in top["shared"])
    assert sum(row["nodes"] for row in out["by_type"]) == 12
    # families need five neighbours each, so only the hubs (six leaves each) form one
    assert out["families"]["count"] == 1 and out["families"]["largest"][0]["size"] == 2


def test_describe_members_reports_type_mix(tmp_path):
    directory = star_graph(tmp_path)
    nodes, names = load_node_table(directory), load_relation_names(directory)
    matrix, codes = neighbourhood_matrix(load_triples(directory)["train"], 12, len(names))
    out = describe_members(np.array([6, 7]), matrix, codes, nodes, names)
    assert out["size"] == 2 and 0.5 <= out["type_share"] <= 1 and out["median_neighbours"] == 6
    assert out["shared"][0]["edge"].startswith(f"{names[0]} from node") and out["shared"][0]["share"] == 1.0


def test_held_out_sample_adds_edges_per_relation():
    rng = np.random.default_rng(0)
    rel = np.concatenate([np.zeros(2000, dtype=np.int64), np.ones(MIN_RELATION_EDGES, dtype=np.int64), np.full(3, 2)])
    valid = Triples(np.arange(len(rel)), rel, np.arange(len(rel)))
    chosen, uniform = held_out_sample(valid, 3, rng, sample=100, per_relation=40)
    assert uniform.sum() == 100 and np.array_equal(chosen, np.unique(chosen))
    assert (valid.rel[chosen] == 1).sum() >= 40  # the small supported relation is topped up
    assert (valid.rel[chosen] == 2).sum() == (valid.rel[chosen[uniform]] == 2).sum()  # an unsupported one is not


def test_align_ranks_finds_rows_and_refuses_gaps():
    ranks = {"src": np.array([3, 1, 2]), "rel": np.array([0, 1, 0]), "dst": np.array([4, 0, 2])}
    edges = Triples(np.array([2, 3]), np.array([0, 0]), np.array([2, 4]))
    assert align_ranks(ranks, edges, 5, 2).tolist() == [2, 0]
    with pytest.raises(ValueError, match="not in the rank file"):
        align_ranks(ranks, Triples(np.array([0]), np.array([0]), np.array([0])), 5, 2)
    doubled = {key: np.concatenate([value, value[:1]]) for key, value in ranks.items()}
    with pytest.raises(ValueError, match="twice"):
        align_ranks(doubled, edges, 5, 2)


def test_scores_split_edges_by_overlap():
    valid = Triples(np.arange(6), np.array([0, 0, 0, 1, 1, 1]), np.arange(6) + 10)
    ranks = {"src": valid.src, "rel": valid.rel, "dst": valid.dst, "ranks": np.array([[1, 1], [1, 1], [2, 2], [10, 10], [10, 10], [5, 5]], dtype=float),
             "rivals": np.full((6, 2), 999.0)}
    chosen, uniform = np.arange(6), np.array([True, True, True, True, True, False])
    overlap = np.array([0.9, 0.6, 0.55, 0.1, 0.0, 0.0])
    relations = [{"id": 0, "twin_share": 1.0, "train_edges": 10}, {"id": 1, "twin_share": 0.0, "train_edges": 500}]
    out = scores(ranks, valid, chosen, uniform, overlap, relations, 20, 2)
    assert out["correlation_with_twin_share"] is None  # two relations are too few to correlate
    assert out["mrr"] == pytest.approx((1 + 1 + 0.5 + 0.1 + 0.1 + 0.2) / 6)
    assert out["per_relation_mrr"] == {"0": pytest.approx(2.5 / 3), "1": pytest.approx(0.4 / 3)}
    assert out["relation_mean_mrr"] == pytest.approx((2.5 / 3 + 0.4 / 3) / 2)
    assert out["mrr_with_twin"] == pytest.approx(2.5 / 3) and out["mrr_without_twin"] == pytest.approx(0.1)
    assert out["sample_mrr"] == pytest.approx(2.7 / 5)  # the edge outside the uniform sample is left out
    assert out["edges_no_stand_in"] == 1 and out["mrr_no_stand_in"] == pytest.approx(0.1)  # only the sampled edge with nothing to copy from
    assert scores(ranks, valid, chosen, uniform, np.full(6, 0.3), relations, 20, 2)["mrr_no_stand_in"] is None
    assert [row["edges"] for row in out["by_overlap"]] == [1, 1, 0, 0, 0, 1, 1, 0, 0, 1]
    assert out["hits_at_1"] == pytest.approx(2 / 6) and out["hits_at_10"] == 1.0
    assert out["per_relation_rivals"]["0"] == 999.0


def test_by_degree_bins_double_and_split_on_twins():
    degree = np.array([0, 1, 2, 3, 4, 7, 8])
    overlap = np.array([0.0, 0.2, 0.6, 0.4, 0.9, 0.1, 0.5])
    spread = by_degree(degree, overlap)
    assert [(row["low"], row["high"], row["edges"]) for row in spread] == [(0, 1, 1), (1, 2, 1), (2, 4, 2), (4, 8, 2), (8, 16, 1)]
    assert spread[2]["median_overlap"] == pytest.approx(0.5) and spread[2]["twin_share"] == 0.5
    scored = by_degree(degree, overlap, np.array([0.1, 0.2, 1.0, 0.5, 1.0, 0.25, 0.5]))
    assert scored[2]["mrr"] == pytest.approx(0.75) and scored[2]["mrr_with_twin"] == 1.0 and scored[2]["mrr_without_twin"] == 0.5
    assert scored[0]["mrr_with_twin"] is None and scored[0]["edges_with_twin"] == 0


def test_edge_degrees_take_the_lower_and_higher_endpoint(inputs_dir):
    triples = load_triples(inputs_dir)
    train, valid = triples["train"], triples["valid"]
    n = load_node_table(inputs_dir).num_nodes
    matrix, _ = neighbourhood_matrix(train, n, int(train.rel.max()) + 1)
    degrees = edge_degrees(matrix, valid)
    count = np.bincount(np.concatenate([train.src, train.dst]), minlength=n)
    assert np.array_equal(degrees["lower"], np.minimum(count[valid.src], count[valid.dst]))
    assert np.array_equal(degrees["higher"], np.maximum(count[valid.src], count[valid.dst]))


def test_scores_correlate_across_three_or_more_relations():
    valid = Triples(np.arange(3), np.arange(3), np.arange(3) + 10)
    ranks = {"src": valid.src, "rel": valid.rel, "dst": valid.dst, "ranks": np.array([[1, 1], [2, 2], [10, 10]], dtype=float), "rivals": np.full((3, 2), 9.0)}
    relations = [{"id": 0, "twin_share": 0.9, "train_edges": 10}, {"id": 1, "twin_share": 0.5, "train_edges": 500}, {"id": 2, "twin_share": 0.1, "train_edges": 5000}]
    out = scores(ranks, valid, np.arange(3), np.ones(3, dtype=bool), np.array([0.9, 0.5, 0.1]), relations, 20, 3)
    assert out["correlation_with_twin_share"] == pytest.approx(1.0) and out["correlation_with_train_edges"] == pytest.approx(-1.0)
    assert out["correlation_per_edge"] == pytest.approx(1.0)


def test_compute_and_cli(inputs_dir, tmp_path, capsys):
    triples = load_triples(inputs_dir)
    valid = triples["valid"]
    rng = np.random.default_rng(1)
    np.savez(tmp_path / "ranks.npz", src=valid.src, rel=valid.rel, dst=valid.dst, ranks=rng.integers(1, 50, size=(len(valid), 2)),
             rivals=np.full((len(valid), 2), 999))
    result = compute(inputs_dir, {"model": tmp_path / "ranks.npz"}, sample=1000)
    assert result["edges"] == {name: len(t) for name, t in triples.items()}
    assert result["held_out"]["sampled"] == len(valid)
    assert sum(row["edges"] for row in result["held_out"]["by_overlap"]) == len(valid)
    assert 0 <= result["held_out"]["with_twin"] <= 1
    assert result["scores"]["model"]["ranked_edges"] == len(valid)
    for end in ("lower", "higher"):
        assert sum(row["edges"] for row in result["held_out"]["by_degree"][end]) == len(valid)
        assert sum(row["edges"] for row in result["scores"]["model"]["by_degree"][end]) == len(valid)
        assert -1 <= result["held_out"]["correlation_overlap_with_degree"][end] <= 1
    assert "node_structure" in result and result["node_structure"]["nodes"] == load_node_table(inputs_dir).num_nodes
    for relation in result["relations_reported"]:
        assert relation["valid_edges"] >= MIN_RELATION_EDGES

    main(["--inputs-dir", str(inputs_dir), "--output", str(tmp_path / "out" / "lookalikes.json"), "--skip-nodes"])
    saved = json.loads((tmp_path / "out" / "lookalikes.json").read_text())
    assert "node_structure" not in saved and saved["scores"] == {}
    assert "held_out" in capsys.readouterr().out
    with pytest.raises(ValueError, match="NAME=PATH"):
        main(["--inputs-dir", str(inputs_dir), "--output", str(tmp_path / "x.json"), "--ranks", "nopath"])


def test_similarity_ranks_reads_one_variant_and_threshold(inputs_dir, tmp_path):
    from cleangat.similarity import GRID, VARIANTS

    valid = load_triples(inputs_dir)["valid"]
    rank = np.zeros((len(valid), 2, len(VARIANTS), len(GRID)), dtype=np.int64)
    rank[:, :, VARIANTS.index("sum_squared"), 0] = 7
    rank[:, :, VARIANTS.index("count"), GRID.index(0.5)] = 3
    np.savez(tmp_path / "sim.npz", src=valid.src, rel=valid.rel, dst=valid.dst, rank=rank, rivals=np.full((len(valid), 2), 999))
    assert (similarity_ranks(tmp_path / "sim.npz")["ranks"] == 7).all()
    assert (similarity_ranks(tmp_path / "sim.npz", "count", 0.5)["ranks"] == 3).all()
    result = compute(inputs_dir, {}, sample=1000, with_nodes=False, similarity={"similarity": tmp_path / "sim.npz"})
    assert result["scores"]["similarity"]["mrr"] == pytest.approx(1 / 7)
    main(["--inputs-dir", str(inputs_dir), "--output", str(tmp_path / "o.json"), "--skip-nodes", "--similarity", f"sim={tmp_path / 'sim.npz'}"])
    assert json.loads((tmp_path / "o.json").read_text())["scores"]["sim"]["hits_at_10"] == 1.0


def test_compute_leaves_nodes_out_of_the_graph(inputs_dir, tmp_path):
    from cleangat.graph_data import triples_without_nodes

    np.save(tmp_path / "excluded.npy", np.arange(0, 15))
    triples = load_triples(inputs_dir)
    thinned = triples_without_nodes(triples, np.arange(0, 15), 60, 4)
    result = compute(inputs_dir, {}, sample=1000, with_nodes=False, exclude_nodes=tmp_path / "excluded.npy")
    assert result["edges"] == {name: len(t) for name, t in thinned.items()}
    assert result["held_out"]["sampled"] == len(thinned["valid"]) < len(triples["valid"])
    main(["--inputs-dir", str(inputs_dir), "--output", str(tmp_path / "thinned.json"), "--skip-nodes", "--exclude-nodes", str(tmp_path / "excluded.npy")])
    assert json.loads((tmp_path / "thinned.json").read_text())["edges"] == result["edges"]


def test_overlap_ignoring_direction_joins_neighbours_seen_from_either_end(inputs_dir, tmp_path):
    # Nodes 1 and 5 share neighbours 2, 3 and 4 by relation 0, but 1 is the subject of its edges and 5 the object; 5 is also linked to 9.
    train = Triples(np.array([1, 1, 1, 2, 3, 4, 5]), np.zeros(7, dtype=np.int64), np.array([2, 3, 4, 5, 5, 5, 9]))
    held_out = Triples(np.array([1]), np.array([0]), np.array([9]))
    pointed, _ = neighbourhood_matrix(train, 10, 2)

    assert edge_twins(pointed, KnownTriples.from_triples([train], 10, 2), held_out)["best"][0] == 0
    assert overlap_ignoring_direction(train, held_out, 10, 2, np.array([0]))[0] == pytest.approx(3 / 4)
    # naming another relation changes nothing
    assert overlap_ignoring_direction(train, held_out, 10, 2, np.array([1]))[0] == 0

    output = tmp_path / "undirected.json"
    main(["--inputs-dir", str(inputs_dir), "--output", str(output), "--sample", "50", "--skip-nodes", "--undirected", "interacts_with"])
    reported = json.loads(output.read_text())["held_out"]["ignoring_direction"]
    assert reported["relations"] == ["interacts_with"] and 0 < reported["share_of_train"] < 1 and 0 <= reported["with_twin"] <= 1
    with pytest.raises(ValueError, match="Not relations"):
        compute(inputs_dir, {}, sample=50, with_nodes=False, undirected=["no such relation"])
