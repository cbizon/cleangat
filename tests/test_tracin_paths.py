import numpy as np

from cleangat import middle_edge as me
from cleangat import tracin_paths as tp


def test_groups_split_nothing_to_copy_from_hardly_anything():
    assert tp.group_of(np.array([0.0, 0.01, 0.1, 0.3, 0.69, 0.7, 0.9, 1.0])).tolist() == [0, 1, -1, 2, 2, -1, 3, 3]


def test_accurate_edges_need_a_good_rank_from_both_ends_and_enough_rivals(tmp_path):
    ids = np.arange(4)
    np.savez(tmp_path / "r.npz", src=ids, rel=ids, dst=ids, ranks=np.array([[1, 3], [1, 4], [1, 1], [2, 2]]), rivals=np.array([[500, 100], [500, 500], [99, 500], [900, 900]]))
    edges = tp.accurate_edges([tmp_path / "r.npz", tmp_path / "r.npz"])
    assert edges["src"].tolist() == [0, 3, 0, 3] and edges["split"].tolist() == [0, 0, 1, 1]


def test_connections_count_direct_edges_and_two_step_paths():
    # 0 and 1 share 2 and 3; 0 and 4 are joined directly and share 3
    edges = np.array([(0, 2), (2, 1), (1, 3), (3, 0), (0, 4), (4, 3)])
    adj = me.adjacency(edges[:, 0], edges[:, 1], 6)
    found = tp.connections(adj, np.array([0, 0, 0]), np.array([1, 4, 5]), chunk=2)
    assert found["direct"].tolist() == [False, True, False] and found["two_step"].tolist() == [2, 1, 0]


def test_describe_shards_cover_every_edge_once(inputs_dir, tmp_path):
    from cleangat.graph_lookalikes import load_triples

    valid = load_triples(inputs_dir)["valid"]
    n = len(valid)
    np.savez(tmp_path / "ranks.npz", src=valid.src, rel=valid.rel, dst=valid.dst, ranks=np.ones((n, 2)), rivals=np.full((n, 2), 200))
    for shard in range(3):
        tp.main(["describe", "--inputs-dir", str(inputs_dir), "--ranks", str(tmp_path / "ranks.npz"), "--output-dir", str(tmp_path / "out"), "--shard", str(shard), "--shards", "3"])
    merged = tp.merge_shards(tmp_path / "out", 3)
    key = lambda s, r, o: sorted(zip(s.tolist(), r.tolist(), o.tolist()))
    assert key(merged["src"], merged["rel"], merged["dst"]) == key(valid.src, valid.rel, valid.dst)
    assert ((merged["similarity"] >= 0) & (merged["similarity"] <= 1)).all()
