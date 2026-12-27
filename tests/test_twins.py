import numpy as np

from cleangat import twins
from cleangat.graph_data import Triples


def _graph():
    """Nodes 0-3 share ten neighbours (20-29); 4 shares nine of them; 5 has other neighbours; 6 and 7 share one neighbour only."""
    src, dst = [], []
    for node in range(4):
        src += [node] * 10
        dst += list(range(20, 30))
    src += [4] * 9
    dst += list(range(20, 29))
    src += [5] * 10
    dst += list(range(30, 40))
    src += [6, 7]
    dst += [40, 40]
    src, dst = np.array(src), np.array(dst)
    return Triples(src, np.zeros(len(src), dtype=np.int64), dst), 41


def test_twin_families_group_near_identical_neighbourhoods():
    train, n = _graph()
    families = twins.twin_families(train, n)
    assert len({families[i] for i in range(5)}) == 1  # 4 overlaps the others at 0.9
    assert families[5] != families[0]
    assert families[6] != families[7]  # identical neighbourhoods, but one neighbour is under the floor
    assert twins.twin_families(train, n, min_neighbours=1)[6] == twins.twin_families(train, n, min_neighbours=1)[7]


def test_a_stricter_threshold_splits_the_family():
    train, n = _graph()
    families = twins.twin_families(train, n, threshold=0.95)
    assert len({families[i] for i in range(4)}) == 1 and families[4] != families[0]


def test_redundant_nodes_keep_the_best_connected_member():
    families = np.array([0, 0, 0, 1, 2, 2])
    degree = np.array([3, 9, 9, 1, 4, 4])
    assert twins.redundant_nodes(families, degree).tolist() == [0, 2, 5]


def test_cli_writes_the_nodes_to_leave_out(inputs_dir, tmp_path, capsys):
    out = tmp_path / "twins" / "excluded.npy"
    twins.main(["--inputs-dir", str(inputs_dir), "--output", str(out), "--min-neighbours", "1", "--threshold", "0.3"])
    excluded = np.load(out)
    assert excluded.ndim == 1 and len(np.unique(excluded)) == len(excluded)
    assert "families" in capsys.readouterr().out
