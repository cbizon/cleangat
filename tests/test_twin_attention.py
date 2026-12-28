import json

import numpy as np
import pytest
import torch
from scipy import sparse

from cleangat.extract import load_model
from cleangat.graph_data import Triples, build_message_graph, load_inputs
from cleangat.inference import full_forward
from cleangat.twin_attention import MEASURES, attention_matrices, compute, main, measure, split_mass, summarise, uniform_matrix


def test_attention_rows_sum_to_one_and_cover_the_message_edges_and_self_loops(inputs_dir, checkpoint):
    inputs = load_inputs(inputs_dir)
    graph = build_message_graph(inputs.triples["train"], inputs.num_nodes, inputs.num_relations)
    model, _ = load_model(checkpoint, torch.device("cpu"))
    text, categories = torch.from_numpy(inputs.text), torch.from_numpy(inputs.categories)
    matrices = attention_matrices(model, text, categories, graph, torch.device("cpu"), max_block_edges=50)
    uniform = uniform_matrix(graph)
    assert len(matrices) == 3
    for matrix in matrices:
        assert np.allclose(np.asarray(matrix.sum(axis=1)).ravel(), 1.0, atol=1e-5)
        assert np.array_equal(matrix.indptr, uniform.indptr) and np.array_equal(matrix.indices, uniform.indices)
    assert np.allclose(np.asarray(uniform.sum(axis=1)).ravel(), 1.0)
    assert (uniform.diagonal() > 0).all()
    # asking for the attention does not change what the model computes
    plain = full_forward(model, text, categories, graph, torch.device("cpu"), max_block_edges=50)
    seen = []
    watched = full_forward(model, text, categories, graph, torch.device("cpu"), max_block_edges=50, on_attention=lambda *args: seen.append(args[0]))
    assert torch.equal(plain, watched) and set(seen) == {0, 1, 2}


def test_split_mass_separates_self_twins_and_others():
    nodes = np.array([0, 1])
    paths = sparse.csr_matrix(np.array([[0.2, 0.5, 0.3, 0.0], [0.0, 1.0, 0.0, 0.0]]))
    overlap = sparse.csr_matrix(np.array([[0.0, 0.8, 0.1, 0.9], [0.8, 0.0, 0.0, 0.0]]))
    out = split_mass(paths, nodes, overlap)
    assert out["self"].tolist() == [0.2, 1.0]
    assert out["twins"].tolist() == [0.5, 0.0]
    assert out["others"] == pytest.approx([0.3, 0.0])
    # node 0: (0.5 * 0.8 + 0.3 * 0.1) of the 0.8 that is not on itself; node 1 hears only itself
    assert out["overlap_weighted"] == pytest.approx([0.43 / 0.8, 0.0])


def test_identical_leaves_hear_each_other_in_two_steps_and_not_in_one():
    # leaves 0..3 all point at hubs 4 and 5: the leaves are twins of each other and are not neighbours
    train = Triples(np.repeat(np.arange(4), 2), np.zeros(8, dtype=np.int64), np.tile([4, 5], 4))
    uniform = uniform_matrix(build_message_graph(train, 6, 1))
    measured = measure({"two": (uniform, uniform), "one": (uniform,)}, train, 6, np.arange(6), budget=10)
    assert measured["twins"].tolist() == [3, 3, 3, 3, 1, 1]
    assert measured["degree"].tolist() == [2, 2, 2, 2, 4, 4]
    assert np.allclose(measured["one/twins"], 0.0)
    # a leaf gives each hub 1/3, and each hub gives each of its four leaves 1/5: 2 * 1/3 * 1/5 to each of the three other leaves
    assert measured["two/twins"][:4] == pytest.approx([0.4] * 4)
    assert measured["two/self"][:4] == pytest.approx([1 / 9 + 2 / 15] * 4)
    for name in ("one", "two"):
        assert np.allclose(sum(measured[f"{name}/{m}"] for m in ("self", "twins", "others")), 1.0)
    rows = summarise(measured, ["two", "one"])
    assert [row["nodes"] for row in rows] == [0, 6, 0, 0, 0] and rows[0]["two"]["twins"] is None
    assert rows[1]["two"]["twins"] == pytest.approx(np.mean(measured["two/twins"]))


def test_compute_and_cli(inputs_dir, checkpoint, tmp_path, capsys):
    summary, measured = compute(inputs_dir, checkpoint, sample=25)
    assert summary["sampled_nodes"] == 25 == len(measured["node"])
    assert summary["paths"] == ["uniform, two steps", "uniform, one step", "attention, layers 3 and 2", "attention, layers 2 and 1", "attention, layer 3"]
    assert sum(row["nodes"] for row in summary["by_twins"]) == 25
    for name in summary["paths"]:
        assert set(MEASURES) <= {key.split("/")[1] for key in measured if key.startswith(name)}
        assert np.allclose(sum(measured[f"{name}/{m}"] for m in ("self", "twins", "others")), 1.0, atol=1e-5)
    main(["--inputs-dir", str(inputs_dir), "--checkpoint", str(checkpoint), "--output", str(tmp_path / "out" / "attention.json"), "--sample", "10"])
    assert json.loads((tmp_path / "out" / "attention.json").read_text())["sampled_nodes"] == 10
    assert (tmp_path / "out" / "attention.npz").exists() and "no twin" in capsys.readouterr().out
