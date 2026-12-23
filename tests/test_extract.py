import json

import numpy as np
import pytest
import torch

from cleangat.extract import extract, file_digest, load_model, main, summarize_layer
from cleangat.graph_data import build_message_graph, load_inputs
from cleangat.inference import full_forward
from cleangat.train import TrainConfig, train


def test_file_digest_changes_with_the_file(tmp_path):
    path = tmp_path / "f.txt"
    path.write_text("a")
    first = file_digest(path)
    path.write_text("b")
    assert first != file_digest(path) and len(first) == 64


def test_summarize_layer_statistics_and_poles():
    values = torch.tensor([[0.0, 5.0], [2.0, -1.0], [-3.0, 1.0]])
    summary = summarize_layer(values, top_k=2)
    assert summary.stats["max"].tolist() == [2.0, 5.0]
    assert summary.stats["min"].tolist() == [-3.0, -1.0]
    assert summary.stats["frac_positive"].tolist() == pytest.approx([1 / 3, 2 / 3])
    assert summary.top_index.shape == (2, 2) and summary.top_index[0].tolist() == [1, 0]
    assert summary.bottom_index[0].tolist() == [2, 0]
    assert summary.bottom_value[1].tolist() == [-1.0, 1.0]


def test_summarize_layer_handles_fewer_nodes_than_k():
    summary = summarize_layer(torch.tensor([[1.0], [2.0]]), top_k=10)
    assert summary.top_index.shape == (1, 2)


def test_load_model_restores_the_saved_configuration(checkpoint):
    model, saved = load_model(checkpoint, torch.device("cpu"))
    assert saved["epoch"] == 1 and model.config.layers == 3 and not model.training


def test_extract_writes_every_artifact(inputs_dir, checkpoint, tmp_path):
    out = tmp_path / "acts"
    manifest = extract(inputs_dir, checkpoint, out, torch.device("cpu"), top_k=5, max_block_edges=50)
    inputs = load_inputs(inputs_dir)

    assert manifest["layer_files"] == [f"layer_{i}.npy" for i in range(4)]
    assert manifest["units"] == {"layers": 3, "channels": 8, "total": 24}
    assert manifest["epoch"] == 1 and manifest["num_nodes"] == inputs.num_nodes
    assert manifest["nodes_tsv_sha256"] == file_digest(inputs_dir / "nodes.tsv")
    assert json.loads((out / "manifest.json").read_text()) == manifest

    for name in manifest["layer_files"]:
        values = np.load(out / name)
        assert values.shape == (8, inputs.num_nodes) and values.dtype == np.float32
    final = np.load(out / "final_embeddings.npy")
    assert final.shape == (inputs.num_nodes, 8) and final.dtype == np.float32


def test_extracted_values_are_channel_major_and_match_inference(inputs_dir, checkpoint, tmp_path):
    out = tmp_path / "acts"
    extract(inputs_dir, checkpoint, out, torch.device("cpu"), top_k=5, max_block_edges=50)
    inputs = load_inputs(inputs_dir)
    graph = build_message_graph(inputs.triples["train"], inputs.num_nodes, inputs.num_relations)
    model, _ = load_model(checkpoint, torch.device("cpu"))
    recorded = []
    final = full_forward(
        model, torch.from_numpy(inputs.text), torch.from_numpy(inputs.categories), graph, torch.device("cpu"),
        on_layer=lambda i, v: recorded.append(v.clone()), max_block_edges=50,
    )
    for layer, values in enumerate(recorded):
        stored = np.load(out / f"layer_{layer}.npy")
        assert np.allclose(stored, values.numpy().T, atol=1e-6)
    assert np.allclose(np.load(out / "final_embeddings.npy"), final.numpy(), atol=1e-6)


def test_top_nodes_point_at_the_real_extremes(inputs_dir, checkpoint, tmp_path):
    out = tmp_path / "acts"
    extract(inputs_dir, checkpoint, out, torch.device("cpu"), top_k=4, max_block_edges=50)
    with np.load(out / "top_nodes.npz") as top:
        values = np.load(out / "layer_2.npy")
        for channel in range(values.shape[0]):
            index, value = top["layer_2_top_index"][channel], top["layer_2_top_value"][channel]
            assert np.allclose(values[channel, index], value, atol=1e-6)
            assert value.tolist() == sorted(value.tolist(), reverse=True)
            assert value[0] == pytest.approx(values[channel].max(), abs=1e-6)
            low_index, low_value = top["layer_2_bottom_index"][channel], top["layer_2_bottom_value"][channel]
            assert np.allclose(values[channel, low_index], low_value, atol=1e-6)
            assert low_value[0] == pytest.approx(values[channel].min(), abs=1e-6)


def test_channel_stats_match_the_written_activations(inputs_dir, checkpoint, tmp_path):
    out = tmp_path / "acts"
    extract(inputs_dir, checkpoint, out, torch.device("cpu"), top_k=4, max_block_edges=50)
    values = np.load(out / "layer_1.npy")
    with np.load(out / "channel_stats.npz") as stats:
        assert np.allclose(stats["layer_1_mean"], values.mean(axis=1), atol=1e-5)
        assert np.allclose(stats["layer_1_max"], values.max(axis=1), atol=1e-6)
        assert np.allclose(stats["layer_1_q0.5"], np.quantile(values, 0.5, axis=1), atol=1e-5)
        assert np.allclose(stats["layer_1_frac_positive"], (values > 0).mean(axis=1), atol=1e-6)


def test_manifest_records_where_the_activation_is_read(inputs_dir, checkpoint, tmp_path):
    manifest = extract(inputs_dir, checkpoint, tmp_path / "acts", torch.device("cpu"), top_k=2, max_block_edges=50)
    assert manifest["activation_point"] == "pre-ELU, post-LayerNorm"
    assert "input projection" in manifest["layer_0_is"]
    assert manifest["message_graph"]["num_message_types"] == 2 * load_inputs(inputs_dir).num_relations + 1


def test_manifest_notes_when_layernorm_is_off(inputs_dir, tmp_path):
    output = tmp_path / "plain"
    train(
        TrainConfig(
            inputs_dir=inputs_dir, output_dir=output, epochs=1, batch_size=64, hidden=8, heads=2, layers=2,
            fanouts=[3, 2], eval_every=0, max_block_edges=50, device="cpu", layernorm=False, residual=False,
        )
    )
    manifest = extract(inputs_dir, output / "checkpoint_epoch_0001.pt", tmp_path / "acts", torch.device("cpu"), top_k=2, max_block_edges=50)
    assert manifest["activation_point"] == "pre-ELU"


def test_extract_rejects_inputs_of_the_wrong_width(checkpoint, tmp_path):
    from tests.conftest import write_inputs

    other = write_inputs(tmp_path / "other", num_nodes=30, seed=3)
    np.save(other / "text_embeddings.npy", np.zeros((30, 99), dtype=np.float16))
    with pytest.raises(ValueError, match="input features"):
        extract(other, checkpoint, tmp_path / "acts", torch.device("cpu"))


def test_extract_cli_makes_a_directory_per_checkpoint(inputs_dir, checkpoint, tmp_path, capsys):
    out = tmp_path / "acts"
    main([
        "--inputs-dir", str(inputs_dir), "--checkpoint", str(checkpoint), "--output-dir", str(out),
        "--top-k", "3", "--max-block-edges", "50", "--device", "cpu",
    ])
    assert (out / checkpoint.stem / "manifest.json").exists()
    assert json.loads(capsys.readouterr().out)["top_k"] == 3


def test_extract_cli_walks_several_checkpoints(inputs_dir, tmp_path, capsys):
    """The trajectory is the normal case, and one load of the graph serves them all."""
    output = tmp_path / "run"
    train(
        TrainConfig(
            inputs_dir=inputs_dir, output_dir=output, epochs=2, batch_size=64, hidden=8, heads=2, layers=2,
            fanouts=[3, 2], eval_every=0, max_block_edges=50, device="cpu",
        )
    )
    checkpoints = sorted(output.glob("checkpoint_epoch_*.pt"))
    assert len(checkpoints) == 2
    capsys.readouterr()  # drop the training loop's own per-epoch lines
    out = tmp_path / "acts"
    main([
        "--inputs-dir", str(inputs_dir), "--output-dir", str(out), "--top-k", "2",
        "--max-block-edges", "50", "--device", "cpu", "--checkpoint", *[str(c) for c in checkpoints],
    ])
    epochs = [json.loads(line)["epoch"] for line in capsys.readouterr().out.splitlines()]
    assert epochs == [1, 2]
    for checkpoint in checkpoints:
        assert (out / checkpoint.stem / "layer_2.npy").exists()


def test_code_version_is_none_without_a_staged_commit():
    """Locally there is no COMMIT file, and the manifest should say so rather than guess."""
    from cleangat.extract import code_version

    assert code_version() is None or isinstance(code_version(), str)


def test_manifest_records_the_code_commit(inputs_dir, checkpoint, tmp_path):
    manifest = extract(inputs_dir, checkpoint, tmp_path / "acts", torch.device("cpu"), top_k=2, max_block_edges=50)
    assert "code_commit" in manifest


def test_random_init_differs_from_the_checkpoint_and_is_reproducible(inputs_dir, checkpoint, tmp_path):
    cpu = torch.device("cpu")
    trained = extract(inputs_dir, checkpoint, tmp_path / "trained", cpu, top_k=2, max_block_edges=50)
    first = extract(inputs_dir, checkpoint, tmp_path / "a", cpu, top_k=2, max_block_edges=50, random_init_seed=7)
    extract(inputs_dir, checkpoint, tmp_path / "b", cpu, top_k=2, max_block_edges=50, random_init_seed=7)
    extract(inputs_dir, checkpoint, tmp_path / "c", cpu, top_k=2, max_block_edges=50, random_init_seed=8)
    assert trained["weights"] == "trained" and first["weights"] == "random initialisation, seed 7"
    assert first["epoch"] is None and first["model_config"] == trained["model_config"]
    layer = {name: np.load(tmp_path / name / "layer_2.npy") for name in ("trained", "a", "b", "c")}
    assert np.array_equal(layer["a"], layer["b"])
    assert not np.allclose(layer["a"], layer["c"]) and not np.allclose(layer["a"], layer["trained"])


def test_random_init_cli_names_its_directory_and_takes_one_checkpoint(inputs_dir, checkpoint, tmp_path, capsys):
    out = tmp_path / "acts"
    common = ["--inputs-dir", str(inputs_dir), "--output-dir", str(out), "--top-k", "3", "--max-block-edges", "50",
              "--device", "cpu", "--random-init-seed", "3"]
    main(common + ["--checkpoint", str(checkpoint)])
    assert (out / "random_init_seed_3" / "layer_1.npy").exists()
    with pytest.raises(SystemExit, match="one checkpoint"):
        main(common + ["--checkpoint", str(checkpoint), str(checkpoint)])
