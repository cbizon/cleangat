import json

import pytest
import torch
import torch.nn.functional as F

from cleangat import rotate
from cleangat.replace import embeddings_from, embeddings_with
from tests.test_replace import CPU, _harness


def _generator(seed=0):
    return torch.Generator().manual_seed(seed)


def test_random_rotation_is_orthogonal_and_reproducible():
    r = rotate.random_rotation(8, _generator(), torch.float64)
    assert torch.allclose(r @ r.T, torch.eye(8, dtype=torch.float64), atol=1e-12)
    assert torch.equal(r, rotate.random_rotation(8, _generator(), torch.float64))
    assert not torch.allclose(r, torch.eye(8, dtype=torch.float64))


def test_principal_axes_are_ordered_by_variance():
    torch.manual_seed(0)
    z = torch.randn(500, 5, dtype=torch.float64) * torch.tensor([1.0, 4.0, 0.5, 2.0, 0.1], dtype=torch.float64) + 3.0
    axes = rotate.principal_axes(z)
    assert torch.allclose(axes @ axes.T, torch.eye(5, dtype=torch.float64), atol=1e-10)
    variances = ((z - z.mean(0)) @ axes.T).var(dim=0)
    assert (variances[:-1] >= variances[1:]).all() and axes[0].abs().argmax() == 1  # the widest channel leads


def test_rotation_within_moves_only_its_own_subspace():
    axes = torch.eye(6, dtype=torch.float64)
    inner = rotate.random_rotation(2, _generator(), torch.float64)
    r = rotate.rotation_within(axes[:2], inner)
    assert torch.allclose(r @ r.T, torch.eye(6, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(r[2:, 2:], torch.eye(4, dtype=torch.float64)) and torch.allclose(r[:2, :2], inner)
    assert torch.allclose(r[:2, 2:], torch.zeros(2, 4, dtype=torch.float64))


def test_identity_rotation_is_the_model_and_a_linear_map_would_not_notice_any():
    torch.manual_seed(0)
    z = torch.randn(30, 6, dtype=torch.float64)
    r = rotate.random_rotation(6, _generator(), torch.float64)
    assert torch.allclose(rotate.rotated_activation(z, torch.eye(6, dtype=torch.float64)), F.elu(z))
    assert not torch.allclose(rotate.rotated_activation(z, r), F.elu(z))
    positive = z.abs() + 0.1  # ELU is the identity on positive values, so a rotation that keeps them positive changes nothing
    swap = torch.eye(6, dtype=torch.float64)[[1, 0, 2, 3, 4, 5]]
    assert torch.allclose(rotate.rotated_activation(positive, swap), F.elu(positive))


@pytest.mark.parametrize("residual,layernorm", [(True, True), (False, False)])
@pytest.mark.parametrize("layer", [1, 2, 3])
def test_embeddings_from_agrees_with_embeddings_with(residual, layernorm, layer):
    harness = _harness(residual=residual, layernorm=layernorm)
    z = harness.states.z[layer]
    via_z = embeddings_with(harness.model, harness.graph, harness.states, layer, z, CPU, 30)
    via_h = embeddings_from(harness.model, harness.graph, harness.states, layer, rotate.hidden_after(harness, layer, F.elu(z)), CPU, 30)
    assert torch.allclose(via_z, via_h) and torch.allclose(via_h, harness.states.h[-1])
    with pytest.raises(ValueError, match="layer must be in"):
        embeddings_from(harness.model, harness.graph, harness.states, 0, harness.states.h[0], CPU, 30)


@pytest.mark.parametrize("residual,layernorm", [(True, True), (False, False)])
def test_layer_rotations_leave_the_model_alone_at_identity_and_move_it_otherwise(residual, layernorm):
    harness = _harness(residual=residual, layernorm=layernorm)
    runs = rotate.layer_rotations(harness, 2, _generator(), draws=2, top=3)
    assert runs["identity"]["kl"] == pytest.approx(0.0, abs=1e-12)
    assert runs["mean"]["kl"] > 0 and all(r["kl"] > 0 for r in runs["random"])
    assert len(runs["random"]) == len(runs["within_top"]) == len(runs["within_rest"]) == 2 and len(runs["principal"]) == 1
    assert 0 < runs["top_variance_share"] <= 1
    summary = rotate.summarise(runs)
    assert set(summary) == {"random", "principal", "within_top", "within_rest"}
    assert summary["random"]["share_of_ablation"] == pytest.approx(sum(r["kl"] for r in runs["random"]) / 2 / runs["mean"]["kl"])


def test_without_subspace_flattens_only_the_chosen_directions():
    torch.manual_seed(0)
    z = torch.randn(200, 5, dtype=torch.float64) + 2.0
    axes = rotate.principal_axes(z)
    flattened = rotate.without_subspace(z, axes[:2])
    assert torch.allclose(flattened.mean(0), z.mean(0))
    assert torch.allclose(((flattened - z.mean(0)) @ axes[:2].T), torch.zeros(200, 2, dtype=torch.float64), atol=1e-10)
    assert torch.allclose((flattened - z.mean(0)) @ axes[2:].T, (z - z.mean(0)) @ axes[2:].T)
    assert torch.allclose(rotate.without_subspace(z, axes), z.mean(0).expand_as(z))  # every direction removed is the mean ablation


@pytest.mark.parametrize("residual,layernorm", [(True, True), (False, False)])
def test_layer_removals_split_the_mean_ablation(residual, layernorm):
    harness = _harness(residual=residual, layernorm=layernorm)
    removals = rotate.layer_removals(harness, 2, top=3)
    assert set(removals) == {"remove_top", "remove_rest", "remove_all"}
    ablation = rotate.layer_rotations(harness, 2, _generator(), draws=1, top=3)["mean"]
    assert removals["remove_all"]["kl"] == pytest.approx(ablation["kl"], rel=1e-6)
    assert all(r["kl"] > 0 and "per_relation_mrr" in r and "per_relation_loss" in r for r in removals.values())


def test_main_writes_every_layer(inputs_dir, checkpoint, tmp_path):
    out = tmp_path / "rotation" / "rotation.json"
    rotate.main(["--inputs-dir", str(inputs_dir), "--checkpoint", str(checkpoint), "--output", str(out), "--draws", "1", "--top", "3",
                 "--num-loss-triples", "40", "--num-rank-triples", "10", "--device", "cpu", "--max-block-edges", "200"])
    result = json.loads(out.read_text())
    assert set(result["layers"]) == set(result["summary"]) and len(result["layers"]) >= 1
    first = result["layers"]["1"]
    assert first["identity"]["kl"] == pytest.approx(0.0, abs=1e-6) and first["mean"]["kl"] > 0
    assert set(result["summary"]["1"]) == {"random", "principal", "within_top", "within_rest"}
    assert set(result["removals"]) == set(result["layers"]) and "per_relation_mrr" in result["reference"]
