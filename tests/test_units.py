import json

import numpy as np
import pytest

from cleangat.units import (
    blend, load_flipped, load_key, main, materialise, plan, principal_weights, rotated_direction, shuffled_within_type, source_values,
)

NODES, CHANNELS, LAYERS = 400, 12, 3


def write_activations(directory, seed, scale=1.0):
    """An activations directory of random values: layer_0 (the input projection) and three layers."""
    directory.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    for layer in range(LAYERS + 1):
        widths = scale * rng.uniform(0.5, 4.0, size=(CHANNELS, 1))
        np.save(directory / f"layer_{layer}.npy", (widths * rng.standard_normal((CHANNELS, NODES)) + 3.0).astype(np.float32))
    return directory


@pytest.fixture
def sources(tmp_path):
    models = {"plain": write_activations(tmp_path / "plain", 0, scale=2.0), "residual": write_activations(tmp_path / "residual", 1)}
    random_init = {"plain": write_activations(tmp_path / "plain_init", 2), "residual": write_activations(tmp_path / "residual_init", 3)}
    return models, random_init


def test_rotated_direction_counts_every_channel_equally():
    rng = np.random.default_rng(0)
    values = rng.standard_normal((6, 5000)) * np.array([[1.0], [1.0], [1.0], [1.0], [1.0], [50.0]])
    z = rotated_direction(values, seed=4)
    assert z.mean() == pytest.approx(0.0, abs=1e-9)
    assert z.std() == pytest.approx(1.0, abs=0.05)  # a unit direction over standardised, nearly uncorrelated channels
    # the wide channel does not own the direction: its correlation is its weight, like any other's
    weights = np.random.default_rng(4).standard_normal(6)
    weights /= np.linalg.norm(weights)
    correlation = [np.corrcoef(z, channel)[0, 1] for channel in values]
    assert np.allclose(correlation, weights, atol=0.05)
    assert np.array_equal(z, rotated_direction(values, seed=4)) and not np.allclose(z, rotated_direction(values, seed=5))


def test_rotated_direction_ignores_a_dead_channel():
    values = np.random.default_rng(0).standard_normal((4, 300))
    values[2] = 7.0
    z = rotated_direction(values, seed=1)
    assert np.isfinite(z).all() and z.std() > 0


def test_plan_draws_every_kind_and_keeps_duplicates_apart(sources):
    models, random_init = sources
    units = plan(models, random_init, per_stratum=4, rotated_per_model=3, random_init_per_model=3,
                 duplicate_fraction=0.25, seed=0, batch_size=8)
    originals = [u for u in units if u.duplicate_of is None]
    copies = [u for u in units if u.duplicate_of is not None]
    assert sum(u.kind == "channel" for u in originals) == 2 * LAYERS * 4
    assert sum(u.kind == "rotated" for u in units) == 6 and sum(u.kind == "random_init" for u in units) == 6
    assert len(copies) == 6 and sum(u.flipped for u in copies) == 3  # half on the same nodes, half on the other half
    assert not any(u.flipped for u in originals)
    by_row = {(u.layer, u.index): u for u in units}
    assert len(by_row) == len(units)
    for layer in range(1, LAYERS + 1):
        rows = sorted(u.index for u in units if u.layer == layer)
        assert rows == list(range(len(rows)))
    for copy in copies:
        original = by_row[(copy.layer, copy.duplicate_of)]
        assert (original.kind, original.model, original.channel) == ("channel", copy.model, copy.channel)
        assert original.batch != copy.batch  # a batch is one agent
    for batch in range(max(u.batch for u in units)):  # every full batch holds both models
        assert {u.model for u in units if u.batch == batch} == {"plain", "residual"}
    assert max(sum(u.batch == b for u in units) for b in {u.batch for u in units}) == 8
    assert units == plan(models, random_init, 4, 3, 3, 0.25, seed=0, batch_size=8)
    assert units != plan(models, random_init, 4, 3, 3, 0.25, seed=1, batch_size=8)


def test_plan_takes_every_channel_without_a_stratum_size(sources):
    models, _ = sources
    units = plan(models, {}, per_stratum=None, rotated_per_model=0, random_init_per_model=0, duplicate_fraction=0.0, seed=0)
    assert len(units) == 2 * LAYERS * CHANNELS
    assert {(u.model, u.layer, u.channel) for u in units} == {(m, k, c) for m in models for k in range(1, LAYERS + 1) for c in range(CHANNELS)}


def test_plan_rejects_a_null_for_a_model_that_is_not_labelled(sources):
    models, random_init = sources
    with pytest.raises(ValueError, match="not being labelled"):
        plan({"plain": models["plain"]}, random_init, 2, 0, 1, 0.0, seed=0)


def test_the_store_is_standardised_and_the_key_restores_each_unit(sources, tmp_path):
    models, random_init = sources
    units = materialise(plan(models, random_init, 4, 3, 3, 0.25, seed=0), models, random_init, tmp_path / "blind")
    flipped = load_flipped(tmp_path / "blind")
    for unit in units:
        row = np.load(tmp_path / "blind" / f"layer_{unit.layer}.npy", mmap_mode="r")[unit.index]
        assert row.mean() == pytest.approx(0.0, abs=1e-5) and row.std() == pytest.approx(1.0, abs=1e-5)
        # nothing of the model's scale survives, and the key puts it back
        assert np.allclose(row * unit.std + unit.mean, source_values(unit, models, random_init), atol=1e-4)
        assert flipped[(unit.layer, unit.index)] == unit.flipped
    copy = next(u for u in units if u.duplicate_of is not None)
    layer = np.load(tmp_path / "blind" / f"layer_{copy.layer}.npy")
    assert np.array_equal(layer[copy.index], layer[copy.duplicate_of])
    batches = json.loads((tmp_path / "blind" / "batches.json").read_text())
    assert sorted(name for batch in batches for name in batch) == sorted(u.name for u in units)
    assert load_flipped(models["plain"]) == {}  # an ordinary activations directory flips nothing


def test_cli_writes_store_and_key_apart(sources, tmp_path, capsys):
    models, random_init = sources
    common = [f"--model=plain={models['plain']}", f"--model=residual={models['residual']}",
              f"--random-init=plain={random_init['plain']}", f"--random-init=residual={random_init['residual']}",
              "--per-stratum=4", "--rotated-per-model=3", "--random-init-per-model=3", "--duplicate-fraction=0.25", "--seed=0"]
    with pytest.raises(SystemExit, match="must not be inside"):
        main(common + [f"--out-dir={tmp_path / 'blind'}", f"--key={tmp_path / 'blind' / 'key.json'}"])
    main(common + [f"--out-dir={tmp_path / 'blind'}", f"--key={tmp_path / 'secret' / 'key.json'}"])
    summary = json.loads(capsys.readouterr().out)
    assert summary == {"units": 42, "channel": 24, "rotated": 6, "random_init": 6, "type_shuffled": 0, "principal": 0,
                       "principal_random_init": 0, "duplicates": 6, "batches": 6}
    key = load_key(tmp_path / "secret" / "key.json")
    assert len(key) == 42 and all(unit.std > 0 for unit in key.values())
    assert not list((tmp_path / "blind").glob("*key*"))
    # the store itself names no model
    public = (tmp_path / "blind" / "batches.json").read_text() + (tmp_path / "blind" / "flipped.json").read_text()
    assert "plain" not in public and "residual" not in public


def test_a_type_shuffled_unit_keeps_each_types_values_and_loses_the_nodes(sources, tmp_path):
    models, _ = sources
    types = np.arange(NODES) % 3
    units = plan(models, {}, per_stratum=2, rotated_per_model=0, random_init_per_model=0, duplicate_fraction=0.0, seed=0,
                 type_shuffled_per_model=3)
    shuffled = [u for u in units if u.kind == "type_shuffled"]
    assert len(shuffled) == 6 and sorted(u.layer for u in shuffled) == [1, 1, 2, 2, 3, 3]
    with pytest.raises(ValueError, match="primary type"):
        source_values(shuffled[0], models, {})
    for unit in shuffled:
        real = np.load(models[unit.model] / f"layer_{unit.layer}.npy")[unit.channel].astype(np.float64)
        z = source_values(unit, models, {}, types)
        for t in range(3):
            assert np.array_equal(np.sort(z[types == t]), np.sort(real[types == t]))  # the same values within each type
        assert abs(np.corrcoef(z, real)[0, 1]) < 0.2  # on other nodes
    done = materialise(units, models, {}, tmp_path / "blind", types)
    assert sum(u.kind == "type_shuffled" for u in done) == 6 and all(u.std > 0 for u in done)
    values = np.arange(12.0)
    assert np.array_equal(shuffled_within_type(values, np.zeros(12, int), 1), shuffled_within_type(values, np.zeros(12, int), 1))


def test_cli_needs_node_types_for_type_shuffled_units(sources, tmp_path):
    models, _ = sources
    with pytest.raises(SystemExit, match="--inputs-dir"):
        main([f"--model=plain={models['plain']}", "--per-stratum=2", "--rotated-per-model=0", "--random-init-per-model=0",
              "--type-shuffled-per-model=3", "--duplicate-fraction=0", "--seed=0",
              f"--out-dir={tmp_path / 'blind'}", f"--key={tmp_path / 'key.json'}"])


def test_principal_directions_recover_what_a_layer_is_doing(tmp_path):
    rng = np.random.default_rng(0)
    sources = rng.standard_normal((2, 5000)) * np.array([[3.0], [1.0]])  # two things, the first much the larger
    values = (rng.standard_normal((10, 2)) @ sources + 0.05 * rng.standard_normal((10, 5000))).astype(np.float32)
    values[7] = 4.0  # a dead channel takes no part
    path = tmp_path / "layer_1.npy"
    np.save(path, values)
    weights = principal_weights(str(path))
    assert weights.shape == (9, 10) and np.allclose(weights[:, 7], 0.0)
    assert np.allclose(weights @ weights.T, np.eye(9), atol=1e-6)  # orthogonal unit directions
    first, second, third = (blend(values, weights[k]) for k in range(3))
    # the two leading directions hold the two things between them, and are uncorrelated; the rest is noise
    assert abs(np.corrcoef(first, second)[0, 1]) < 1e-6
    assert first.var() > second.var() > 20 * third.var()
    for source in sources:
        fitted = np.linalg.lstsq(np.stack([first, second], axis=1), source, rcond=None)[0]
        assert np.corrcoef(np.stack([first, second], axis=1) @ fitted, source)[0, 1] > 0.99
    assert weights[0, np.abs(weights[0]).argmax()] > 0  # the sign convention


def test_plan_adds_principal_directions_without_disturbing_a_seed(sources, tmp_path):
    models, random_init = sources
    before = plan(models, random_init, 4, 3, 3, 0.25, seed=0)
    after = plan(models, random_init, 4, 3, 3, 0.25, seed=0, principal_per_layer=2, principal_random_init_per_layer=1)
    drawn = lambda units: sorted((u.kind, u.model, u.layer, u.channel, u.seed) for u in units if u.duplicate_of is None and not u.kind.startswith("principal"))
    assert drawn(before) == drawn(after)  # the same channels, blends and untrained channels as without them
    trained = [u for u in after if u.kind == "principal"]
    untrained = [u for u in after if u.kind == "principal_random_init"]
    assert sorted((u.model, u.layer, u.channel) for u in trained) == [(m, k, c) for m in sorted(models) for k in (1, 2, 3) for c in (0, 1)]
    assert len(untrained) == 2 * LAYERS and all(u.channel == 0 for u in untrained)
    done = materialise(after, models, random_init, tmp_path / "blind")
    unit = next(u for u in done if u.kind == "principal" and u.channel == 1)
    row = np.load(tmp_path / "blind" / f"layer_{unit.layer}.npy")[unit.index]
    layer_file = models[unit.model] / f"layer_{unit.layer}.npy"
    expected = blend(np.load(layer_file), principal_weights(str(layer_file))[1])
    assert np.allclose(row, (expected - expected.mean()) / expected.std(), atol=1e-4)
    other = next(u for u in done if u.kind == "principal_random_init" and u.model == unit.model and u.layer == unit.layer)
    assert not np.allclose(np.load(tmp_path / "blind" / f"layer_{other.layer}.npy")[other.index], row, atol=1e-2)  # read from the untrained model
