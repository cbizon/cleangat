import json

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from cleangat import distmult_vectors as dv
from cleangat import distmult_vectors_run as dv_run
from cleangat import gat_units, sae
from cleangat.graph_data import load_inputs
from cleangat.units import Unit, load_key
from tests.test_distmult_vectors import checkpoints, lipid_inputs  # noqa: F401  (fixtures)

NODES, CHANNELS = 260, 8


@pytest.fixture(scope="module")
def layer(tmp_path_factory):
    """A layer's values and the final vectors they are part of, as ``cleangat.extract`` lays them out, with two autoencoders of the layer."""
    folder = tmp_path_factory.mktemp("layer")
    rng = np.random.default_rng(0)
    z = (rng.standard_normal((CHANNELS, NODES)) * rng.uniform(0.5, 3, (CHANNELS, 1))).astype(np.float32)
    before = rng.standard_normal((NODES, CHANNELS)).astype(np.float32)
    np.save(folder / "layer_3.npy", z)
    np.save(folder / "final_embeddings.npy", before + F.elu(torch.from_numpy(z).T).numpy())
    np.save(folder / "before.npy", before)
    for steps in ("20", "0"):
        sae.main(["--layer", str(folder / "layer_3.npy"), "--output", str(folder / f"s{steps}.pt"), "--features", "12", "--k", "3", "--steps", steps, "--batch-size", "64"])
    return folder


def blind_arguments(layer, tmp_path, *more):
    return ["blind", "--layer", str(layer / "layer_3.npy"), "--sae", str(layer / "s20.pt"), "--untrained-sae", str(layer / "s0.pt"), "--work-dir", str(tmp_path / "work"),
            "--out-dir", str(tmp_path / "pass" / "blind"), "--key", str(tmp_path / "pass-key" / "key.json"), "--per-kind", "4", "--pilot-per-kind", "2", "--min-active", "1", "--batch-size", "4", *more]


@pytest.fixture
def earlier(checkpoints, tmp_path):
    """A DistMult pass as ``distmult_vectors_run blind`` leaves it, with a score for every unit."""
    first = str(checkpoints[0])
    for steps in ("20", "0"):
        sae.main(["--checkpoint", first, "--output", str(tmp_path / f"d{steps}.pt"), "--features", "12", "--k", "3", "--steps", steps, "--batch-size", "64"])
    dv_run.main(["blind", "--checkpoint", first, "--sae", str(tmp_path / "d20.pt"), "--untrained-sae", str(tmp_path / "d0.pt"), "--work-dir", str(tmp_path / "dwork"), "--out-dir", str(tmp_path / "old" / "blind"),
                 "--per-kind", "3", "--min-active", "1", "--batch-size", "4", "--key", str(tmp_path / "old-key" / "key.json")])
    units = [{"channel": unit.index, "added_r2": 0.01 * unit.index, "precision": {"positive": {"precision_at_top": 0.5}}} for unit in load_key(tmp_path / "old-key" / "key.json").values()]
    (tmp_path / "old-key" / "scores_fit.json").write_text(json.dumps({"units": units}))
    return tmp_path / "old-key"


def test_a_layer_is_scaled_like_distmults_positions_and_an_autoencoder_reads_either(layer, tmp_path):
    x = sae.layer_vectors(layer / "layer_3.npy")
    assert x.shape == (NODES, CHANNELS) and torch.allclose(x.square().mean(dim=0), torch.ones(CHANNELS), atol=1e-5)
    z = torch.from_numpy(np.load(layer / "layer_3.npy")).T
    assert torch.allclose(x * z.square().mean(dim=0).sqrt(), z, atol=1e-5)
    assert sae.load_sae(layer / "s20.pt")[1]["settings"] == {"checkpoint": None, "layer": str(layer / "layer_3.npy"), "train_nodes": None, "rows": NODES}
    with pytest.raises(ValueError, match="one of the two"):
        sae.scaled_vectors(None, None)
    np.save(tmp_path / "flat.npy", np.ones(5, dtype=np.float32))
    with pytest.raises(ValueError, match="not a layer's values"):
        sae.layer_vectors(tmp_path / "flat.npy")
    with pytest.raises(SystemExit):
        sae.main(["--output", str(tmp_path / "s.pt")])


def test_the_first_batches_hold_a_set_number_of_each_group():
    groups = [[Unit(1, -1, "channel", f"m{g}", channel=i) for i in range(10)] for g in range(3)]
    dealt = gat_units.deal(groups, [4, 4, 2], 5, np.random.default_rng(0))
    assert sorted(unit.index for unit in dealt) == list(range(30)) and sorted({unit.batch for unit in dealt}) == list(range(6))
    early = [unit for unit in dealt if unit.batch < 2]
    assert [sum(unit.model == f"m{g}" for unit in early) for g in range(3)] == [4, 4, 2]
    assert {(unit.model, unit.channel) for unit in dealt} == {(f"m{g}", i) for g in range(3) for i in range(10)}
    assert [unit.index for unit in dealt] != sorted(unit.index for unit in dealt)
    with pytest.raises(ValueError, match="wanted first"):
        gat_units.deal(groups, [11, 0, 0], 5, np.random.default_rng(0))


def test_a_blind_store_holds_each_kind_and_the_earlier_units(layer, earlier, tmp_path):
    gat_units.main(blind_arguments(layer, tmp_path, "--recheck", str(earlier), "--recheck-per-kind", "2", "--recheck-pilot-per-kind", "1"))
    saved = json.loads((tmp_path / "pass-key" / "key.json").read_text())
    key = load_key(tmp_path / "pass-key" / "key.json")
    kinds = [(unit.model, unit.kind) for unit in key.values()]
    assert [kinds.count((model, kind)) for model, kind, _, _ in gat_units.LABELLED] == [4, 4, 4, 4] and kinds.count((gat_units.RECHECK, "channel")) == 8 and len(kinds) == 24
    assert saved["pilot_batches"] == 3 and len(saved["rechecks"]) == 8 and [(r["model"], r["kind"]) for r in saved["rechecks"][::2]] == list(gat_units.DISTMULT_KINDS)
    pilot = [unit for unit in key.values() if unit.batch < 3]
    assert len(pilot) == 12 and sum(unit.model == gat_units.RECHECK for unit in pilot) == 4
    store, old = np.load(tmp_path / "pass" / "blind" / "layer_1.npy"), np.load(tmp_path / "old" / "blind" / "layer_1.npy")
    assert store.shape == (24, NODES) and np.allclose(store.mean(axis=1), 0, atol=1e-5) and np.allclose(store.std(axis=1), 1, atol=1e-4)
    for unit in key.values():
        if unit.model == gat_units.RECHECK:
            assert np.allclose(store[unit.index], old[saved["rechecks"][unit.channel]["index"]], atol=1e-4)
    channel = next(unit for unit in key.values() if (unit.model, unit.kind) == (gat_units.GAT, "channel"))
    assert np.corrcoef(store[channel.index], sae.unit_length(sae.layer_vectors(layer / "layer_3.npy"))[0][:, channel.channel])[0, 1] == pytest.approx(1, abs=1e-5)
    with pytest.raises(SystemExit, match="must not be inside"):
        gat_units.main([*blind_arguments(layer, tmp_path)[:-8], "--key", str(tmp_path / "pass" / "blind" / "key.json")])


def test_labels_are_scored_summed_up_and_drawn(layer, earlier, lipid_inputs, tmp_path, monkeypatch):
    monkeypatch.setattr(dv_run, "STRONGEST", 20)
    gat_units.main(blind_arguments(layer, tmp_path, "--recheck", str(earlier), "--recheck-per-kind", "2", "--recheck-pilot-per-kind", "1"))
    key = load_key(tmp_path / "pass-key" / "key.json")
    for unit in key.values():
        folder = tmp_path / "pass" / "labels" / f"batch{unit.batch + 1}"
        folder.mkdir(parents=True, exist_ok=True)
        label = {"layer": 1, "channel": unit.index, "positive": {"text": "well connected", "rule": {"log1p": {"degree": {}}}}, "negative": None, "guess": {"model": "x", "real": unit.index % 2 == 0}}
        (folder / f"L1_C{unit.index:03d}.json").write_text(json.dumps(label))
    argv = ["score", "--inputs-dir", str(lipid_inputs), "--blind-dir", str(tmp_path / "pass" / "blind"), "--labels-dir", str(tmp_path / "pass" / "labels"), "--key-dir", str(tmp_path / "pass-key"), "--passes-dir", str(tmp_path)]
    gat_units.main(argv)
    scores = json.loads((tmp_path / "pass-key" / "scores_fit.json").read_text())["units"]
    summary = json.loads((tmp_path / "pass-key" / "summary.json").read_text())
    assert len(scores) == 24 and summary["labelled"] == 24 and set(json.loads((tmp_path / "pass-key" / "lipids.json").read_text())) == {str(i) for i in range(24)}
    assert list(summary["kinds"]) == ["gat_autoencoder channel against gat_autoencoder random_init", "gat channel against gat rotated"]
    both = summary["kinds"]["gat channel against gat rotated"]["all"]
    assert both["units"] == [4, 4] and len(both["added"]["interval"]) == 2 and 0 <= both["added"]["first_higher"] <= 1 and len(both["well"]) == 2
    assert sum(found["units"] for found in summary["guesses"].values()) == 16
    again = summary["labellers"]
    assert len(again["units"]) == 8 and again["added"]["units"] == 8 and again["precision"]["old_median"] == 0.5 and again["added"]["autoencoder"]["units"] == 4
    by_row = {r["channel"]: r for r in scores}
    for row in again["units"]:
        assert row["added"] == pytest.approx([by_row[row["row"]]["added_r2"], 0.01 * row["index"]])
    gat_units.main(["figure", "--key-dir", str(tmp_path / "pass-key"), "--output", str(tmp_path / "labels.png"), "--labels-page", str(tmp_path / "labels.md")])
    assert (tmp_path / "labels.png").stat().st_size > 0
    listed = (tmp_path / "labels.md").read_text()
    assert "# The 16 blind labels" in listed and listed.count("well connected") == 16 and listed.count("| channel ") == 4 and listed.count("| mixture ") == 4 and listed.count("| direction ") == 8 and "gat-units.md" in listed
    extra = tmp_path / "pass" / "labels" / "batch9"
    extra.mkdir()
    (extra / "L1_C000.json").write_text(json.dumps({"layer": 1, "channel": 0, "positive": None, "negative": None}))
    with pytest.raises(ValueError, match="labelled more than once"):
        gat_units.main(argv)


def test_the_measures_of_two_sets_of_scores():
    assert gat_units.higher([1, 2, 3], [0, 0]) == 1 and gat_units.higher([1, 1], [1]) == 0.5 and gat_units.higher([0, 2], [1]) == 0.5
    found = gat_units.paired_difference(np.array([0.3, 0.2, 0.5, 0.1]), np.array([0.1, 0.1, 0.1, 0.2]), np.random.default_rng(0))
    assert found["median_difference"] == pytest.approx(0.15) and found["new_higher"] == 3 and found["old_higher"] == 1 and found["interval"][0] <= 0.15 <= found["interval"][1]
    assert gat_units.best_precision({"precision": {"positive": {"precision_at_top": 0.2}, "negative": None}}) == 0.2 and gat_units.best_precision({"precision": {}}) == 0


def test_labelled_directions_are_swapped_in_the_layer(layer, lipid_inputs, tmp_path):
    gat_units.main(blind_arguments(layer, tmp_path))
    rel = torch.randn(4, CHANNELS, generator=torch.Generator().manual_seed(0))
    torch.save({"model_config": {"scorer": "distmult", "residual": True}, "model_state": {"rel_emb.weight": rel}}, tmp_path / "gat.pt")
    labels = tmp_path / "pass" / "labels" / "batch1"
    labels.mkdir(parents=True)
    for unit in load_key(tmp_path / "pass-key" / "key.json").values():
        label = {"layer": 1, "channel": unit.index, "positive": {"text": "well connected", "rule": {"log1p": {"degree": {}}}}, "negative": None}
        (labels / f"L1_C{unit.index:03d}.json").write_text(json.dumps(label))
    argv = ["rewrite", "--inputs-dir", str(lipid_inputs), "--checkpoint", str(tmp_path / "gat.pt"), "--layer", str(layer / "layer_3.npy"), "--final", str(layer / "final_embeddings.npy"), "--sae", str(layer / "s20.pt"),
            "--key-dir", str(tmp_path / "pass-key"), "--labels-dir", str(tmp_path / "pass" / "labels"), "--rank-triples", "100", "--output", str(tmp_path / "rewrite.json")]
    gat_units.main(argv)
    found = json.loads((tmp_path / "rewrite.json").read_text())
    assert len(found["directions"]) == 4 and found["of"] == 12 and set(found["swapped"]) == set(dv_run.SWAPS)
    # the layer's own values give the model back, and the autoencoder's rebuild gives what scoring it directly gives
    assert found["layer_as_extracted"]["loss"] == pytest.approx(found["original"]["loss"], rel=1e-4)
    z, before = torch.from_numpy(np.load(layer / "layer_3.npy")).T, torch.from_numpy(np.load(layer / "before.npy"))
    assert torch.allclose(gat_units.before_last_layer(torch.from_numpy(np.load(layer / "final_embeddings.npy")), z), before, atol=1e-5)
    x, length = sae.unit_length(sae.layer_vectors(layer / "layer_3.npy"))
    rebuilt = sae.encode(sae.load_sae(layer / "s20.pt")[0], x)[1] * length * z.square().mean(dim=0).sqrt()
    held_out = dv_run.eval_sets(load_inputs(lipid_inputs), 100)[0]
    assert found["swapped"]["as rebuilt"]["loss"] == pytest.approx(dv.score_vectors(before + F.elu(rebuilt), rel, held_out).loss, rel=1e-3)
    assert found["layer_removed"]["loss"] == pytest.approx(dv.score_vectors(before, rel, held_out).loss, rel=1e-4)
    assert found["swapped"]["label"]["loss"] != found["swapped"]["mean"]["loss"]
    torch.save({"model_config": {"scorer": "mlp", "residual": True}, "model_state": {"rel_emb.weight": rel}}, tmp_path / "mlp.pt")
    with pytest.raises(ValueError, match="not a residual model scored by a product"):
        gat_units.main([a if a != str(tmp_path / "gat.pt") else str(tmp_path / "mlp.pt") for a in argv])


def test_how_much_of_the_layer_each_autoencoder_rebuilds(layer, tmp_path):
    gat_units.main(["rebuilt", "--layer", str(layer / "layer_3.npy"), "--saes", str(layer / "s20.pt"), str(layer / "s0.pt"), "--output", str(tmp_path / "rebuilt.json")])
    found = json.loads((tmp_path / "rebuilt.json").read_text())
    assert set(found) == {"s20", "s0"} and set(found["s20"]["rebuilt"]) == {"sae", "largest channels", "principal, each node's own"}
    assert found["s20"]["rebuilt"]["sae"] > found["s0"]["rebuilt"]["sae"] and 0 < found["s20"]["alive"] <= 12
