import json

import numpy as np
import pytest
import torch

from cleangat import pilot_report
from cleangat.extract import extract
from cleangat.features import build_graph_facts
from cleangat.pilot_report import (
    atoms, examples_markdown, likeness, main, pick_examples, rule_traits, rules_markdown, top_nodes, type_matched, unit_measures,
)
from cleangat.score import main as score_main
from cleangat.units import materialise, plan, write_key
from tests.conftest import write_inputs

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def facts(tmp_path_factory):
    return build_graph_facts(write_inputs(tmp_path_factory.mktemp("report") / "inputs", num_nodes=900, num_edges=9000))


def test_likeness_tells_a_repeated_family_from_a_random_draw(facts):
    rng = np.random.default_rng(0)
    text = rng.standard_normal((900, 16)).astype(np.float32)
    clones = np.arange(100, 160)
    text[clones] = text[100] + 0.01 * rng.standard_normal((60, 16))  # sixty near-copies of one node's text
    alike, varied = likeness(clones, facts, text), likeness(rng.choice(900, 60, replace=False), facts, text)
    assert alike["cosine"] > 0.95 and abs(varied["cosine"]) < 0.2
    # every synthetic node is named "node N", which the family rule reads as one name, so families here follow
    # category sets alone and say nothing; the count only has to be a count
    assert 1.0 <= alike["families"] <= 60.0 and 1.0 <= varied["families"] <= 60.0
    assert alike["largest_source"] == 1.0  # the synthetic graph has one source vocabulary
    same_degree = np.flatnonzero(facts.degree == np.bincount(facts.degree).argmax())[:20]
    assert likeness(same_degree, facts, text)["degree_spread"] < 1e-9 < varied["degree_spread"]


def test_type_matched_keeps_the_type_counts_and_draws_from_the_pool(facts):
    rng = np.random.default_rng(0)
    types = facts.nodes.primary_type
    pool = np.flatnonzero(np.arange(900) % 2 == 0)
    nodes = pool[:90]
    drawn = type_matched(nodes, pool, types, rng)
    assert np.array_equal(np.bincount(types[drawn], minlength=3), np.bincount(types[nodes], minlength=3))
    assert len(set(drawn.tolist())) == 90 and np.isin(drawn, pool).all()
    assert set(drawn.tolist()) != set(nodes.tolist())


def test_top_nodes_are_the_extremes_of_the_pool():
    z = np.array([0.0, 5.0, -3.0, 9.0, 2.0, -8.0])
    pool = np.array([0, 1, 2, 4, 5])  # node 3, the largest, is not in the pool
    assert top_nodes(z, pool, +1, count=2).tolist() == [1, 4]
    assert top_nodes(z, pool, -1, count=2).tolist() == [5, 2]


def test_pick_examples_takes_the_best_and_the_median_of_each_kind():
    records = [{"layer": 1, "channel": 10 * k + i, "kind": kind, "duplicate_of": None, "added_r2": i / 10}
               for k, kind in enumerate(("channel", "rotated", "random_init")) for i in range(5)]
    records.append({"layer": 1, "channel": 99, "kind": "channel", "duplicate_of": 0, "added_r2": 9.0})  # a duplicate is never an example
    assert pick_examples(records) == [(1, 4), (1, 2), (1, 14), (1, 12), (1, 24), (1, 22)]


def test_unit_measures_take_the_better_pole():
    record = {"added_r2": 0.2, "text_probe": {"r2": 0.6},
              "precision": {"positive": {"precision_at_top": 0.1, "lift": 3.0}, "negative": {"precision_at_top": 0.4, "lift": 2.0}}}
    assert unit_measures(record) == {"added_r2": 0.2, "precision": 0.4, "lift": 3.0, "probe_r2": 0.6}
    assert unit_measures({**record, "precision": {}}) | {"precision": 0.0, "lift": 1.0} == unit_measures({**record, "precision": {}})


def test_report_runs_on_a_scored_pilot(tmp_path, monkeypatch):
    """End to end on a small graph: score a blind store for both models, then draw every figure and the examples page."""
    monkeypatch.setattr(pilot_report, "TOP", 12)
    inputs = write_inputs(tmp_path / "inputs", num_nodes=240, num_edges=2400)
    from cleangat.train import TrainConfig, train

    train(TrainConfig(inputs_dir=inputs, output_dir=tmp_path / "run", epochs=1, batch_size=64, hidden=8, heads=2, layers=3,
                      fanouts=[3, 2, 2], eval_every=0, max_block_edges=200, device="cpu"))
    checkpoint = tmp_path / "run" / "checkpoint_epoch_0001.pt"
    acts, untrained = tmp_path / "acts", tmp_path / "untrained"
    extract(inputs, checkpoint, acts, CPU, top_k=5, max_block_edges=200)
    extract(inputs, checkpoint, untrained, CPU, top_k=5, max_block_edges=200, random_init_seed=1)
    models = {"residual_layernorm": acts, "plain": acts}
    pilot, key_dir = tmp_path / "pilot", tmp_path / "key"
    units = materialise(plan(models, {"plain": untrained, "residual_layernorm": untrained}, per_stratum=2, rotated_per_model=2,
                             random_init_per_model=2, duplicate_fraction=0.34, seed=0), models,
                        {"plain": untrained, "residual_layernorm": untrained}, pilot / "blind")
    write_key(key_dir / "key.json", units, {"seed": 0})
    (pilot / "labels").mkdir()
    for unit in units:
        label = {"layer": unit.layer, "channel": unit.index, "verdict": "feature", "negative": None,
                 "positive": {"text": "hubs", "rule": {"log1p": {"degree": {}}}}, "guess": {"model": unit.model, "real": True}}
        (pilot / "labels" / f"L{unit.layer}_C{unit.index:03d}.json").write_text(json.dumps(label))
    for model in models:
        score_main([f"--inputs-dir={inputs}", f"--checkpoint={checkpoint}", f"--activations-dir={pilot / 'blind'}",
                    f"--labels-dir={pilot / 'labels'}", f"--key={key_dir / 'key.json'}", f"--model={model}",
                    f"--output={key_dir / f'scores_{model}.json'}", "--device=cpu"])
    figures = tmp_path / "docs" / "pilot" / "figures"
    main([f"--inputs-dir={inputs}", f"--pilot-dir={pilot}", f"--key-dir={key_dir}", f"--figures-dir={figures}"])

    computed = json.loads((key_dir / "supplement.json").read_text())
    originals = [u for u in units if u.duplicate_of is None]
    assert len(computed["likeness"]) == 2 * len(originals)  # both poles of every unit, duplicates left out
    assert len(computed["duplicates"]) == sum(u.duplicate_of is not None for u in units)
    # the same rule fitted to the same unit on the same half is the same prediction
    assert all(pair["correlation"] == pytest.approx(1.0) for pair in computed["duplicates"] if pair["arm"] == "same half")
    assert {item["kind"] for item in computed["examples"]} == {"channel", "rotated", "random_init"}
    for name in ("real-against-fake", "duplicates", "text-reference", "replacement-shuffle", "strongest-against-random"):
        assert (figures / f"{name}.png").stat().st_size > 10_000
    page = (figures.parent / "examples.md").read_text()
    assert page == examples_markdown(computed["examples"]) and page.count("## Unit ") == len(computed["examples"])
    assert all(f"figures/example-{item['layer']}-{item['index']}.png" in page for item in computed["examples"])
    assert "| Node | Type | Value | Type alone | Label |" in page
    rules = (figures.parent / "rule-kinds.md").read_text()
    # every unit here carries the same one-term rule, log degree: connectedness and no named biology
    assert rules.count("| yes | no | degree |") == len(originals) and "| counts only |" in rules
    assert "Added R²: this pole" in rules and "By pole (the label's fit minus" in page


@pytest.mark.parametrize("rule,counts,biology,names_by,found", [
    ({"type": "Gene"}, False, False, [], ["type"]),
    ({"log1p": {"degree": {}}}, True, False, [], ["degree"]),
    ({"mul": [{"type": "SmallMolecule"}, {"log1p": {"count": {"dir": "in", "edge": "treats", "neighbour": "Gene"}}}]}, True, False, [], ["count", "type"]),
    ({"descendant_of": "GO:1"}, False, True, ["ontology term"], ["descendant_of"]),
    # a named thing counts as biology whether it is the node or its neighbour
    ({"count": {"neighbour": {"or": [{"descendant_of": "GO:1"}, {"name": "^JAK"}]}}}, True, True, ["name pattern", "ontology term"], ["count", "descendant_of", "name"]),
    ([{"and": [{"prefix": "SMPDB"}, {"le": [{"degree": {}}, 40]}]}, {"within": {"of": "N:1", "hops": 1}}], True, True, ["anchor node"],
     ["degree", "prefix", "within"]),
    ({"min": [{"depth": {}}, 3]}, False, False, [], ["depth"]),
])
def test_rule_traits_are_read_off_the_rule(rule, counts, biology, names_by, found):
    traits = rule_traits(rule)
    assert (traits["counts"], traits["biology"], traits["names_by"], traits["atoms"]) == (counts, biology, names_by, found)


def test_atoms_ignore_wrappers_and_numbers():
    assert atoms({"add": [{"const": 2}, 3, {"not": {"category": "Cat1"}}]}) == ["category"]
    assert atoms(5) == []


def test_rules_page_counts_poles_by_what_they_use():
    row = {"unit": "1:0", "model": "plain", "pole": "positive", "text": "a | b", "added_r2": 0.1, "pole_added_r2": 0.07, "precision": 0.5,
           "lift": 10.0, "terms": 1}
    rows = [{**row, "kind": "channel", "counts": True, "biology": False, "names_by": [], "atoms": ["count"]},
            {**row, "kind": "channel", "counts": True, "biology": True, "names_by": ["name pattern"], "atoms": ["count", "name"], "precision": 0.3},
            {**row, "kind": "rotated", "counts": False, "biology": True, "names_by": ["ontology term"], "atoms": ["descendant_of"]}]
    page = rules_markdown(rows)
    assert "| counts only | 1 (50%, ×10) | – | – |" in page
    assert "| biology only | – | 1 (50%, ×10) | – |" in page
    assert "| Counts and no biology | 1 of 2 (50%) | 0 of 1 (0%) | – |" in page
    assert "a / b" in page and "a | b" not in page  # a bar in the text would break the table


def _principal_record(kind, model, rank, added):
    return {"kind": kind, "model": model, "source_channel": rank, "type_only_r2": 0.2, "added_r2": added,
            "text_probe": {"added_to_label": 0.1}}


def test_principal_rows_keep_only_directions_and_count_rank_from_one():
    records = [_principal_record("principal", "plain", 0, 0.3), _principal_record("principal_random_init", "plain", 3, 0.2),
               _principal_record("channel", "plain", 7, 0.1)]
    rows = pilot_report.principal_rows(records)
    assert [(r["trained"], r["rank"], r["added_r2"]) for r in rows] == [(True, 1, 0.3), (False, 4, 0.2)]
    assert rows[0]["text_after_label"] == 0.1


def test_principal_figure_is_written_from_the_command_line(tmp_path):
    records = [_principal_record(kind, model, rank, 0.05 * rank)
               for model in ("plain", "residual_layernorm") for kind in ("principal", "principal_random_init", "channel", "rotated")
               for rank in range(4)]
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps({"units": records}))
    pilot_report.main(["--principal", str(scores), "--figures-dir", str(tmp_path / "figures")])
    assert (tmp_path / "figures" / "principal-by-rank.png").stat().st_size > 10_000


def test_principal_page_lists_each_direction_by_model_layer_and_rank():
    def record(kind, layer, row, rank, judged):
        return {"kind": kind, "model": "plain", "layer": layer, "channel": row, "source_channel": rank, "verdict": "feature",
                "type_only_r2": 0.4, "added_r2": 0.25, "text_probe": {"added_to_label": 0.1},
                "precision": {"positive": {"precision_at_top": 0.5, "judged_on": judged}}}

    records = [record("principal", 1, 7, 1, 10), record("principal", 1, 3, 0, 0), record("principal_random_init", 1, 5, 0, 10),
               record("channel", 1, 9, 4, 10)]
    labels = {(1, row): {"summary": f"summary of row {row} | with a bar", "pole_verdicts": {"positive": "block"},
                         "positive": {"text": f"high end\nof row {row}"}, "negative": None} for row in (3, 5, 7, 9)}
    page = pilot_report.principal_markdown(labels, records)
    assert "## Plain model, trained, layer 1" in page and "## Plain model, untrained, layer 1" in page
    assert "residual" not in page.split("## ", 1)[1]  # a model with no directions gets no section
    assert page.index("summary of row 3") < page.index("summary of row 7")  # rank order, not row order
    assert "row 9" not in page  # a channel is not a direction
    assert "| 2 | summary of row 7 \\| with a bar | feature | 0.40 | +0.25 | +0.10 | 50% / – |" in page
    assert "| 1 | summary of row 3 \\| with a bar | feature | 0.40 | +0.25 | +0.10 | – / – |" in page  # not judged is a dash
    assert "  - High end (block): high end of row 7" in page and "  - Low end: no rule" in page
