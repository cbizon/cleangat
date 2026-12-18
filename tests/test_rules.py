import numpy as np
import pytest

from cleangat.features import build_graph_facts
from cleangat.rules import MAX_LEAVES, RuleError, check_label, evaluate, leaves, predict


@pytest.fixture
def facts(inputs_dir):
    return build_graph_facts(inputs_dir)


def test_count_sums_its_columns(facts):
    disease = facts.nodes.type_id("Disease")
    one = evaluate({"count": {"dir": "out", "edge": "treats", "neighbour": "Disease"}}, facts)
    column = facts.column(facts.message_type("treats", "out"), disease)
    assert (one == facts.neighbour_counts[:, column].toarray().ravel()).all()
    both = evaluate({"count": {"dir": "any", "edge": ["treats"], "neighbour": "*"}}, facts)
    by_hand = sum(
        evaluate({"count": {"dir": d, "edge": "treats", "neighbour": t}}, facts) for d in ("in", "out") for t in facts.nodes.type_names
    )
    assert (both == by_hand).all()
    everything = evaluate({"count": {}}, facts)
    assert (everything == facts.degree).all()


def test_predicates_and_values(facts):
    nodes = facts.nodes
    gene = evaluate({"type": "Gene"}, facts)
    assert (gene == (nodes.primary_type == nodes.type_id("Gene"))).all()
    assert (evaluate({"category": "Cat2"}, facts) == nodes.categories[:, 2]).all()
    assert evaluate({"name": "^node 1$"}, facts).sum() == 1
    assert (evaluate({"degree": {}}, facts) == facts.degree).all()
    assert (evaluate({"depth": {}}, facts) == facts.hierarchy.depth).all()
    assert np.allclose(evaluate({"log1p": {"degree": {}}}, facts), np.log1p(facts.degree))
    assert (evaluate({"not": {"type": "Gene"}}, facts) == 1 - gene).all()
    disease = evaluate({"type": "Disease"}, facts)
    assert (evaluate({"or": [{"type": "Gene"}, {"type": "Disease"}]}, facts) == gene + disease).all()
    assert evaluate({"and": [{"type": "Gene"}, {"type": "Disease"}]}, facts).sum() == 0
    assert (evaluate({"mul": [{"type": "Gene"}, {"degree": {}}]}, facts) == gene * facts.degree).all()
    assert (evaluate({"add": [{"type": "Gene"}, {"type": "Disease"}]}, facts) == gene + disease).all()
    assert (evaluate({"ge": [{"degree": {}}, 20]}, facts) == (facts.degree >= 20)).all()
    assert (evaluate({"lt": [{"degree": {}}, 20]}, facts) == (facts.degree < 20)).all()


def test_descendant_of_uses_the_hierarchy(facts):
    with_children = np.flatnonzero(np.diff(facts.hierarchy.child_ptr) > 0)
    root = int(with_children[0])
    got = evaluate({"descendant_of": facts.nodes.ids[root]}, facts)
    assert (got > 0).tolist() == facts.hierarchy.descendants(np.array([root])).tolist()


@pytest.mark.parametrize(
    "expr,message",
    [
        ({"type": "Planet"}, "Unknown primary type"),
        ({"count": {"edge": "dances_with"}}, "Unknown relation"),
        ({"count": {"dir": "up"}}, "dir must be"),
        ({"count": {"towards": "x"}}, "count takes"),
        ({"category": "Nope"}, "Unknown category"),
        ({"descendant_of": "X:0"}, "No node"),
        ({"frobnicate": 1}, "Unknown operator"),
        ({"type": "Gene", "degree": {}}, "one-key"),
    ],
)
def test_mistakes_are_errors(facts, expr, message):
    with pytest.raises(RuleError, match=message):
        evaluate(expr, facts)


def test_leaves_counts_atoms():
    expr = {"and": [{"type": "Gene"}, {"ge": [{"log1p": {"degree": {}}}, 2]}, {"not": {"name": "x"}}]}
    assert leaves(expr) == 3
    assert leaves({"mul": [{"type": "Gene"}, {"add": [{"degree": {}}, {"depth": {}}]}]}) == 3


def test_check_label():
    good = {"positive": {"text": "genes", "rule": {"type": "Gene"}}, "negative": None}
    check_label(good)
    with pytest.raises(RuleError, match="at least one pole"):
        check_label({"positive": None, "negative": None})
    with pytest.raises(RuleError, match="no text"):
        check_label({"positive": {"text": " ", "rule": {"type": "Gene"}}})
    big = {"or": [{"type": "Gene"}] * (MAX_LEAVES + 1)}
    with pytest.raises(RuleError, match="atoms"):
        check_label({"positive": {"text": "many", "rule": big}})


def test_predict_recovers_a_unit_made_from_its_rule(facts):
    gene = evaluate({"type": "Gene"}, facts)
    degree = np.log1p(facts.degree)
    z = 0.5 + 2.0 * gene - 1.5 * degree
    fit = np.arange(len(z)) % 2 == 0
    label = {
        "positive": {"text": "genes", "rule": {"type": "Gene"}},
        "negative": {"text": "hubs", "rule": {"log1p": {"degree": {}}}},
    }
    p = predict(label, facts, z, fit)
    assert p.coefficients == pytest.approx({"intercept": 0.5, "positive": 2.0, "negative": -1.5})
    assert p.held_out_r2 == pytest.approx(1.0) and p.held_out_correlation == pytest.approx(1.0)
    assert np.allclose(p.values, z)


def test_predict_with_a_constant_rule_has_no_correlation(facts):
    z = np.random.default_rng(0).standard_normal(facts.nodes.num_nodes)
    label = {"positive": {"text": "everything", "rule": {"ge": [{"degree": {}}, -1]}}}
    p = predict(label, facts, z, np.arange(len(z)) % 2 == 0)
    assert p.held_out_correlation == 0.0 and p.held_out_r2 <= 0.0
