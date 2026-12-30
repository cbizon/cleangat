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
    with pytest.raises(RuleError, match="no text"):
        check_label({"positive": {"text": " ", "rule": {"type": "Gene"}}})
    big = {"or": [{"type": "Gene"}] * (MAX_LEAVES + 1)}
    with pytest.raises(RuleError, match="atoms"):
        check_label({"positive": {"text": "many", "rule": big}})


def test_count_by_neighbour_predicate_matches_a_direct_count(facts, inputs_dir):
    from cleangat.graph_data import load_inputs

    train = load_inputs(inputs_dir).triples["train"]
    hubs = facts.degree >= np.median(facts.degree)
    got = evaluate({"count": {"dir": "out", "edge": "treats", "neighbour": {"ge": [{"degree": {}}, float(np.median(facts.degree))]}}}, facts)
    treats = facts.relation_names.index("treats")
    expected = np.zeros(facts.nodes.num_nodes)
    for s, r, d in zip(train.src, train.rel, train.dst):
        if r == treats and hubs[d]:
            expected[s] += 1
    assert (got == expected).all()
    # a predicate that is only a type agrees with the type form
    by_type = evaluate({"count": {"dir": "any", "edge": "*", "neighbour": "Gene"}}, facts)
    by_predicate = evaluate({"count": {"dir": "any", "edge": "*", "neighbour": {"type": "Gene"}}}, facts)
    assert (by_type == by_predicate).all()


def test_prefix_const_and_numbers(facts):
    assert evaluate({"prefix": "N"}, facts).all()
    with pytest.raises(RuleError, match="prefix"):
        evaluate({"prefix": "GO"}, facts)
    assert (evaluate({"const": 2.5}, facts) == 2.5).all()
    with pytest.raises(RuleError, match="const"):
        evaluate({"const": "x"}, facts)
    gene = evaluate({"type": "Gene"}, facts)
    assert (evaluate({"mul": [0.5, {"type": "Gene"}]}, facts) == 0.5 * gene).all()
    assert (evaluate({"add": [1, {"type": "Gene"}]}, facts) == 1 + gene).all()
    assert leaves({"mul": [0.5, {"type": "Gene"}]}) == 1 and leaves({"const": 3}) == 0
    assert leaves({"count": {"neighbour": {"and": [{"type": "Gene"}, {"name": "x"}]}}}) == 3


def test_terms_are_limited():
    pole = {"text": "t", "rule": [{"type": "Gene"}] * 4}
    with pytest.raises(RuleError, match="terms"):
        check_label({"positive": pole})
    check_label({"positive": {"text": "t", "rule": [{"type": "Gene"}, {"degree": {}}]}})


def test_predict_gets_type_for_free_and_fits_each_term(facts):
    nodes = facts.nodes
    degree = np.log1p(facts.degree)
    depth = facts.hierarchy.depth.astype(np.float64)
    type_effect = np.array([1.0, -2.0, 0.5])[nodes.primary_type]
    z = type_effect + 2.0 * degree - 1.5 * depth
    fit = np.arange(len(z)) % 2 == 0
    label = {
        "positive": {"text": "hubs", "rule": [{"log1p": {"degree": {}}}]},
        "negative": {"text": "deep terms", "rule": {"depth": {}}},
    }
    p = predict(label, facts, z, fit)
    assert p.coefficients == pytest.approx({"positive[0]": 2.0, "negative[0]": -1.5})
    assert p.held_out_r2 == pytest.approx(1.0) and p.held_out_correlation == pytest.approx(1.0)
    assert p.type_only_r2 < 1.0
    # a label that only restates type adds nothing
    type_label = {"positive": {"text": "genes", "rule": {"type": "Gene"}}}
    restated = predict(type_label, facts, z, fit)
    assert restated.held_out_r2 == pytest.approx(restated.type_only_r2)


def test_predict_with_a_constant_rule_has_no_correlation(facts):
    z = np.full(facts.nodes.num_nodes, 3.0) + 1e-12 * np.arange(facts.nodes.num_nodes)
    label = {"positive": {"text": "everything", "rule": {"const": 1}}}
    p = predict(label, facts, z, np.arange(len(z)) % 2 == 0)
    assert p.held_out_correlation == 0.0


def test_min_and_max_cap_values(facts):
    degree = facts.degree.astype(np.float64)
    assert (evaluate({"min": [{"degree": {}}, 5]}, facts) == np.minimum(degree, 5)).all()
    assert (evaluate({"max": [{"degree": {}}, 5]}, facts) == np.maximum(degree, 5)).all()
    assert (evaluate({"min": [3]}, facts) == 3).all()
    assert leaves({"min": [{"degree": {}}, 5]}) == 1
    with pytest.raises(RuleError, match="at least one"):
        evaluate({"min": []}, facts)


def test_a_label_may_explain_neither_pole(facts):
    """A unit nothing explains is recorded as such, and scores what node type scores."""
    z = np.random.default_rng(0).standard_normal(facts.nodes.num_nodes)
    fit = np.arange(len(z)) % 2 == 0
    empty = {"positive": None, "negative": None, "verdict": "unclear"}
    check_label(empty)
    p = predict(empty, facts, z, fit)
    assert p.coefficients == {}
    assert p.held_out_r2 == pytest.approx(p.type_only_r2)


def test_within_reaches_the_anchor_and_its_neighbourhood(facts):
    anchor = int(np.argmax(facts.degree))
    one = evaluate({"within": {"of": facts.nodes.ids[anchor], "hops": 1}}, facts) > 0
    neighbours = np.zeros(facts.nodes.num_nodes, dtype=bool)
    neighbours[anchor] = True
    neighbours[facts.message_dst[facts.graph.src == anchor]] = True
    assert one.tolist() == neighbours.tolist()
    two = evaluate({"within": {"of": facts.nodes.ids[anchor], "hops": 2}}, facts) > 0
    assert (two | ~one).all() and two.sum() > one.sum()  # two hops contain one hop, and go further


@pytest.mark.parametrize("spec,message", [
    ({"of": "X:0", "hops": 1}, "No node"),
    ({"of": "N:0", "hops": 0}, "hops must be"),
    ({"of": "N:0", "hops": 4}, "hops must be"),
    ({"of": "N:0"}, "takes of and hops"),
])
def test_within_rejects_what_it_cannot_evaluate(facts, spec, message):
    with pytest.raises(RuleError, match=message):
        evaluate({"within": spec}, facts)


def test_a_pole_may_name_one_anchor():
    near = {"within": {"of": "N:0", "hops": 1}}
    check_label({"positive": {"text": "near N:0", "rule": [near, {"degree": {}}]}, "negative": None})
    nested = {"count": {"neighbour": {"within": {"of": "N:1", "hops": 2}}}}
    with pytest.raises(RuleError, match="more than one anchor"):
        check_label({"positive": {"text": "two anchors", "rule": [near, nested]}, "negative": None})


def test_log1p_rejects_depth_outside_the_hierarchy(facts):
    assert (facts.hierarchy.depth == -1).any()  # the case that used to crash the fit with "SVD did not converge"
    with pytest.raises(RuleError, match="log1p of a value of -1 or less"):
        evaluate({"mul": [{"type": "Gene"}, {"log1p": {"depth": {}}}]}, facts)
    capped = evaluate({"log1p": {"max": [{"depth": {}}, 0]}}, facts)
    assert np.isfinite(capped).all() and (capped >= 0).all()


def test_comparison_rejects_an_expression_threshold(facts):
    # Used to crash with a raw TypeError, which also printed source lines to a blind labeller.
    with pytest.raises(RuleError, match="threshold must be a plain number"):
        evaluate({"ge": [{"degree": {}}, {"count": {"dir": "out", "edge": "*", "neighbour": "*"}}]}, facts)
    with pytest.raises(RuleError, match="takes \\[EXPR, NUMBER\\]"):
        evaluate({"ge": [{"degree": {}}]}, facts)
    difference = {"add": [{"degree": {}}, {"mul": [-1, {"count": {"dir": "out", "edge": "*", "neighbour": "*"}}]}]}
    assert set(np.unique(evaluate({"ge": [difference, 0]}, facts))) <= {0.0, 1.0}
