"""Explanations as rules: a small language that turns a claim into one number per node.

A label has a sentence and a rule per pole. The rule is a JSON expression
over ``GraphFacts``; evaluating it gives a value at every node, which is what
the replacement test overwrites the unit with.

Expressions
-----------
Values (a number per node):
  {"count": {"dir": "in"|"out"|"any", "edge": NAME|[NAMES]|"*", "neighbour": TYPE|[TYPES]|"*"}}
      neighbours through those edges, in that direction, of those primary types
  {"degree": {}}                 message edges in the training graph
  {"depth": {}}                  steps below a subclass root; -1 outside the hierarchy
  {"log1p": EXPR}
  {"mul": [EXPR, ...]}           e.g. a predicate times a graded count
  {"add": [EXPR, ...]}
Predicates (0 or 1 per node):
  {"type": TYPE|[TYPES]}         primary type
  {"category": NAME}             Biolink category in the node's category set
  {"descendant_of": CURIE}       at or below that term by subclass_of
  {"name": REGEX}                case-insensitive search in the node's name
  {"ge"|"gt"|"le"|"lt"|"eq": [EXPR, NUMBER]}
  {"and": [PRED, ...]}, {"or": [PRED, ...]}, {"not": PRED}

A label
-------
  {"positive": {"text": ..., "rule": EXPR} or null,
   "negative": {"text": ..., "rule": EXPR} or null, ...}

The prediction for the unit is ``b0 + b_pos * positive + b_neg * negative``,
with the three numbers fitted by least squares on the fitting half of the
nodes. So an explanation supplies the *shape* of the unit and three numbers
set its scale; with at most ``MAX_LEAVES`` atoms per pole, the explanation,
not the fit, has to do the work.

Unknown names (relations, types, categories, terms) are errors, not empty
matches: a misspelt rule would otherwise score as a bad explanation.
"""

import re
from dataclasses import dataclass

import numpy as np

from cleangat.features import GraphFacts

MAX_LEAVES = 8
VALUE_OPS = {"count", "degree", "depth", "log1p", "mul", "add"}
PREDICATE_OPS = {"type", "category", "descendant_of", "name", "ge", "gt", "le", "lt", "eq", "and", "or", "not"}
COMPARISONS = {"ge": np.greater_equal, "gt": np.greater, "le": np.less_equal, "lt": np.less, "eq": np.equal}


class RuleError(ValueError):
    pass


def leaves(expr: dict) -> int:
    """Number of atoms in an expression, the measure of its complexity."""
    op, arg = _single(expr)
    if op in ("and", "or", "mul", "add"):
        return sum(leaves(e) for e in arg)
    if op in ("not", "log1p"):
        return leaves(arg)
    if op in COMPARISONS:
        return leaves(arg[0])
    return 1


def _single(expr: dict) -> tuple[str, object]:
    if not isinstance(expr, dict) or len(expr) != 1:
        raise RuleError(f"An expression is a one-key object, got {expr!r}")
    ((op, arg),) = expr.items()
    if op not in VALUE_OPS | PREDICATE_OPS:
        raise RuleError(f"Unknown operator {op!r}")
    return op, arg


def _names(value, known: list[str], what: str) -> list[int] | None:
    """Indices for a name, a list of names, or ``"*"`` (None: all)."""
    if value == "*":
        return None
    names = [value] if isinstance(value, str) else list(value)
    missing = [n for n in names if n not in known]
    if missing:
        raise RuleError(f"Unknown {what} {missing}")
    return [known.index(n) for n in names]


def evaluate(expr: dict, facts: GraphFacts) -> np.ndarray:
    """float64 (N,) values of ``expr`` at every node."""
    op, arg = _single(expr)
    nodes = facts.nodes
    if op == "count":
        spec = dict(arg)
        unknown = set(spec) - {"dir", "edge", "neighbour"}
        if unknown:
            raise RuleError(f"count takes dir, edge and neighbour, not {sorted(unknown)}")
        direction = spec.get("dir", "any")
        if direction not in ("in", "out", "any"):
            raise RuleError(f"dir must be in, out or any, got {direction!r}")
        relations = _names(spec.get("edge", "*"), facts.relation_names, "relation")
        relations = range(facts.num_relations) if relations is None else relations
        types = _names(spec.get("neighbour", "*"), nodes.type_names, "primary type")
        types = range(len(nodes.type_names)) if types is None else types
        directions = ("in", "out") if direction == "any" else (direction,)
        columns = [
            facts.column(facts.message_type(facts.relation_names[r], d), t)
            for r in relations for d in directions for t in types
        ]
        return np.asarray(facts.neighbour_counts[:, columns].sum(axis=1), dtype=np.float64).ravel()
    if op == "degree":
        return facts.degree.astype(np.float64)
    if op == "depth":
        return facts.hierarchy.depth.astype(np.float64)
    if op == "log1p":
        return np.log1p(evaluate(arg, facts))
    if op == "mul":
        return np.prod([evaluate(e, facts) for e in arg], axis=0)
    if op == "add":
        return np.sum([evaluate(e, facts) for e in arg], axis=0)
    if op == "type":
        return np.isin(nodes.primary_type, _names(arg, nodes.type_names, "primary type")).astype(np.float64)
    if op == "category":
        (index,) = _names(arg, nodes.category_names, "category")
        return nodes.categories[:, index].astype(np.float64)
    if op == "descendant_of":
        matches = np.flatnonzero(nodes.ids == arg)
        if not len(matches):
            raise RuleError(f"No node with id {arg!r}")
        return facts.hierarchy.descendants(matches).astype(np.float64)
    if op == "name":
        pattern = re.compile(arg, re.IGNORECASE)
        return np.fromiter((pattern.search(n) is not None for n in nodes.names), dtype=bool, count=nodes.num_nodes).astype(np.float64)
    if op in COMPARISONS:
        inner, threshold = arg
        return COMPARISONS[op](evaluate(inner, facts), float(threshold)).astype(np.float64)
    if op == "and":
        return np.all([evaluate(e, facts) > 0 for e in arg], axis=0).astype(np.float64)
    if op == "or":
        return np.any([evaluate(e, facts) > 0 for e in arg], axis=0).astype(np.float64)
    if op == "not":
        return (evaluate(arg, facts) <= 0).astype(np.float64)
    raise AssertionError(op)  # every operator is handled above


def check_label(label: dict) -> None:
    """Fail fast on a label that the replacement test could not consume."""
    poles = [label.get(p) for p in ("positive", "negative")]
    if not any(poles):
        raise RuleError("A label needs at least one pole")
    for name, pole in zip(("positive", "negative"), poles):
        if pole is None:
            continue
        if not isinstance(pole.get("text"), str) or not pole["text"].strip():
            raise RuleError(f"{name} pole has no text")
        size = leaves(pole["rule"])
        if size > MAX_LEAVES:
            raise RuleError(f"{name} rule has {size} atoms; the limit is {MAX_LEAVES}")


@dataclass
class Prediction:
    values: np.ndarray  # float64 (N,): the label's stand-in for the unit
    coefficients: dict[str, float]
    held_out_r2: float
    held_out_correlation: float


def predict(label: dict, facts: GraphFacts, z: np.ndarray, fit: np.ndarray) -> Prediction:
    """Fit the label's three numbers on ``fit`` nodes and predict every node.

    ``held_out_r2`` is measured on the nodes outside ``fit``.
    """
    check_label(label)
    columns, names = [np.ones(len(z))], ["intercept"]
    for pole in ("positive", "negative"):
        if label.get(pole):
            columns.append(evaluate(label[pole]["rule"], facts))
            names.append(pole)
    design = np.stack(columns, axis=1)
    coef, *_ = np.linalg.lstsq(design[fit], z[fit].astype(np.float64), rcond=None)
    values = design @ coef
    held = ~fit
    residual = z[held] - values[held]
    total = z[held] - z[held].mean()
    r2 = 1.0 - float(residual @ residual) / float(total @ total)
    # a rule that flags every node or none predicts a constant (up to rounding), which has no correlation
    constant = np.allclose(values[held], values[held][0], rtol=0.0, atol=1e-9)
    correlation = 0.0 if constant else float(np.corrcoef(values[held], z[held])[0, 1])
    return Prediction(values, dict(zip(names, map(float, coef))), r2, correlation)
