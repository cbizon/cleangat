"""Explanations as rules: a small language that turns a claim into one number per node.

A label has a sentence and a rule per pole. The rule is a JSON expression
over ``GraphFacts``; evaluating it gives a value at every node, which is what
the replacement test overwrites the unit with.

Expressions
-----------
Values (a number per node):
  {"count": {"dir": "in"|"out"|"any", "edge": NAME|[NAMES]|"*", "neighbour": NEIGHBOUR}}
      neighbours through those edges, in that direction, that match NEIGHBOUR:
      a primary type, a list of them, "*", or any predicate expression
      (e.g. {"descendant_of": "GO:0009986"}), evaluated at the neighbour
  {"degree": {}}                 message edges in the training graph
  {"depth": {}}                  steps below a subclass root; -1 outside the hierarchy
  {"const": NUMBER}
  {"log1p": EXPR}
  {"mul": [EXPR|NUMBER, ...]}    e.g. a predicate times a graded count
  {"add": [EXPR|NUMBER, ...]}
  {"min": [EXPR|NUMBER, ...]}    elementwise; e.g. a count capped so hubs do not swamp it
  {"max": [EXPR|NUMBER, ...]}
Predicates (0 or 1 per node):
  {"type": TYPE|[TYPES]}         primary type
  {"category": NAME}             Biolink category in the node's category set
  {"prefix": PREFIX|[PREFIXES]}  identifier prefix, the node's source vocabulary
  {"descendant_of": CURIE}       at or below that term by subclass_of
  {"within": {"of": CURIE, "hops": K}}
                                 at most K (1 to 3) message edges from that node, any
                                 edge type, either direction. One per pole: any node
                                 can be the anchor, so a second would be a lookup table
  {"name": REGEX}                case-insensitive search in the node's name
  {"ge"|"gt"|"le"|"lt"|"eq": [EXPR, NUMBER]}
  {"and": [PRED, ...]}, {"or": [PRED, ...]}, {"not": PRED}

A label
-------
  {"positive": {"text": ..., "rule": EXPR or [EXPR, ...]} or null,
   "negative": {"text": ..., "rule": EXPR or [EXPR, ...]} or null, ...}

A pole's rule is one expression or a list of up to ``MAX_TERMS``; each gets
its own fitted coefficient, so a label can weight a type flag against a
graded count without inventing constants.

Node type is free. The prediction is one intercept per primary type plus one
coefficient per term, fitted by least squares on the fitting half of the
nodes. A label is therefore judged on what it adds to node type: a label
that only restates type scores exactly the type-only baseline. With at most
``MAX_LEAVES`` atoms per pole, the explanation, not the fit, does the work.

Unknown names (relations, types, categories, terms) are errors, not empty
matches: a misspelt rule would otherwise score as a bad explanation.
"""

import re
from dataclasses import dataclass

import numpy as np

from cleangat.features import GraphFacts

MAX_LEAVES = 8
MAX_TERMS = 3
MAX_HOPS = 3  # the model has three layers, so nothing further can reach a unit
VALUE_OPS = {"count", "degree", "depth", "const", "log1p", "mul", "add", "min", "max"}
PREDICATE_OPS = {"type", "category", "prefix", "descendant_of", "within", "name", "ge", "gt", "le", "lt", "eq", "and", "or", "not"}
COMPARISONS = {"ge": np.greater_equal, "gt": np.greater, "le": np.less_equal, "lt": np.less, "eq": np.equal}


class RuleError(ValueError):
    pass


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def leaves(expr) -> int:
    """Number of atoms in an expression, the measure of its complexity. Numbers are free."""
    if _is_number(expr):
        return 0
    op, arg = _single(expr)
    if op in ("and", "or", "mul", "add", "min", "max"):
        return sum(leaves(e) for e in arg)
    if op in ("not", "log1p"):
        return leaves(arg)
    if op in COMPARISONS:
        return leaves(arg[0])
    if op == "const":
        return 0
    if op == "count" and isinstance(arg, dict) and isinstance(arg.get("neighbour"), dict):
        return 1 + leaves(arg["neighbour"])
    return 1


def anchors(expr) -> int:
    """Number of ``within`` atoms in an expression."""
    if _is_number(expr):
        return 0
    op, arg = _single(expr)
    if op == "within":
        return 1
    if op in ("and", "or", "mul", "add", "min", "max"):
        return sum(anchors(e) for e in arg)
    if op in ("not", "log1p"):
        return anchors(arg)
    if op in COMPARISONS:
        return anchors(arg[0])
    if op == "count" and isinstance(arg, dict) and isinstance(arg.get("neighbour"), dict):
        return anchors(arg["neighbour"])
    return 0


def _within(spec, facts: GraphFacts) -> np.ndarray:
    if not isinstance(spec, dict) or set(spec) != {"of", "hops"}:
        raise RuleError(f"within takes of and hops, got {spec!r}")
    hops = spec["hops"]
    if not isinstance(hops, int) or isinstance(hops, bool) or not 1 <= hops <= MAX_HOPS:
        raise RuleError(f"hops must be 1 to {MAX_HOPS}, got {hops!r}")
    start = np.flatnonzero(facts.nodes.ids == spec["of"])
    if not len(start):
        raise RuleError(f"No node with id {spec['of']!r}")
    reached = np.zeros(facts.nodes.num_nodes, dtype=bool)
    reached[start] = True
    # the message graph holds every training edge in both directions, so one pass is one hop either way
    for _ in range(hops):
        reached[facts.message_dst[reached[facts.graph.src]]] = True
    return reached.astype(np.float64)


def _single(expr) -> tuple[str, object]:
    if not isinstance(expr, dict) or len(expr) != 1:
        raise RuleError(f"An expression is a one-key object such as {{\"type\": \"Gene\"}}, got {expr!r}")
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


def _count(spec: dict, facts: GraphFacts) -> np.ndarray:
    unknown = set(spec) - {"dir", "edge", "neighbour"}
    if unknown:
        raise RuleError(f"count takes dir, edge and neighbour, not {sorted(unknown)}")
    direction = spec.get("dir", "any")
    if direction not in ("in", "out", "any"):
        raise RuleError(f"dir must be in, out or any, got {direction!r}")
    relations = _names(spec.get("edge", "*"), facts.relation_names, "relation")
    relations = list(range(facts.num_relations)) if relations is None else relations
    directions = ("in", "out") if direction == "any" else (direction,)
    message_types = [facts.message_type(facts.relation_names[r], d) for r in relations for d in directions]
    neighbour = spec.get("neighbour", "*")

    if isinstance(neighbour, dict):
        # neighbours satisfying a predicate: count message edges from them directly
        matches = evaluate(neighbour, facts) > 0
        type_ok = np.zeros(facts.graph.num_message_types, dtype=bool)
        type_ok[message_types] = True
        keep = type_ok[facts.graph.edge_type] & matches[facts.graph.src]
        return np.bincount(facts.message_dst[keep], minlength=facts.nodes.num_nodes).astype(np.float64)

    nodes = facts.nodes
    types = _names(neighbour, nodes.type_names, "primary type")
    types = range(len(nodes.type_names)) if types is None else types
    columns = [facts.column(m, t) for m in message_types for t in types]
    return np.asarray(facts.neighbour_counts[:, columns].sum(axis=1), dtype=np.float64).ravel()


def _value(expr, facts: GraphFacts) -> np.ndarray | float:
    return float(expr) if _is_number(expr) else evaluate(expr, facts)


def evaluate(expr, facts: GraphFacts) -> np.ndarray:
    """float64 (N,) values of ``expr`` at every node."""
    op, arg = _single(expr)
    nodes = facts.nodes
    n = nodes.num_nodes
    if op == "count":
        if not isinstance(arg, dict):
            raise RuleError(f"count takes an object, got {arg!r}")
        return _count(arg, facts)
    if op == "degree":
        return facts.degree.astype(np.float64)
    if op == "depth":
        return facts.hierarchy.depth.astype(np.float64)
    if op == "const":
        if not _is_number(arg):
            raise RuleError(f"const takes a number, got {arg!r}")
        return np.full(n, float(arg))
    if op == "log1p":
        inner = evaluate(arg, facts)
        if (inner <= -1).any():
            # depth is -1 outside the hierarchy, so log1p of it is minus infinity and the fit cannot be solved
            raise RuleError("log1p of a value of -1 or less. `depth` is -1 for a node outside the subclass hierarchy: "
                            'cap it first, e.g. {"log1p": {"max": [{"depth": {}}, 0]}}')
        return np.log1p(inner)
    if op in ("min", "max"):
        if not arg:
            raise RuleError(f"{op} needs at least one argument")
        fold = np.minimum if op == "min" else np.maximum
        out = np.broadcast_to(np.asarray(_value(arg[0], facts), dtype=np.float64), (n,)).copy()
        for part in arg[1:]:
            out = fold(out, _value(part, facts))
        return out
    if op in ("mul", "add"):
        out = np.full(n, 1.0 if op == "mul" else 0.0)
        for part in arg:
            out = out * _value(part, facts) if op == "mul" else out + _value(part, facts)
        return out
    if op == "type":
        return np.isin(nodes.primary_type, _names(arg, nodes.type_names, "primary type")).astype(np.float64)
    if op == "category":
        (index,) = _names(arg, nodes.category_names, "category")
        return nodes.categories[:, index].astype(np.float64)
    if op == "prefix":
        wanted = [arg] if isinstance(arg, str) else list(arg)
        missing = sorted(set(wanted) - set(np.unique(nodes.prefixes).tolist()))
        if missing:
            raise RuleError(f"Unknown identifier prefix {missing}")
        return np.isin(nodes.prefixes, wanted).astype(np.float64)
    if op == "descendant_of":
        matches = np.flatnonzero(nodes.ids == arg)
        if not len(matches):
            raise RuleError(f"No node with id {arg!r}")
        return facts.hierarchy.descendants(matches).astype(np.float64)
    if op == "within":
        return _within(arg, facts)
    if op == "name":
        pattern = re.compile(arg, re.IGNORECASE)
        return np.fromiter((pattern.search(name) is not None for name in nodes.names), dtype=bool, count=n).astype(np.float64)
    if op in COMPARISONS:
        if not isinstance(arg, list) or len(arg) != 2 or not _is_number(arg[1]):
            raise RuleError(f"{op} takes [EXPR, NUMBER]; the threshold must be a plain number, got {arg!r}. "
                            "To compare two expressions, subtract one from the other and compare with 0: "
                            '{"gt": [{"add": [A, {"mul": [-1, B]}]}, 0]}')
        inner, threshold = arg
        return COMPARISONS[op](evaluate(inner, facts), float(threshold)).astype(np.float64)
    if op == "and":
        return np.all([evaluate(e, facts) > 0 for e in arg], axis=0).astype(np.float64)
    if op == "or":
        return np.any([evaluate(e, facts) > 0 for e in arg], axis=0).astype(np.float64)
    if op == "not":
        return (evaluate(arg, facts) <= 0).astype(np.float64)
    raise AssertionError(op)  # every operator is handled above


def terms(pole: dict) -> list:
    """A pole's rule as a list of terms, each fitted its own coefficient."""
    rule = pole["rule"]
    return list(rule) if isinstance(rule, list) else [rule]


def check_label(label: dict) -> None:
    """Fail fast on a label that the replacement test could not consume.

    A label with both poles null is allowed: it is the honest record of a
    unit nothing explains, and it scores exactly what node type scores.
    Rejecting it only pushes a labeller to keep a term they do not believe.
    """
    poles = [label.get(p) for p in ("positive", "negative")]
    for name, pole in zip(("positive", "negative"), poles):
        if pole is None:
            continue
        if not isinstance(pole.get("text"), str) or not pole["text"].strip():
            raise RuleError(f"{name} pole has no text")
        parts = terms(pole)
        if not 1 <= len(parts) <= MAX_TERMS:
            raise RuleError(f"{name} rule has {len(parts)} terms; 1 to {MAX_TERMS} are allowed")
        size = sum(leaves(t) for t in parts)
        if size > MAX_LEAVES:
            raise RuleError(f"{name} rule has {size} atoms; the limit is {MAX_LEAVES}")
        if sum(anchors(t) for t in parts) > 1:
            raise RuleError(f"{name} rule names more than one anchor; a pole may use `within` once")


@dataclass
class Prediction:
    values: np.ndarray  # float64 (N,): the label's stand-in for the unit
    coefficients: dict[str, float]  # per term; type intercepts are not listed
    held_out_r2: float
    held_out_correlation: float
    type_only_r2: float  # the same fit with no terms: what node type alone gives


def _r2(values: np.ndarray, z: np.ndarray) -> float:
    residual = z - values
    total = z - z.mean()
    return 1.0 - float(residual @ residual) / float(total @ total)


def type_design(facts: GraphFacts, fit: np.ndarray) -> np.ndarray:
    """A shared intercept plus one indicator per primary type that has fitting nodes.

    A type with no fitting node (only the rarest types can miss the fitting
    half) gets the shared intercept alone.
    """
    types = facts.nodes.primary_type
    present = np.unique(types[fit])
    indicators = (types[:, None] == present[None, :]).astype(np.float64)
    return np.concatenate([np.ones((len(types), 1)), indicators], axis=1)


def predict(label: dict, facts: GraphFacts, z: np.ndarray, fit: np.ndarray) -> Prediction:
    """Fit type intercepts and the label's term coefficients on ``fit``; predict every node.

    ``held_out_r2`` is on the nodes outside ``fit``; ``type_only_r2`` is the
    same with no terms, so ``held_out_r2 - type_only_r2`` is what the label adds.
    """
    check_label(label)
    z = z.astype(np.float64)
    base = type_design(facts, fit)
    columns, names = [], []
    for pole in ("positive", "negative"):
        if label.get(pole):
            for i, term in enumerate(terms(label[pole])):
                columns.append(evaluate(term, facts))
                names.append(f"{pole}[{i}]")
    design = np.concatenate([base, np.stack(columns, axis=1)], axis=1) if columns else base
    held = ~fit

    def fitted(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        coef, *_ = np.linalg.lstsq(matrix[fit], z[fit], rcond=None)
        return matrix @ coef, coef

    values, coef = fitted(design)
    type_values, _ = fitted(base)
    constant = np.allclose(values[held], values[held][0], rtol=0.0, atol=1e-9)
    correlation = 0.0 if constant else float(np.corrcoef(values[held], z[held])[0, 1])
    return Prediction(
        values=values,
        coefficients=dict(zip(names, map(float, coef[base.shape[1]:]))),
        held_out_r2=_r2(values[held], z[held]),
        held_out_correlation=correlation,
        type_only_r2=_r2(type_values[held], z[held]),
    )
