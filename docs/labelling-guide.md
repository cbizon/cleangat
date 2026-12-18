# Labelling guide

Instructions for whoever labels units, person or agent. A label is a claim
about what one unit of the GAT computes, written so it can be tested.
Background: [results.md](results.md) for the model, and
[replacement-first-look.md](replacement-first-look.md) for how labels will be
scored.

## What you are labelling

A **unit** is one channel at one layer: a number `z` at each of the 316,952
nodes of the graph. Each layer combines a node's neighbours' values from the
layer before, so layer 1 sees a node's direct neighbours, layer 2 their
neighbours, and layer 3 three steps out. A unit has a **positive pole**
(nodes where `z` is high) and a **negative pole** (where it is low), and they
can mean different things.

Two models are labelled: `residual_layernorm` and `plain`. Channel numbers do
not correspond between them.

## What a label is

A label has, for each pole you can explain:

- **text**: one or two plain sentences saying what the pole responds to,
  written for a biologist, not a list of node names.
- **rule**: the same claim as an expression the computer can evaluate at
  every node (the language is below).

The rule is what gets tested. The replacement test overwrites the unit with
`b0 + b_pos * positive_rule + b_neg * negative_rule` (three numbers fitted by
least squares) and checks how much of the model's behaviour survives. The
text must say what the rule says: no more, no less.

A rule may give 0/1 (a yes-or-no description) or a graded number (such as a
neighbour count). **Prefer graded rules when the unit is graded.** The
replacement test showed that units carry much of their function below the
extremes, so a rule that only describes the top 200 nodes will lose to one
that also gets the slope right.

## What you can use

Read the unit's dossier (`dossiers/L{layer}_C{channel}.md`). It gives:

- the distribution of the unit's values;
- **type-only R²**: how much of the unit node type alone explains. This is
  the bar. A label that claims more than node type should do better than this;
- each pole's strongest nodes, grouped into **families** of near-duplicates,
  with family sizes. A pole whose top 200 is one or two families is owned by a
  redundant block of near-identical nodes; say so;
- each pole's type mix, and neighbour patterns over-represented at the pole;
- the graph features the unit correlates with most;
- random nodes from across the distribution, not only the extremes.

Then test candidate labels with the check tool:

```bash
uv run label-tool check --run RUN \
  --activations-dir data/activations/RUN/checkpoint_epoch_EPOCH \
  --unit LAYER:CHANNEL --label path/to/label.json
```

It reports `fit_r2`, the fitted coefficients, and for each pole: what share of
the top 200 the rule covers, how many nodes it flags, and examples of strong
nodes it **missed** and flagged nodes where the unit is actually low (**false
alarms**). Use the misses and false alarms to revise. Its numbers come from
half of the nodes; labels are scored on the other half, so improving `fit_r2`
by piling on special cases will not carry over. Five or six revisions per
unit is plenty.

## The rule language

Values, one number per node:

| expression | meaning |
|---|---|
| `{"count": {"dir": "out", "edge": "treats", "neighbour": "Disease"}}` | number of neighbours the node reaches through that edge type, in that direction, of that primary type |
| `{"degree": {}}` | number of message edges in the training graph |
| `{"depth": {}}` | steps below a root of the subclass hierarchy; −1 if the node is not in it |
| `{"log1p": EXPR}` | log(1 + value); use it for counts and degree |
| `{"mul": [EXPR, ...]}`, `{"add": [EXPR, ...]}` | products and sums, e.g. a type predicate times a graded count |

Predicates, 0 or 1 per node:

| expression | meaning |
|---|---|
| `{"type": "Gene"}` or `{"type": ["Gene", "Protein"]}` | primary type |
| `{"category": "ChemicalEntity"}` | Biolink category in the node's category set (without the `biolink:` prefix) |
| `{"descendant_of": "GO:0008150"}` | at or below that node by subclass_of |
| `{"name": "regex"}` | case-insensitive search in the node's name |
| `{"ge": [EXPR, 3]}`, also `gt`, `le`, `lt`, `eq` | comparisons |
| `{"and": [...]}`, `{"or": [...]}`, `{"not": PRED}` | logic |

In `count`, `dir` is from the node's point of view: `out` when the node is
the subject (`node -treats-> Disease`), `in` when it is the object, `any` for
both. `edge` and `neighbour` take one name, a list, or `"*"` for all. Edge
names are as in `data/gat_inputs_mf1_subclass_reduced/edge_types.json`;
types are the primary types in the dossiers.

At most 8 atoms per pole. Unknown names are errors, not empty matches.

Use `name` only when a pole really is about a naming pattern, typically a
redundant block (lipid-species pathways). Long lists of names are not an
explanation.

## The label file

Write one JSON file per unit, `labels/L{layer}_C{channel}.json`:

```json
{
  "run": "residual_layernorm",
  "layer": 3,
  "channel": 26,
  "positive": {"text": "...", "rule": {...}},
  "negative": {"text": "...", "rule": {...}},
  "summary": "One sentence on the unit as a whole.",
  "verdict": "feature",
  "confidence": "medium",
  "evidence": "What supports the label, and what it does not explain. Quote the check numbers.",
  "fit_r2": 0.0
}
```

A pole you cannot explain is `null`, with the reason in `evidence`.

**verdict**, for the unit as a whole:

- `feature`: a graph pattern beyond node type (neighbour structure, hierarchy
  position, a combination), and the rule beats type-only R².
- `type`: essentially node type; the best rule does not beat type-only R²
  by much.
- `block`: a pole is owned by a redundant family of near-identical nodes.
- `mixed`: a pole covers several unrelated things no single rule captures.
- `unclear`: nothing you tried explains it.

**confidence**: `high` when the rule covers most of the pole, has few false
alarms, and you could predict new nodes from the text alone; `low` when it is
a partial account.

Be honest about failure. An `unclear` with a careful note is worth more than
a confident label that will fail the replacement test.
