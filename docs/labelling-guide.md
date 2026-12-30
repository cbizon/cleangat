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

Two models are labelled: `residual_layernorm` and `plain`. You are not told
which one a unit comes from. Units are handed out from a **blind store**, in
which each is known only by its layer and a row number (`2:17`), written
where a channel number would be. The row number means nothing: rows are
shuffled.

Some of the units you are given are not channels of a trained model at all.
They are controls, there so that the labels of real channels have something
to be read against, and they look the same on the page. Label every unit as
carefully as any other and say what you find. A unit that nothing explains
is a correct answer, for a control and for a real channel alike.

Every value of `z` you are shown is **standardised**: 0 is the unit's mean
and 1 is one standard deviation. Nothing you write depends on the scale,
because each rule term gets a fitted coefficient.

## What a label is

A label has, for each pole you can explain:

- **text**: one or two plain sentences saying what the pole responds to,
  written for a biologist, not a list of node names.
- **rule**: the same claim as an expression the computer can evaluate at
  every node (the language is below).

The rule is what gets tested. The replacement test overwrites the unit with

> one intercept per primary type + one fitted coefficient per rule term

and checks how much of the model's behaviour survives. **Node type is free**:
every label gets the per-type means without asking, so a label is judged on
what it adds to node type. A label that only restates type ("high on genes")
scores exactly the type-only baseline and adds nothing. A pole's rule may be
one expression or a list of up to 3 terms, each with its own fitted
coefficient, so you never need to invent weights. The text must say what the
rule says: no more, no less.

A rule may give 0/1 (a yes-or-no description) or a graded number (such as a
neighbour count). **Prefer graded rules when the unit is graded.** The
replacement test showed that units carry much of their function below the
extremes, so a rule that only describes the top 200 nodes will lose to one
that also gets the slope right.

## What you can use

Read the unit's dossier (`data/labels/PASS/dossiers/L{layer}_C{row:03d}.md`,
row zero-padded: `L1_C035.md`; PASS is the pass you were given, such as
`pilot`). A missing one can be written with
`uv run label-tool write --run PASS --activations-dir data/labels/PASS/blind --out-dir data/labels/PASS/dossiers --units LAYER:ROW`.
It gives:

- the distribution of the unit's values;
- **type-only R²**: how much of the unit node type alone explains. Your
  label starts from here and is judged on what it adds;
- **every one of each pole's 200 strongest nodes**, with its name, type,
  degree, hierarchy depth, id and its full description — the same text
  SapBERT embedded to make the model's input. They are grouped into
  **families** of near-duplicates, largest family first, so what the pole is
  mostly made of comes first. Nothing is sampled or omitted;
- the **words shared** across those 200 names, and the **source
  vocabularies** they come from. Read these before trusting the family
  count: a series whose members are named by their differing parts (lipid
  species, HPO digit phenotypes) splits into one family per member, so a
  pole that is one series can still report 150 families;
- each pole's type mix (the eight commonest types only);
- the graph features the unit correlates with most, over all nodes and
  **within each of the commonest types** (these can disagree: in one pilot
  unit, degree ran opposite ways in genes and small molecules);
- the unit's **mean by type and source vocabulary** (identifier prefix), which
  shows when one source (say SMPDB pathways) sits apart from the rest;
- random nodes from across the distribution, not only the extremes.

Then test candidate labels with the check tool:

```bash
uv run label-tool check --run PASS \
  --activations-dir data/labels/PASS/blind \
  --unit LAYER:ROW --label path/to/label.json
```

It prints `fit R²`, what node type alone gives, and **what the label adds**;
the fitted coefficients; the R² each term carries; per pole how many nodes
the rule names, its **precision** and **recall**, and what its hits share;
and the nodes the fitted label gets most wrong: **under-predicted** (the unit
is higher than the label says) and **over-predicted**. `--json` gives the
full output.

**Which nodes the numbers are over.** You are shown half of the nodes; the
other half is kept back for scoring. Everything `check` and `suggest` print
is over your half: the "strongest 1%" is 1% of your half (about 1,580
nodes), and "names N" counts nodes in your half. Counts in the dossier and in
`lookup` are over the whole graph, so they are about double. The dossier's
type-only R² is measured on the kept-back half and `check`'s on yours, so the
two differ slightly.

**Read the pole's headline with care.** Both poles are fitted together, each
term with its own weight, and a pole is ranked by the weighted sum of its
terms. So a pole's headline can be lower than its best term's, and it can
move when you change only the other pole. A broad term with a large weight
fills the top of the ranking ahead of a sharp term beside it. The per-term
lines are what tell you which term is doing what.

**A pole that is flat at its end cannot score well.** If the dossier's 1% and
0.1% quantiles (or 99% and 99.9%) are nearly the same, thousands of nodes sit
at one value and the "strongest 1%" is an arbitrary slice of them. No rule
can pick that slice out. Label what the plateau is, expect low precision, and
say in `evidence` that the pole is flat.

**Precision is the test a label has to pass, not R².** The headline number,
printed as PRECISION, ranks nodes by what your rule predicts and asks what
share of its strongest 1% are really among the unit's strongest 1%. The base
rate is 1%. A second number in brackets is the share over every node the rule
names, which says how broad it is; for a graded count that one sits at the
base rate by construction, since such a rule names almost everything it
touches, so read the headline.

A rule can never score above its own recall, since it is judged on as many
nodes as the target holds: `check` prints "at best N%" when that bound bites,
and the gap between precision and it is what the rule's ordering wastes. A
rule at its own bound is ranking its hits perfectly and is limited only by
how much of the pole it reaches. The brackets say how many nodes the headline judged the rule on. A rule
naming fewer nodes than the strongest 1% is judged only on the ones it
names, so a narrow rule is not punished for being narrow; recall is what
says how much of the pole it leaves out. The brackets also say how many
nodes are tied at the cut: a yes-or-no rule naming far more nodes than the
strongest 1% is scored on a random sample of them, and there the two
numbers converge.

Read them together. A real feature scores high on the second: the anatomy
unit 2:77 reaches 76.6%, a 77-fold lift. A graded count standing in for a
redundant series scores middling on both: unit 1:210 gets 16.1% and 9.9%. A
rule that is not discriminating at all falls to the base rate or below:
2:77's negative pole gets 4.8% and 0.9%, worse than naming nodes at random.
A rule that names 40,000 nodes to catch 200 has not explained the unit.

**Watch the signs.** A term written for the positive pole should fit with a
positive coefficient. Labellers have repeatedly written a term for one pole
and had it fit pulling the other way, most often when a correlation computed
over all nodes was read as if it held inside one type; the two routinely
disagree. The "within the commonest types" tables are computed inside one
type each, and say nothing about nodes of other types. `check` now prints a WARNING when that happens:
move the term to the other pole, reword the text, or drop it. Never leave a
label whose text states a direction the fit contradicts.

**A caveat on carried R².** It understates near-collinear terms badly: one
label added +0.103 while no single term carried more than +0.009. Where a
pole has more than one term, `check` also reports each term's own precision
and recall, so a sharp term is not hidden by a broad one beside it, and
those per-term numbers are what to prune on.

**A caveat on family counts.** A dossier pole reporting many families is not
necessarily varied: a chemical or phenotype series whose members are named
by their differing parts splits into one family per member. Read the shared
words and source vocabularies the dossier prints above the families.

**Read the "gets right / gets wrong" line.** It names what the nodes your rule
gets right have in common that the ones it gets wrong do not. If a word is in
nearly all the hits and few of the misses, your rule is really about that
population, whatever it says. Then name that population directly and check
whether the original rule still adds anything on top. A graded count over a
large series (lipid species, per-species pathways, keratins) is usually the
series in disguise: every member carries the same few edges, so the count is
a proxy for membership. Say so, name the series, and use the pole verdict
`block`. It also prints how much
R² each term carries (the drop if that term alone were removed), so a term
doing nothing, or pulling the wrong way, shows at once. Its numbers come from
half of the nodes; labels are scored on the other half, so improving `fit_r2`
by piling on special cases will not carry over. Five or six revisions per
unit is plenty. Run the final check with `--stamp` to write `fit_r2` and
`type_only_fit_r2` into the label file. It prints a line beginning `STAMPED`
when it has; it also rewrites the file's formatting, which is harmless. Run
one `label-tool` command at a time and wait for it to finish before starting
the next, including across units.

Three more commands, same arguments as `check` minus `--label`:

- `label-tool suggest --unit L:C [--label FILE]` ranks single terms by the
  R² they would add to node type (or to your label), on the fitting half:
  neighbour counts overall and within the unit's commonest types, source
  prefixes, degree and depth. Each line also gives the pole the term points
  to, how many nodes it names, and its precision and recall, because the
  ranking is by R² alone and R² favours a graded count over a large
  redundant series. It prints two lists: the candidates the fit likes, which are
  often mass shifts, and the same candidates ordered by how well they
  actually name the pole. **Read the second one**: a term naming 8,000 nodes
  at 18% is a worse account than one naming 5,000 at 27%, whatever their R².
  If every candidate is marked MASS SHIFT, that is itself the finding about
  the unit. It is a screen, not a label. Use a suggested term
  only if you can say in the text what it means, and prefer one rule a
  biologist would recognise over three that each add a little.
- `label-tool lookup ID_OR_TEXT [MORE ...]` finds nodes by id or by text in
  their name, and says plainly when nothing matches. It needs no other
  arguments. Check every ontology root here before you put it in a
  rule: many roots are absent from this reduced graph (HP:0000707,
  GO:0010033, GO:0072358 and CHEBI:26834 all are), and `descendant_of` on a
  missing id rejects the whole label. Several ids can be checked in one
  call. Hits are ranked by how many descendants each has in the subclass
  hierarchy, since that is what makes a useful `descendant_of` root, and the
  count is printed beside each.
- `label-tool vocab` lists every relation, primary type, category and
  identifier prefix a rule may name.
- `label-tool families --unit L:C --pole positive` prints the same 200 nodes
  with the evidence for how they were grouped: each node's cosine to its
  closest family member, whether it shares a name with one, and the near
  misses that were kept apart. Use it when you need to judge whether a
  "family" is really one thing.

## The rule language

Values, one number per node:

| expression | meaning |
|---|---|
| `{"count": {"dir": "out", "edge": "treats", "neighbour": "Disease"}}` | number of neighbours the node reaches through that edge type, in that direction, of that primary type |
| `{"count": {"dir": "in", "edge": "*", "neighbour": {"descendant_of": "GO:0009986"}}}` | `neighbour` may be any predicate, evaluated at the neighbour: here, neighbours that are cell-surface GO terms. One labeller called this their most productive move by far — counting neighbours under a GO root (transporters `GO:0022857`, cytoskeleton `GO:0005856`) beat anything in the correlation tables |
| `{"degree": {}}` | number of message edges in the training graph |
| `{"depth": {}}` | steps below a root of the subclass hierarchy; −1 if the node is not in it |
| `{"log1p": EXPR}` | log(1 + value); use it for counts and degree |
| `{"const": 2}` | a constant |
| `{"mul": [EXPR, ...]}`, `{"add": [EXPR, ...]}` | products and sums, e.g. a type predicate times a graded count; plain numbers are allowed inside |
| `{"min": [EXPR, 5]}`, `{"max": [...]}` | elementwise minimum and maximum; `min` caps a count so hubs (calcium, ATP) do not swamp it |

Predicates, 0 or 1 per node:

| expression | meaning |
|---|---|
| `{"type": "Gene"}` or `{"type": ["Gene", "Protein"]}` | primary type |
| `{"category": "ChemicalEntity"}` | Biolink category in the node's category set (without the `biolink:` prefix) |
| `{"prefix": "SMPDB"}` or `{"prefix": ["GO", "HP"]}` | identifier prefix, the node's source vocabulary |
| `{"descendant_of": "GO:0008150"}` | at or below that node by subclass_of |
| `{"within": {"of": "GO:0005929", "hops": 2}}` | at most that many edges (1 to 3) from the named node, through any edge type in either direction. **One per pole.** For a theme that runs across types around one term: genes, processes and phenotypes about cilia. Find the id with `label-tool lookup`. A hub as the anchor reaches most of the graph in two hops and says nothing |
| `{"name": "regex"}` | case-insensitive search in the node's name |
| `{"ge": [EXPR, 3]}`, also `gt`, `le`, `lt`, `eq` | comparisons. The threshold is a plain number. To compare two expressions, subtract and compare with 0: `{"gt": [{"add": [A, {"mul": [-1, B]}]}, 0]}` |
| `{"and": [...]}`, `{"or": [...]}`, `{"not": PRED}` | logic |

In `count`, `dir` is from the node's point of view: `out` when the node is
the subject (`node -treats-> Disease`), `in` when it is the object, `any` for
both. `edge` and `neighbour` take one name, a list, or `"*"` for all. Edge
names, types, categories and prefixes are listed by `label-tool vocab`.

At most 8 atoms per pole, counting atoms inside a `neighbour` predicate, at
most 3 terms, and at most one `within`. An atom is one thing the rule looks
up: a `type` (a list of types is still one), `category`, `prefix`,
`descendant_of`, `within`, `name`, `degree`, `depth`, or a `count`, which
costs one plus the atoms of its `neighbour` predicate. The wrappers (`log1p`,
`not`, the comparisons, `and`, `or`, `mul`, `add`, `min`, `max`) are free, but
everything inside them counts, so an `or` of five `descendant_of` roots is
five atoms. Numbers are free. Unknown names are errors, not empty
matches.

Three points labellers have asked about:

- A `count` whose `neighbour` is a plain name (`"Gene"`, a list of types, or
  `"*"`) costs one atom. A `neighbour` written as a predicate costs one more
  for each atom in it.
- A `neighbour` predicate can hold any predicate, including a `name` on the
  neighbour (`{"name": "^MMP[0-9]+$"}` for a gene family, one atom) or
  another `count` (compounds whose target has a given annotation).
  `label-tool suggest` never proposes these. When a pole is a set of
  drug-like compounds, try their shared target genes by name.
- `name` is a case-insensitive search anywhere in the name, so a short code
  matches inside ordinary words (`HETE` matches "heteromeric", `Man` matches
  "ergotaman"). Anchor it with `^`, `$` or `\b`.

`depth` is −1 for anything outside the subclass hierarchy, including some
ontology terms (several GO molecular-activity terms), so do not use it as an
"is this an ontology term" test; use `prefix` for that. For the same reason
`log1p` of `depth` is rejected; cap it first with
`{"log1p": {"max": [{"depth": {}}, 0]}}`.

`min` caps a count so that hubs do not swamp it, but it does not help when a
whole series already sits at the cap: the hubs then get the same value as the
series. In that case restrict by degree, e.g.
`{"and": [..., {"le": [{"degree": {}}, 40]}]}`.

Use `name` only when a pole really is about a naming pattern, typically a
redundant block (lipid-species pathways); then a short regex is the honest
description, and `prefix` often says the same thing better. Long lists of
names are not an explanation. Two traps. A name pattern matches nodes of
every type, so a pattern for a lipid also matches reactions that mention it:
combine it with `type` when you mean one. And lipid names nest parentheses,
as in `PC(20:1(11Z)/18:0)`, so `[^)]*` stops too early.

## Units that read their own text

In the residual model, every layer's output is added to a running sum that
starts from the node's own input: its SapBERT text embedding and categories.
So a residual unit, at layer 1 especially, can respond to what a node's text
says, which no graph rule can see. When a pole's strongest nodes share a
theme that cuts across types and neighbourhoods (cell-surface proteins,
adhesion, a chemical class), say so in the text and in `evidence`, mark the
part the rule cannot express, and do not force a structural rule onto it.

## The label file

Write one JSON file per unit, `labels/L{layer}_C{channel:03d}.json`, with the
unit's row number as the channel:

```json
{
  "run": "pilot",
  "layer": 3,
  "channel": 26,
  "positive": {"text": "...", "rule": {...}},
  "negative": {"text": "...", "rule": {...}},
  "summary": "One sentence on the unit as a whole.",
  "verdict": "feature",
  "pole_verdicts": {"positive": "block", "negative": "feature"},
  "confidence": "medium",
  "guess": {"model": "plain", "real": true},
  "evidence": "What supports the label, and what it does not explain. Quote the check numbers.",
  "fit_r2": 0.0,
  "type_only_fit_r2": 0.0
}
```

**guess** is required and is written last, after the label is finished: which
model you think the unit came from (`residual_layernorm` or `plain`), and
whether you think it is a real channel of a trained model (`true`) or a
control (`false`). It is not part of the label and is never scored as one.
It measures whether the units can be told apart, which decides how the
results may be reported. Guess even when you have no idea, and do not go
looking for the answer: do not read anything outside the blind store, the
dossiers and the commands here.

A pole you cannot explain is `null`, with the reason in `evidence`. Both
poles may be `null`: that is the right record for a unit nothing explains,
and it scores exactly what node type scores. Never keep a term you do not
believe just to have something to submit.

Write labels only through the files and commands here. Do not read the
activation arrays directly or fit models of your own: everything a label is
judged on has to be reproducible from the label file.

A pole's terms must together make **one** claim a biologist would recognise.
If your terms are really unrelated things, do not join them with "plus" in
the text: mark that pole `mixed`, say what each term picks out, and say in
`evidence` that they are unrelated. A high fit built from unrelated terms is
not an explanation. Prune terms on precision, not on carried R². Three labellers found
that dropping every term under 0.01 R² would have cost them real precision,
because node type already supplies much of what such a term carries while
the term still picks the right nodes. A term that adds little R² and has
good precision is worth keeping; one with high R² and precision at the base
rate is a mass shift, not a detector, so say that in the text if you keep
it.

**verdict**, for the unit as a whole, and **pole_verdicts** for each pole
(JSON `null` for any pole you left without a rule, whether or not you tried),
from the same list:

- `feature`: a graph pattern beyond node type (neighbour structure, hierarchy
  position, source, a combination) that adds clearly to type.
- `type`: essentially node type; nothing you tried adds much to it.
- `text`: a theme in the nodes' own names and descriptions that the rule
  language cannot express (see above).
- `block`: a pole is owned by a redundant family of near-identical nodes.
- `mixed`: a pole covers several unrelated things no single rule captures.
- `unclear`: nothing you tried explains it.

**confidence**: `high` when the rule covers most of the pole, its worst
mistakes are few and explicable, and you could predict new nodes from the
text alone; `low` when it is a partial account.

Be honest about failure. An `unclear` with a careful note is worth more than
a confident label that will fail the replacement test.
