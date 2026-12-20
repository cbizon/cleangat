# The labelling strategy

*Written 20 December 2026 with the pass paused at zero units, and revised the
same day after critique. The previous pass produced 1,032 labels that had to
be discarded; the reasons are in `data/labels/archive-pass1/README.md` and
inform much of what follows.*

*Status markers: **[in place]** is built and behind the current tag;
**[to build]** is adopted here but not yet implemented. Nothing marked
[to build] has been run. Counts given for the pilot, the null units and the
duplicates are proposals, to be fixed before the pilot starts.*

---

## 1. What we are trying to establish

Whether a GAT channel computes something a person can state. Not whether its
top nodes share a theme — that is the standard the Paper 18 critics attack —
but whether a written explanation can stand in for the unit.

Two things have to hold for that claim, and the design measures both:

- **The explanation stands in for the unit.** Measured by held-out fit and by
  replacement (section 5).
- **The channel is the right thing to explain.** A channel is only special if
  it labels better than an arbitrary direction in the same layer, and better
  than a channel of a network that learned nothing. Measured by null units
  (section 6).

The inventory is 768 units per model (3 layers × 256 channels), two models,
1,536 in all. Every one gets labelled. There is no sampling.

The unit is `z`, a layer's own output before the ELU (after LayerNorm in the
residual model). Both poles are real values there. Downstream, ELU compresses
the negative pole to at most −1, so differences within a low pole matter less
to the model than the same differences within a high pole. Replacement scores
see this; fit and precision do not.

## 2. What a label is

Per unit, per pole (high values and low values are labelled separately):

- **text**: one or two sentences for a biologist.
- **rule**: the same claim as a JSON expression over graph facts, which
  evaluates to one number per node.
- **verdict**: the labeller's reading, one of `feature`, `block`, `type`,
  `text`, `mixed`, `unclear`, at the unit level and again per pole. This is
  now secondary; the reported verdict is computed (section 5.5).
- **evidence**: what supports it, what it misses, and what was traded away.

A pole may be `null` when nothing explains it. Both poles may be.

## 3. What the labeller is shown

One Markdown dossier per unit, about 20,000 tokens, built from a single
full-graph forward pass. All statistics use the fitting half of the nodes.
Per pole:

- **All 200 strongest nodes**, each with name, type, degree, hierarchy depth,
  id and full description, grouped into families of near-duplicates, largest
  family first.
- The **words shared** across those 200 names and the **source vocabularies**
  they come from.
- A **type mix**, each type annotated with its largest single family.
- A **wider view**: the type mix and shared words of the strongest 1%, which
  is the population precision is scored against.

Per unit: the value distribution, correlations with about 20 graph features
over all nodes and within the commonest types, means by type and source, and
sampled nodes from across the distribution.

**[to build]** The dossier does not say which model the unit comes from, or
whether it is a real channel, a null unit or a duplicate (section 6).

## 4. The rule language

Rules may refer to: primary type, Biolink category, identifier prefix,
neighbour counts by edge type and direction and neighbour predicate, degree,
subclass depth and descent, and name patterns. Numbers, products, sums,
minima and maxima combine them. At most 3 terms per pole and 8 atoms.

The SapBERT text embedding stays excluded from the rule language. Allowing
directions in it would let any "explanation" be a linear probe. Its cost — a
recurring class of text-themed unit that no rule can reach — is now measured
rather than left as a residual category (section 5.4).

**[to build, pilot decides]** One candidate atom: *within k hops of a single
named anchor node*. It is a graph fact, not a probe, and may reach
cross-type themes such as cilia or chemokines through the ontology term they
hang from. It adds capacity (any node can be the anchor), so it is limited to
one anchor per pole and is kept only if the pilot shows it does not let null
units pass.

## 5. How a label is scored

Each measure answers a different question. Precision decides whether a term
describes the pole, and is what labellers prune on. Held-out fit and
replacement decide whether the label stands in for the unit, and are what is
reported.

### 5.1 Fit

- **Node type is free.** Every label is fitted with one intercept per primary
  type, so it is judged on what it adds to type. **[in place]**
- **Held-out R²**, as the amount added over type, on the half of the nodes
  the labeller never saw. **[in place]**
- **Held-out by source.** The same fit scored with whole source vocabularies
  (identifier prefixes) held out, so that naming a block is no longer free.
  Families are not used for this split because family detection is known to
  fail (section 7). **[to build]**

### 5.2 Precision

Rank the fitting nodes by the rule's own value, take as many as the target
holds or as many as the rule names, whichever is fewer, and ask what share
are in the unit's strongest 1% (1,589 fitting nodes). Ties are broken at
random from a fixed seed. It is bounded above by recall. **[in place]**

Changes: **[to build]**

- **Scored on the held-out half as well.** Today the target and the ranking
  are both on the fitting half, so the number a labeller prunes on is the
  number reported. The reported one moves to the held-out half.
- **Read against type, not against 1%.** A rule may name a type and earns
  precision for it, although type is free in the fit. Each pole reports the
  precision of its best single-type rule, and the label's gain over that.
- **Reported at 0.1%, 1% and 5%.** Labellers still work against 1%; the
  other two are computed afterwards and need no relabelling.
- **With the dominant block removed.** Precision recomputed after dropping
  the pole's largest source vocabulary from both the target and the
  candidates. A block unit is a legitimate finding; this says whether the
  rule describes anything outside the block.

Labellers prune on precision and record the R² they give up. This stays: in
the trial a term carrying +0.277 R² had 1.3% precision.

### 5.3 Replacement

Overwrite the unit's `z` with the label's prediction and rescore the model.
The harness, the mean-ablation and category-means baselines, and the recovery
measure are described in `replacement-first-look.md`. **[in place; not yet run
on any label]**

Single units barely move the model (largest KL seen 0.0018), so:

- Single units are scored by **KL recovery**, and only where the ablation's
  KL clears the noise floor. Units below it are reported as "no measurable
  effect", not as passes.
- The main test replaces **many units at once**: a whole layer, and every
  labelled unit together.
- **A shuffled comparator.** Each label's prediction is also applied with its
  values permuted across nodes within primary type. A label has to beat its
  own shuffle, as well as category means. **[to build]**

### 5.4 The text reference

For every unit, a linear probe from the SapBERT embedding (with the same type
intercepts) is fitted on the fitting half and scored on the held-out half,
alone and alongside the rule. **[to build]**

This is a reference, not a label. It splits "unexplained" into *textual* (the
probe explains it, the rule does not) and *unexplained by either*. SapBERT is
the model's input, so a high probe score at layer 1 is expected; what is
informative is where it falls with depth and where the rule adds to it.

### 5.5 Verdicts

The headline is continuous: held-out R² added over type, precision gain over
type, and replacement recovery, each as a distribution over units.

Verdicts are computed from measured quantities by fixed thresholds: gain over
type (fit and precision), share of the target in its largest source,
precision with the block removed, and the text probe's score. The thresholds
are set once, on the pilot, before the full pass. The labeller's own verdict
is kept and its agreement with the computed one is reported. **[to build]**

The first pass showed why: the share of units called `feature` moved 35
points on the same layers from a change of instructions alone.

### 5.6 Redundancy

Report how many distinct things were found, not only how many units were
labelled: cluster units by the correlation of their rules' predictions and
give the number of clusters beside the feature rate. **[to build]**

## 6. Process

### 6.1 Pilot, then freeze

The pass stays frozen at one git tag from first unit to last; a labeller
reporting a fault brings it to the user rather than having it patched
mid-run. That rule stands.

What changes is when the freeze happens. Before it: **[to build]**

1. Build the scoring in section 5 and the controls below.
2. Run a pilot of about 64 units, stratified by layer and model, with
   duplicates and null units mixed in, through every score including
   replacement.
3. Fix verdict thresholds, decide on the anchor atom, and fix anything the
   pilot breaks.
4. Tag, and run the full pass at that tag. Pilot units are relabelled in it.

### 6.2 Batches

Agents take 8 units each, four agents at a time. Within every batch the two
models are interleaved, and null units and duplicates are mixed in. The
labeller is blind to all three. **[to build]**

### 6.3 Null units

Labelled and scored exactly as real units: **[to build]**

- **Rotated directions.** Random unit directions in a layer's 256-dimensional
  `z`, for each model. If these label as well as channels do, the channel
  basis is not special.
- **Random-initialisation channels.** Channels of the same architecture with
  untrained weights. Type, degree and neighbour counts are what message
  passing produces without learning, so this is the floor for the rule
  language.

Proposed: 32 rotated directions per model and 64 random-initialisation
channels, 128 in all. Their feature rate is the false-positive rate that the
real feature rate is read against.

### 6.4 Duplicates

5% of units (77) are labelled a second time by a different agent. Agreement
is the correlation between the two rules' predictions, and whether the
computed verdicts match — not a comparison of the texts. **[to build]**

With 128 null units and 77 duplicates the pass is about 1,741 dossiers, 218
agents.

---

## 7. What this design cannot establish

**There is no ground truth.** Precision and fit measure agreement between a
rule and the unit. The null units give that agreement a floor and replacement
ties it to the model's behaviour, but a rule can still be a restatement of
the unit rather than an account of it.

**One model per architecture.** Interleaving and blinding remove the labeller
confound, but there is still one training run of each. Any difference
between the residual and plain models is a description of these two runs, not
a finding about architectures. Establishing more needs seeds.

**The rule language is still a limit.** The text probe measures how much of
the unexplained remainder is textual, but a probe score is not an
explanation. Text-themed units stay unlabelled; they are now counted.

**Block detection is known to fail.** Families are built from text-embedding
cosine and name matching; a series whose members are named by their differing
parts (triacylglycerols) splits into ~130 families and looks varied. Scoring
no longer depends on families (source vocabularies are used instead), but the
dossier still does, so a labeller can still be shown a block as variety.

**A source-vocabulary split is coarse.** One vocabulary can hold several
unrelated blocks, and one block can span vocabularies. Holding sources out
penalises memorising a block; it does not identify blocks.

**Precision and recall are traded without an agreed rule.** A narrow sharp
rule and a broad complete one both have a claim to being the explanation. We
prune on precision, which biases toward narrow rules. Reporting several
thresholds and held-out fit shows the cost; it does not remove the bias.

**Single-unit replacement is weak.** The model is redundant at the level of
single units, so the test that the design is for has power only for groups of
units. A group passing does not show that each member's label is right.

**Verdict thresholds are still a choice.** Computing verdicts makes them
reproducible, not correct. The thresholds will be set on a 64-unit pilot.

**Nothing in section 5 marked [to build] has been run.** Everything reported
so far is in-sample fit and precision on a nine-unit trial.

---

## 8. Decisions taken on the questions originally posed

1. **Split by family or source rather than by node?** By source vocabulary,
   reported beside the random split, plus precision with the dominant block
   removed (5.1, 5.2).
2. **Label some units twice?** Yes, 5%, compared by rule predictions (6.4).
3. **Interleave both models within a batch?** Yes, and blind the labeller to
   the model (6.2).
4. **Is excluding the text embedding right?** Yes for the rule language. A
   per-unit text probe is reported as a reference (5.4), and one structural
   anchor atom is tried in the pilot (section 4).
5. **Is 1% right?** It stays the working target; precision is reported at
   0.1%, 1% and 5% (5.2).
6. **Verdicts or a continuous headline?** Continuous headline, verdicts
   computed from thresholds, labeller's verdict secondary (5.5).

## 9. Still open

- The counts for the pilot, null units and duplicates.
- Whether the random-initialisation control needs LayerNorm statistics
  matched to the trained model to be a fair comparison.
- Whether more seeds are worth training, which decides whether the
  architecture comparison can be made at all.
