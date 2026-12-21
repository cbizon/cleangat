# The labelling strategy

*Written 20 December 2026 with the pass paused at zero units, and revised the
same day after critique. The previous pass produced 1,032 labels that had to
be discarded; the reasons are in `data/labels/archive-pass1/README.md` and
inform much of what follows.*

*Status markers: **[in place]** was built before this revision; **[built]**
was built for it, is tested on synthetic graphs, and has not yet been run on
a real label; **[to do]** is still ahead. Counts given for the pilot, the
null units and the duplicates are proposals, to be fixed before the pilot
starts.*

*The pilot has since been run: see [pilot-results.md](pilot-results.md). This
document has not been revised in light of it.*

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

**[built]** The dossier does not say which model the unit comes from, or
whether it is a real channel, a null unit or a duplicate (section 6). Every
value of `z` it prints — the distribution, each node's value, the sampled
nodes — is standardised to the unit's own mean and standard deviation.
Rules are fitted with free coefficients and precision is rank-based, so
nothing a labeller does depends on the scale; but the raw scale gives the
model away (the plain model's channels are about twice as wide: median
standard deviation 2.06 against 1.08 at layer 1, 2.64 against 1.17 at
layer 3). The unit's mean, spread and share of positive values are no longer
printed. The layer is still shown: a labeller needs it to know how far a
unit can see. Units are handed out from a blind store (`build-blind-units`)
in which each is a shuffled row number, and the key is kept outside it.

## 4. The rule language

Rules may refer to: primary type, Biolink category, identifier prefix,
neighbour counts by edge type and direction and neighbour predicate, degree,
subclass depth and descent, and name patterns. Numbers, products, sums,
minima and maxima combine them. At most 3 terms per pole and 8 atoms.

The SapBERT text embedding stays excluded from the rule language. Allowing
directions in it would let any "explanation" be a linear probe. Its cost — a
recurring class of text-themed unit that no rule can reach — is now measured
rather than left as a residual category (section 5.4).

**[built; pilot decides whether it stays]** One candidate atom: *within k hops of a single
named anchor node*. It is a graph fact, not a probe, and may reach
cross-type themes such as cilia or chemokines through the ontology term they
hang from. It adds capacity (any node can be the anchor), so it is limited to
one anchor per pole, to at most three hops, and is kept only if the pilot
shows it does not let null units pass.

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
- **Held-out by source.** The fit scored with whole source vocabularies
  (identifier prefixes) held out, so that naming a block is no longer free.
  Families are not used for this split because family detection is known to
  fail (section 7). The source held out is the one holding most of the
  pole's strongest nodes: the block a rule would be memorising. **[built]**

  Sources and types are nearly the same partition in this graph (SMPDB is
  91% of Pathway nodes, UBERON 97% of GrossAnatomicalStructure), so the
  held-out source cannot also be held out of the type baseline: the Pathway
  intercept would be fitted on almost nothing and the split would measure
  the baseline collapsing. The construction is therefore:

  1. Fit the rule's coefficients, with type intercepts, on the fitting nodes
     outside the held-out source. Keep the coefficients, discard the
     intercepts.
  2. On the held-out source, refit the type intercepts alone, once for the
     baseline and once on what is left after the rule's frozen prediction.
  3. Report the difference in R² on the held-out source.

  Both sides get the same intercepts' worth of freedom, so only the rule
  terms are tested out of source. A term that is zero everywhere outside the
  held-out source has no coefficient to carry in and scores nothing, which
  is the penalty intended.

  Because source is nearly type, this mostly asks whether a rule's slope
  carries from one type to another. For a pole confined to one type that is
  one source, nothing outside can inform the slope and the split says
  nothing either way. Those units are reported as *not testable by source*,
  not as failures.

### 5.2 Precision

Rank the fitting nodes by the rule's own value, take as many as the target
holds or as many as the rule names, whichever is fewer, and ask what share
are in the unit's strongest 1% (1,589 fitting nodes). Ties are broken at
random from a fixed seed. It is bounded above by recall. **[in place]**

If the rule points away from the pole, or names no node, it is judged on
nothing and scores zero. (It used to be judged on one node drawn at random,
and scored 0% or 100% by luck.)

Changes: **[built]**

- **Scored on the held-out half as well.** Today the target and the ranking
  are both on the fitting half, so the number a labeller prunes on is the
  number reported. The reported one moves to the held-out half.
- **Within type.** A rule may name a type and earns precision for it,
  although type is free in the fit. So precision is also computed inside a
  type: restrict both the target and the candidates to that type and ask
  whether the rule orders the nodes within it. A rule that only names the
  type is constant there and scores the base rate. This is done for each
  type holding at least 20% of the pole's target, and reported with that
  type's own base rate (the share of the type's nodes that are in the
  target), since in a pole that is 98% SmallMolecule the base rate is far
  above 1%. The whole-graph precision is still reported beside it.

  This replaces an earlier idea, gain over the best single-type rule, which
  goes negative for a real sub-population inside a dominant type.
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
  KL clears a floor. Units below it are reported as "no measurable effect",
  not as passes. KL is never negative, so there is no test of it against
  zero; the floor is a threshold, set on the pilot with the others. **[built]**
- The main test replaces **many units at once**: a whole layer, and every
  labelled unit together.
- **A shuffled comparator.** Each label's prediction is also applied with its
  values permuted across nodes within primary type. A label has to beat its
  own shuffle, as well as category means. Beating it is a paired test: the
  per-edge difference in KL between the shuffle and the label, over its
  standard error. **[built]**

### 5.4 The text reference

For every unit, a linear probe from the SapBERT embedding (with the same type
intercepts) is fitted on the fitting half and scored on the held-out half,
alone and alongside the rule. "Alongside" is sequential: the probe is fitted
to what the label leaves unexplained, not jointly with it, so every unit can
share one pass over the embedding. **[built]**

This is a reference, not a label. It splits "unexplained" into *textual* (the
probe explains it, the rule does not) and *unexplained by either*. SapBERT is
the model's input, so a high probe score at layer 1 is expected; what is
informative is where it falls with depth and where the rule adds to it.

### 5.5 Verdicts

The headline is continuous: held-out R² added over type, within-type
precision against its base rate, and replacement recovery, each as a
distribution over units.

Verdicts are computed from measured quantities by fixed thresholds: held-out
R² added over type, within-type precision, share of the target in its largest source,
precision with the block removed, and the text probe's score. The thresholds
are set once, on the pilot, before the full pass. The labeller's own verdict
is kept and its agreement with the computed one is reported. **[built;
thresholds to do]**

As built, per pole: `feature` if within-type precision reaches the threshold
multiple of its base rate and the pole is either not mostly one source or
still passes with that source removed; `block` if it passes only inside one
source; otherwise `text` if the probe adds enough to the label, else `type`
if type alone explains enough, else `unclear`. The unit is `feature` if
either pole is, else `block` if either is. `mixed` is not computed: whether a
pole's terms make one claim is a reading, and stays with the labeller. A
label that adds to the fit while neither pole passes on precision is flagged
as a mass shift.

The first pass showed why: the share of units called `feature` moved 35
points on the same layers from a change of instructions alone.

### 5.6 Redundancy

Report how many distinct things were found, not only how many units were
labelled: cluster units by the correlation of their rules' predictions and
give the number of clusters beside the feature rate. Two labels are joined
when what they add to type correlates above a threshold, in either sign,
over 50,000 sampled nodes; clusters are the connected components. **[built]**

## 6. Process

### 6.1 Pilot, then freeze

The pass stays frozen at one git tag from first unit to last; a labeller
reporting a fault brings it to the user rather than having it patched
mid-run. That rule stands.

What changes is when the freeze happens. Before it:

1. Build the scoring in section 5 and the controls below. **[built]**
2. Run a pilot of about 64 units, stratified by layer and model, with
   duplicates and null units mixed in, through every score including
   replacement. **[to do]**
3. Fix verdict thresholds, decide on the anchor atom, and fix anything the
   pilot breaks. **[to do]**
4. Tag, and run the full pass at that tag. Pilot units are relabelled in it.

### 6.2 Batches

Agents take 8 units each, four agents at a time. Within every batch the two
models are interleaved, and null units and duplicates are mixed in. The
labeller is not told which is which, and values are shown standardised
(section 3). **[built]**

Standardising removes the scale, not the shape: a rotated direction is a
mix of many channels and will look more Gaussian than a channel, and how
much type alone explains may differ by model. So blinding is checked rather
than assumed. Each labeller ends a unit by guessing its model and whether it
is a real channel; the guesses are scored against the truth. If they beat
chance, the comparison is reported as unblinded.

### 6.3 Null units

Labelled and scored exactly as real units: **[built; the
random-initialisation activations are still to extract on ASHE]**

- **Rotated directions.** Random unit directions in a layer's `z` after each
  channel is standardised, for each model. Without the standardising, the
  plain model's channel scales differ several-fold and a random direction is
  mostly a noisy copy of its few widest channels, which is not an arbitrary
  direction. Standardising per channel makes every channel count equally.
  Full whitening was considered and not used: it also gives equal weight to
  the lowest-variance principal directions, which may be mostly noise, and a
  null unit that is hard to label for that reason would flatter the channels.
- **Random-initialisation channels.** Channels of the same architecture with
  untrained weights. Type, degree and neighbour counts are what message
  passing produces without learning, so this is the floor for the rule
  language. These are scored on fit and precision only; replacement means
  nothing in a model that predicts nothing.

Rotated directions are not put through replacement either. That would mean
replacing a direction rather than a channel, which the harness does not do.

Proposed: 32 rotated directions per model and 64 random-initialisation
channels, 128 in all.

**What each outcome will be taken to mean.** Written before any null unit is
labelled. Comparisons are on the continuous measures (held-out R² added over
type, within-type precision), with an interval on the difference; the
computed feature rate is secondary. With this few null units only large
differences will be visible, and "no difference seen" is not "no difference".

Channels against rotated directions of the same model:

- *Channels label better.* The channel basis is special. This is what the
  hypothesis predicts.
- *No difference.* The layer's space can be described by rules, but a
  channel is no more describable than any mix of channels. The per-channel
  claim fails; what remains is a claim about the layer.
- *Rotated directions label better.* The rules are picking up a few factors
  shared across many channels (type, degree), which a mix averages towards
  and a single channel departs from. Labels are then describing those
  factors, not units, and per-channel labels are not evidence of anything.

Trained channels against random-initialisation channels:

- *Trained label better.* Training adds structure the rule language can
  state, beyond what aggregation over this graph gives for free. The feature
  rate is read as the excess over the random-initialisation rate.
- *No difference.* The feature rate is a property of the graph and the rule
  language, not of what the model learned. No claim about learned features
  can rest on rule labels; this is a result about the instrument.
- *Random-initialisation label better.* Training moves units away from what
  the rule language can express. A high feature rate then indicates a unit
  that learned little, and the rule language is the wrong instrument for the
  hypothesis. The evidence would have to come from replacement and the text
  reference instead, and the feature rate would not be reported as a measure
  of interpretability.

### 6.4 Duplicates

5% of units (77) are labelled a second time by a different agent. Agreement
is the correlation between the two rules' predictions over all nodes, and
whether the computed verdicts match — not a comparison of the texts.
**[built]**

Two labellers given the same dossier are given the same steering: largest
family first, shared words, the wider view. Their agreement is agreement
given that evidence, an upper bound on agreement about the unit. So the
duplicates are split into two arms:

- **Same dossier** (38 units). Labeller variance alone.
- **Complementary half** (39 units). The second labeller's dossier is built
  from the other half of the nodes, so the two see disjoint strongest-200
  lists, and each label is scored on the half its own labeller did not see.
  This is the estimate of agreement about the unit.

The gap between the arms is how much the dossier's particular evidence
drives the label. Reordering families within the same dossier was the
alternative; it varies the presentation but not the evidence, and ordering
by value is close to what misled the first pass.

Duplicates are scored on fit and precision like any unit, but only the
original's label is put through replacement: two labels cannot both be
written into one channel.

With 128 null units and 77 duplicates the pass is about 1,741 dossiers, 218
agents.

---

## 7. What this design cannot establish

**There is no ground truth.** Precision and fit measure agreement between a
rule and the unit. The null units give that agreement a floor and replacement
ties it to the model's behaviour, but a rule can still be a restatement of
the unit rather than an account of it.

**One model per architecture.** Interleaving and blinding reduce the labeller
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
penalises memorising a block; it does not identify blocks. And because
source is nearly type here, it cannot test a rule whose pole lies inside one
type from one source, which is exactly where blocks live. For those units
precision with the block removed is the only check.

**Blinding is partial.** Standardised values hide the scale, not the shape
of the distribution. The labellers' guesses will say how much leaks.

**The duplicate arms are small.** 38 and 39 units give a rough agreement
figure for each arm and a rougher one for the gap between them.

**Precision and recall are traded without an agreed rule.** A narrow sharp
rule and a broad complete one both have a claim to being the explanation. We
prune on precision, which biases toward narrow rules. Reporting several
thresholds and held-out fit shows the cost; it does not remove the bias.

**Single-unit replacement is weak.** The model is redundant at the level of
single units, so the test that the design is for has power only for groups of
units. A group passing does not show that each member's label is right.

**Verdict thresholds are still a choice.** Computing verdicts makes them
reproducible, not correct. The thresholds will be set on a 64-unit pilot.

**Nothing marked [built] has been run on a real label.** It is tested on
synthetic graphs, and the blind store and the scoring have been run once on
the real graph with a placeholder rule to check they work at full size.
Everything reported so far is in-sample fit and precision on a nine-unit
trial.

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
- Whether more seeds are worth training, which decides whether the
  architecture comparison can be made at all.
