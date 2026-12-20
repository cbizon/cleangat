# The labelling strategy, for critique

*Written 20 December 2026, with the pass paused at zero units so that it can
be changed before 1,536 of them are produced. The previous pass produced
1,032 labels that had to be discarded; the reasons are in
`data/labels/archive-pass1/README.md` and inform much of what follows.*

---

## 1. What we are trying to establish

Whether a GAT channel computes something a person can state. Not whether its
top nodes share a theme — that is the standard the Paper 18 critics attack —
but whether a written explanation can stand in for the unit.

The inventory is 768 units per model (3 layers × 256 channels), two models,
1,536 in all. Every one gets labelled. There is no sampling.

## 2. What a label is

Per unit, per pole (high values and low values are labelled separately):

- **text**: one or two sentences for a biologist.
- **rule**: the same claim as a JSON expression over graph facts, which
  evaluates to one number per node.
- **verdict**: one of `feature`, `block`, `type`, `text`, `mixed`, `unclear`,
  at the unit level and again per pole.
- **evidence**: what supports it, what it misses, and what was traded away.

A pole may be `null` when nothing explains it. Both poles may be.

## 3. What the labeller is shown

One Markdown dossier per unit, about 20,000 tokens, built from a single
full-graph forward pass. Per pole:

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

## 4. The rule language

Rules may refer to: primary type, Biolink category, identifier prefix,
neighbour counts by edge type and direction and neighbour predicate, degree,
subclass depth and descent, and name patterns. Numbers, products, sums,
minima and maxima combine them. At most 3 terms per pole and 8 atoms.

The SapBERT text embedding is deliberately excluded. Allowing directions in
it would let any "explanation" be a linear probe and every unit would pass.

## 5. How a label is scored

- **Node type is free.** Every label is fitted with one intercept per primary
  type, so it is judged on what it adds to type.
- **Held-out R²** on the half of the nodes the labeller never saw.
- **Precision**, the headline: rank nodes by what the rule predicts, take as
  many as the target holds, and ask what share are really in the unit's
  strongest 1%. Base rate 1%. Bounded above by recall.
- **Replacement**: overwrite the unit with the label's prediction and rescore
  the model. *Not yet run for this pass.*

Labellers are told to prune on precision and record the R² they give up.

## 6. Process

192 agents, 8 units each, four at a time. The guide and tooling are frozen
at a git tag; nothing changes until all 1,536 are done. A labeller reporting
a fault brings it to the user rather than having it patched mid-run.

---

## 7. What this design cannot establish

The part most worth attacking.

**There is no ground truth.** Precision measures agreement between a rule and
the unit's own strongest nodes. That is internal consistency. A rule can score
77% and still be a restatement of the unit rather than an account of it.

**The fit/held-out split does not penalise memorising a block.** The split is
random over nodes, so a redundant series of 8,000 lipid pathways lies on both
sides. A rule naming that series generalises across the split trivially. The
held-out number therefore tests nothing about the failure mode that dominates
this graph. A split by family or by source vocabulary would test it; a random
split does not.

**No inter-rater reliability.** Each unit is labelled once by one agent. We
have no estimate of how much two competent labellers would differ. The trial
showed four of eight verdicts changing, but that confounds the tooling change
with labeller variance, and cannot separate them.

**The architecture comparison confounds labeller with model.** Different agent
instances label the residual and plain models. Any systematic difference
between agents appears as a difference between architectures. Nothing
currently controls for this.

**"Unexplained" partly means "inexpressible".** Labellers repeatedly report
poles with a clear cross-type theme in the node text — cilia, chemokines,
peptide pharmacology, ER stress — that no rule in the language can reach.
Those are recorded as `text` or null. So the feature rate understates
interpretability in one specific, non-random direction: against units whose
content is textual rather than structural. Excluding the embedding was a
deliberate choice to prevent probing, and this is its cost.

**The verdict taxonomy is mine and is not operationalised.** The boundary
between `feature` and `block`, or `feature` and `mixed`, rests on the
labeller's reading rather than a threshold. The headline number is a count of
these judgements.

**The 1% threshold is arbitrary.** Precision is defined against the strongest
1% (1,589 nodes). Another threshold would give different numbers and possibly
different verdicts. No sensitivity analysis has been done.

**Precision and recall are traded without an agreed rule.** A narrow sharp
rule and a broad complete one both have a claim to being the explanation. We
prune on precision, which biases toward narrow rules and against rules that
describe a whole pole imprecisely.

**Block detection is known to fail.** Families are built from text-embedding
cosine and name matching; a series whose members are named by their differing
parts (triacylglycerols) splits into ~130 families and looks varied. Shared
words compensate only when a word is in fact shared.

**The replacement test, the thing the whole design is for, has not been run
on any of these labels.** Everything reported so far is fit and precision.

---

## 8. Specific questions I would like the critique to answer

1. Should the held-out split be by family or source vocabulary rather than by
   node, so that naming a block stops being free?
2. Should some units be labelled twice, by different agents, to get an
   inter-rater number? At what cost — 5% of units doubles to about 10 agent
   runs.
3. Should both models' units be interleaved within each agent's batch, so
   labeller variance does not align with the architecture comparison?
4. Is excluding the text embedding right, given it makes a recurring class of
   unit unlabelable by construction? An alternative is to allow a small fixed
   vocabulary of text topics, or to report "text-themed" as a measured
   quantity rather than a residual category.
5. Is the 1% target right, and should precision be reported at several
   thresholds?
6. Is `feature` versus `block` the right primary split, or should the headline
   be a continuous quantity (precision, say) with verdicts as secondary?
