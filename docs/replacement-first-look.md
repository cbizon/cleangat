# Replacement tests: first look

*Status, 18 December 2026: the harness is built and has been run once on each
model's best checkpoint. The full per-unit sweep is running on ASHE. No unit
has a written explanation yet; everything here uses baseline replacements
only.*

This document explains the replacement experiments one at a time: what each
one does to the model, why it was run, and what came out. Interpretation is
saved for the end, once the pieces are set up. Background on the model, the
two training runs and the evaluation design is in
[results.md](results.md); the terms *unit*, *pole*, `z` and `h` are used as
defined there.

---

## 1. What a replacement experiment is

### 1.1 The question it answers

The point of the project is to say what each unit computes. A label written
from a unit's top-activating nodes ("fires on small molecules that inhibit
genes") is a claim, and the most direct way to test the claim is to take the
unit out of the model and put the claim in its place. If the model works as
well as before, the claim captured what the unit does. If it works no better
than with the unit simply switched off, the claim captured nothing the model
uses, however well it describes the top nodes. This is Leo Gao's test, and
it is the test the design note commits us to.

### 1.2 How a claim becomes something the model can use

A unit is a column of numbers: one value of `z` for each of the 316,952 nodes.
A claim in English cannot be fed to the model, so every explanation will come
in two forms that say the same thing:

- a sentence, for people to read, and
- a rule that computes a number for every node, from things like the node's
  category, its neighbours and their edge types, its degree, or its position
  in the subclass hierarchy.

The replacement test only ever sees the rule's numbers. It overwrites the
unit's column with them at every node, lets the rest of the network run on
the result, and measures the model's predictions.

No explanations exist yet. Everything in this document replaces units with
two simple **baseline** rules (section 1.5), which tell us what a weak
explanation scores, so that a real one can be judged against them.

### 1.3 What gets overwritten, and how the rest of the network reruns

The value overwritten is `z`, a layer's own output, before the ELU (and
after LayerNorm in the residual run). This is the quantity extracted for
labelling, so the thing replaced is the thing labelled.

The diagrams show one layer, layer k, of each model. Each box holds 256
numbers per node, one per channel. The red box is where a replacement
happens: for the channels being replaced, the layer's own `z` values are
thrown away and the replacement's values take their place, at every node.
Everything after the red box runs as usual on what it receives.

**Residual + LayerNorm.** The layer's output is added to the stream it read
from, so the previous state `h_{k-1}` reaches `h_k` by a path that does not go
through `z`.

```mermaid
flowchart LR
    H0["h_(k-1)<br/>stream entering layer k"] --> C["attention over<br/>neighbours (GATv2)"]
    C --> N["LayerNorm"]
    N --> Z["z_k<br/>the layer's own output"]
    Z -. replaced .-> R["z_k with chosen channels<br/>overwritten at every node"]
    R --> E["ELU"]
    E --> P(("+"))
    H0 -- "residual: skips the layer" --> P
    P --> H1["h_k<br/>to layer k+1, or the scorer"]
    style R fill:#f8d7da,stroke:#b02a37,stroke-width:2px
```

**Plain.** There is no skip path, so `h_k` is made from `z_k` alone.

```mermaid
flowchart LR
    H0["h_(k-1)<br/>entering layer k"] --> C["attention over<br/>neighbours (GATv2)"]
    C --> Z["z_k<br/>the layer's own output"]
    Z -. replaced .-> R["z_k with chosen channels<br/>overwritten at every node"]
    R --> E["ELU"]
    E --> H1["h_k<br/>to layer k+1, or the scorer"]
    style R fill:#f8d7da,stroke:#b02a37,stroke-width:2px
```

The same replacement does different damage in the two models, and the
diagrams show why. Mean-ablation overwrites a channel with one constant, so
it can no longer tell nodes apart. In the residual model, `h_k` still carries
`h_(k-1)` through the skip path, so everything earlier layers and the input
wrote into the stream survives, and only this layer's correction is lost. In
the plain model, `h_k` is `ELU(z_k)` and nothing else, so whatever the
replaced channels carried is gone from every later layer. Experiment 1
(section 3) measures the difference.

Which channels are replaced depends on the experiment: one channel (single
units), all 256 (whole layers), or all of them with only their weak values
changed (weak-activation flattening, where the replacement is each value or
the channel's median).

Changing `z` at layer k changes that layer's hidden state `h_k`, and from
there everything downstream: layers k+1 onward recompute their outputs from
the altered input, using every node's full neighbourhood with no sampling.
Layers before k are untouched, so their states are taken from a cached
clean pass rather than recomputed. A change at layer 3, the last layer,
needs no message passing at all: `h_3` changes directly and the scorer
rereads it.

### 1.4 How the model's performance is measured

Every experiment in this document is scored on one fixed set of validation
edges, drawn once with a fixed seed and reused unchanged for every
intervention. Because the inputs never change between experiments, a
difference between two experiments is caused by the intervention, not by
drawing different edges.

The set has two parts.

**The loss part.** 20,000 validation edges (true triples the model never
saw in training), each corrupted 4 times by replacing its subject or object
with a node drawn the way training draws negatives: from the nodes that
appear in that role for that relation, in proportion to how often they do.
Of the 80,000 corruptions, 1,450 turned out to be true edges and were
dropped, leaving 78,550 negatives and 98,550 scored edges in all. The
**loss** is the binary cross-entropy averaged over these 98,550 edges: the
same quantity the model was trained to minimise, measured on held-out edges.
Lower is better.

**The ranking part.** 5,000 further validation triples. For each, the true
object is ranked against 999 candidate objects, and separately the true
subject against 999 candidate subjects, drawn the same way. Candidates that
are themselves known true triples are excluded from the ranking (on average
782 of 999 survive). The **MRR** is the mean of 1/rank over these 10,000
rankings. Higher is better; 1 is perfect, and a model guessing at random
would score about 0.0075. Ties are broken by fixed random numbers, so that
too is identical across experiments.

These are sampled ranks, as everywhere in this project: they compare our
own models and interventions with each other and are not comparable with
published numbers.

Each experiment reports three numbers against the unmodified model:

- **loss change**: how much the loss rose. It comes with a **standard
  error**, computed from the per-edge changes, so we can tell a real effect
  from noise. A change smaller than about three standard errors is not
  distinguishable from zero.
- **MRR change**: how much the ranking quality fell.
- **KL**: how far the model's predicted probabilities moved, edge by edge,
  regardless of whether they moved toward or away from the truth. It is
  always zero or positive, so effects on different edges cannot cancel out
  in the average, which makes it the most sensitive of the three for small
  interventions. It is measured in nats per edge.

### 1.5 The two baselines

**Mean-ablation.** Every node gets the same value: the unit's mean. The unit
then says nothing about any particular node; this is how "switching it off"
is done without pushing its value somewhere the model never saw. Every other
replacement is read against this one.

**Category means.** Each node gets the unit's average over nodes that share
its Biolink category set. The model's input includes a 50-dimensional
multi-hot vector of each node's categories; in this graph there are 33
distinct combinations. This baseline is the rule "the unit only knows what
type of node this is". A written explanation that claims more than type has
to beat it.

Both baselines are fitted on a fixed random half of the nodes and then
applied to all of them, so a rule is never fitted to the same values it is
tested on. (For two summary statistics this hardly matters; for real
explanations with fitted thresholds it will.)

### 1.6 Recovery

To put replacements on one scale, each one is reported as the share of the
ablation's damage it avoids:

> recovered = (score with the unit ablated − score with the replacement) /
> (score with the unit ablated − score of the unmodified model)

A recovery of 1 means the replacement loses nothing; 0 means it is no better
than switching the unit off; a negative value means it is worse than
switching it off. This can be computed from the loss, the MRR or the KL, and
the three need not agree (section 4 shows a case where they do not).

---

## 2. The two models, unmodified

Before any intervention, each model is scored on the fixed set. These are
the reference values everything below is compared to.

**Residual + LayerNorm, epoch 12.** Loss 0.2551, MRR 0.3878, Hits@1 0.3311,
Hits@10 0.5001.

**Plain (no residual, no LayerNorm), epoch 5.** Loss 0.2944, MRR 0.3381,
Hits@1 0.2857, Hits@10 0.4417.

As a check on the harness: the training run's own validation MRR at these
checkpoints was 0.3889 and 0.3309. The harness scores a different sample of
validation edges, so exact agreement is not expected, but both land within
0.008.

---

## 3. Experiment 1: switching off a whole layer

### What was done

All 256 units of one layer were mean-ablated at once: every node gets the
same value in every channel, so the layer passes on no information that
distinguishes one node from another. Done separately for layers 1, 2 and 3
of each model.

### Why

This is the scale for everything else. It says how much of the model's
performance depends on each layer at all, and so how much there is for a
layer's explanations to recover. It also shows how the two architectures
depend on each layer, which matters for reading any comparison between them.

### Results: residual + LayerNorm

- **Layer 1 switched off:** loss rises from 0.2551 to 0.5908 (+0.3357,
  standard error 0.0026). MRR falls from 0.3878 to 0.1883. KL 0.312.
- **Layer 2 switched off:** loss 0.3522 (+0.0972, SE 0.0013). MRR 0.2913.
  KL 0.091.
- **Layer 3 switched off:** loss 0.3363 (+0.0812, SE 0.0014). MRR 0.3048.
  KL 0.088.

Losing a layer hurts, layer 1 most, but the model keeps working. Without
layer 2 or 3 it still ranks at MRR 0.29–0.30, about three quarters of its
intact performance. That is what a residual connection allows: the stream
still carries the input projection and the other layers' contributions,
so switching off one layer removes a correction, not the representation.

### Results: plain

- **Layer 1 switched off:** loss rises from 0.2944 to 1.7917 (+1.4974,
  SE 0.0049). MRR falls from 0.3381 to 0.0201. KL 1.438.
- **Layer 2 switched off:** loss 2.0028 (+1.7084, SE 0.0053). MRR 0.0178.
  KL 1.655.
- **Layer 3 switched off:** loss 1.8924 (+1.5981, SE 0.0049). MRR 0.0136.
  KL 1.537.

Switching off any one layer destroys the plain model. MRR drops to roughly
twice chance, and the loss rises to about six times its intact value (far
worse than predicting 50% for every edge, which would give 0.69). That is
expected: without a residual, each layer's output *is* the whole
representation, so a layer that says the same thing about every node leaves
every later layer, and the scorer, with nothing to tell nodes apart.

### Reading the two together

The same intervention means different things in the two models. In the
residual model it removes one layer's contribution to a running sum; in the
plain model it removes the representation. Any comparison of recovery
between the architectures has to keep that in mind: recovering 60% of a
catastrophe and recovering 60% of a modest loss are different amounts of
function.

---

## 4. Experiment 2: replacing a whole layer with node type

### What was done

All 256 units of one layer were replaced at once by their category means:
every node gets, in every channel, the average value over nodes with the
same category set. Done for each layer of each model.

### Why

This asks how much of what a layer passes on is just node type. If a layer's
units mostly encode category, as the purity numbers in results.md might
suggest, this replacement should recover most of what the ablation lost.
If it recovers little, the units carry something beyond type, and labels will
have to say what. Because it replaces a whole layer at once, it measures the
layer's function as a whole rather than any single unit's.

### Results: residual + LayerNorm

Each line gives the category replacement first, then the ablation from
experiment 1 for comparison.

- **Layer 1:** loss 0.5676 against 0.5908 ablated; MRR 0.1821 against
  0.1883 ablated. By loss, category recovers 7% of what the ablation lost.
  By MRR it recovers nothing: the MRR is slightly *lower* than with the
  layer switched off (recovery −3%).
- **Layer 2:** loss 0.3949 against 0.3522 ablated; MRR 0.2849 against
  0.2913. Category means are *worse* than switching the layer off, by loss
  (recovery −44%) and by MRR (−7%).
- **Layer 3:** loss 0.3494 against 0.3363 ablated; MRR 0.2984 against
  0.3048. Again worse than switching it off (recovery −16% by loss, −8% by
  MRR).

### Results: plain

- **Layer 1:** loss 1.2772 against 1.7917 ablated; MRR 0.0373 against
  0.0201. By loss, category recovers 34%. By MRR, 5%.
- **Layer 2:** loss 0.9342 against 2.0028 ablated; MRR 0.0266 against
  0.0178. By loss, 63%. By MRR, 3%.
- **Layer 3:** loss 0.9273 against 1.8924 ablated; MRR 0.0154 against
  0.0136. By loss, 60%. By MRR, 1%.

### What the two measures are saying in the plain model

The loss and the MRR disagree sharply here, and the reason is in how the
evaluation is built. The ranking candidates for a triple are drawn from
nodes that actually appear in that relation's role, so they are almost all
the right type already: ranking a disease's treatments means telling one
drug from another, never a drug from a gene. Knowing node type cannot help
with that. The loss, though, also depends on calibration: whether the
model's scores sit in a sensible range. With a layer switched off, the plain
model's scores are wildly miscalibrated (loss 1.8–2.0). Putting node type
back restores much of the calibration, which brings the loss down a long way,
without restoring any ability to rank. So in the plain model, node type
accounts for a large share of a layer's effect on the loss and almost none
of its effect on ranking.

### What is unexplained in the residual model

In the residual model at layers 2 and 3, category means do worse than a
constant. That is not what one would expect from adding information, and it
is not explained yet. Two possibilities, neither tested:

- In the residual model, node type is already in the stream, from the input
  projection. Adding the layer's type-average on top may double-count it,
  pushing the scorer's input somewhere it was never trained on, where a
  constant shifts every node equally and changes nothing about how they
  compare.
- The category averages set all 256 channels jointly to values that no real
  node has: each channel's average is reasonable, but the combination may
  not be. A constant is also an unreal combination, but a uniform one.

The baseline function itself is tested (it reproduces hand-computed group
means, and ignores held-out nodes), so a bug in it is unlikely, but this
needs a direct check before anything is built on it.

---

## 5. Experiment 3: removing weak activations

### What was done

For every unit of one layer, at once, the values closest to that unit's
median were overwritten with the median, leaving only its strongest values
on both poles. "Closest to the median" is measured per unit: for a fraction
f, the f of the 316,952 nodes whose value lies nearest the unit's median are
flattened. Run for f = 0.5, 0.8, 0.9, 0.922, 0.95 and 0.99, for each layer
of each model. At f = 0.9, each unit keeps only its 10% most extreme values,
about 5% at each pole, and says "typical" for everything else.

The fraction 0.922 was included because it is the fraction Goodfire's
follow-up paper ablated in a language model, reporting a 2.9% rise in loss.

### Why

A label is written from a unit's strongest activations: the top and bottom
200 nodes. If the model relies on the unit only at those extremes, a label
can in principle capture everything the unit does. If the model also relies
on small differences among the bulk of nodes, no top-activation label can
capture it, and the replacement test will cap how well any label can do.
This experiment measures that cap before any labels exist. It is the
"weak activations carry information" objection to the Paper 18 claims,
tested directly.

### Results: residual + LayerNorm

Loss change from the intact model's 0.2551, with MRR alongside. A
consistent table, since every row is the same experiment at a different
fraction.

| fraction flattened | layer 1 loss change | layer 1 MRR | layer 2 loss change | layer 2 MRR | layer 3 loss change | layer 3 MRR |
|---|---|---|---|---|---|---|
| 0.5 | +0.0007 (+0.3%) | 0.3861 | +0.0024 (+0.9%) | 0.3862 | +0.0032 (+1.3%) | 0.3844 |
| 0.8 | +0.0180 (+7.1%) | 0.3725 | +0.0157 (+6.2%) | 0.3741 | +0.0142 (+5.6%) | 0.3714 |
| 0.9 | +0.0505 (+19.8%) | 0.3518 | +0.0288 (+11.3%) | 0.3601 | +0.0237 (+9.3%) | 0.3618 |
| 0.922 | +0.0642 (+25.2%) | 0.3409 | +0.0327 (+12.8%) | 0.3575 | +0.0270 (+10.6%) | 0.3566 |
| 0.95 | +0.0924 (+36.2%) | 0.3181 | +0.0400 (+15.7%) | 0.3498 | +0.0371 (+14.6%) | 0.3502 |
| 0.99 | +0.1986 (+77.9%) | 0.2548 | +0.0620 (+24.3%) | 0.3279 | +0.0594 (+23.3%) | 0.3281 |

Intact MRR is 0.3878. The standard errors of the loss changes range from
0.0002 to 0.0019, so every entry is a real effect.

For scale against experiment 1: flattening 99% of layer 1's values costs
+0.1986, against +0.3357 for switching the layer off entirely. Keeping only
each unit's top and bottom half-percent preserves less than half of what
layer 1 contributes.

### Results: plain

Loss change from the intact model's 0.2944. Intact MRR is 0.3381.

| fraction flattened | layer 1 loss change | layer 1 MRR | layer 2 loss change | layer 2 MRR | layer 3 loss change | layer 3 MRR |
|---|---|---|---|---|---|---|
| 0.5 | +0.0114 (+3.9%) | 0.3345 | +0.0224 (+7.6%) | 0.3280 | +0.0600 (+20.4%) | 0.3065 |
| 0.8 | +0.1087 (+36.9%) | 0.3033 | +0.2224 (+75.6%) | 0.2808 | +0.3697 (+125.6%) | 0.2330 |
| 0.9 | +0.2609 (+88.6%) | 0.2709 | +0.4233 (+143.8%) | 0.2436 | +0.5349 (+181.7%) | 0.1996 |
| 0.922 | +0.3202 (+108.8%) | 0.2601 | +0.4885 (+165.9%) | 0.2313 | +0.5821 (+197.8%) | 0.1894 |
| 0.95 | +0.4401 (+149.5%) | 0.2432 | +0.6161 (+209.3%) | 0.2060 | +0.6617 (+224.8%) | 0.1683 |
| 0.99 | +0.8876 (+301.6%) | 0.1016 | +0.9568 (+325.1%) | 0.1068 | +0.9169 (+311.5%) | 0.0650 |

Standard errors range from 0.0003 to 0.0039.

### Measured against each layer's own contribution

The two tables above can't be compared directly, for the reason given in
experiment 1: a plain layer contributes far more to the loss than a residual
layer does, because switching it off is catastrophic. A loss rise of +0.58
is most of what the plain model's layer 3 is worth, while +0.03 is a third of
what the residual model's layer 3 is worth.

To compare them, each weak-activation result can be put as the share of the
layer's contribution it keeps. The layer's contribution is the gap between
the intact model and the layer switched off (experiment 1). Keeping 100%
means flattening the weak values cost nothing; 0% means it was as bad as
switching the whole layer off. This is the recovery measure from section
1.6, with weak-activation flattening as the replacement. It is given by loss
and by MRR separately.

Residual + LayerNorm, share of each layer's contribution kept:

| fraction flattened | layer 1, by loss | layer 1, by MRR | layer 2, by loss | layer 2, by MRR | layer 3, by loss | layer 3, by MRR |
|---|---|---|---|---|---|---|
| 0.5 | 100% | 99% | 98% | 98% | 96% | 96% |
| 0.8 | 95% | 92% | 84% | 86% | 83% | 80% |
| 0.9 | 85% | 82% | 70% | 71% | 71% | 69% |
| 0.922 | 81% | 77% | 66% | 69% | 67% | 62% |
| 0.95 | 72% | 65% | 59% | 61% | 54% | 55% |
| 0.99 | 41% | 33% | 36% | 38% | 27% | 28% |

Plain, share of each layer's contribution kept:

| fraction flattened | layer 1, by loss | layer 1, by MRR | layer 2, by loss | layer 2, by MRR | layer 3, by loss | layer 3, by MRR |
|---|---|---|---|---|---|---|
| 0.5 | 99% | 99% | 99% | 97% | 96% | 90% |
| 0.8 | 93% | 89% | 87% | 82% | 77% | 68% |
| 0.9 | 83% | 79% | 75% | 70% | 67% | 57% |
| 0.922 | 79% | 75% | 71% | 67% | 64% | 54% |
| 0.95 | 71% | 70% | 64% | 59% | 59% | 48% |
| 0.99 | 41% | 26% | 44% | 28% | 43% | 16% |

Measured this way, the two models are much alike. Keeping each unit's
strongest 10% keeps 70–85% of a layer's contribution in the residual model
and 57–83% in the plain model. The clearest difference is at the plain
model's layer 3 by MRR, which loses the most. The large percentage rises in
the plain model's first table come mostly from how much a plain layer is
worth, not from its units relying more on weak values.

### A caution on comparing with Goodfire's 2.9%

The settings differ in ways that matter: a binary link-prediction loss here,
a next-token loss there; median replacement here; GAT channels rather than
transformer neurons; and our layers are 256 units feeding a small network,
not thousands feeding many more layers. The comparison says the two results
are not obviously the same phenomenon, not that one contradicts the other.

---

## 6. Experiment 4: switching off single units

### What was done

Four units, one at a time, were mean-ablated and, separately, replaced by
their category means, with everything else left intact. The units were
chosen only to exercise the code and check timing, not as a sample:

- layer 1, channel 0 and layer 2, channel 0: the first channel of each,
  arbitrary;
- layer 3, channel 173: the residual-run unit whose top nodes are all
  "Cardiolipin Biosynthesis CL(i-...)" pathway variants (results.md §12);
- layer 3, channel 26: the residual-run unit that is triacylglycerol
  pathways at the positive pole and genes at the negative pole (results.md
  §9).

Channel numbers are not shared between the runs: channel 173 of the plain
model is an unrelated unit that happens to have the same index.

### Why

The full sweep will do this for all 768 units of each model, and a unit's
score will be read from these numbers. Before running it, we need to know
how large a single unit's effect is, compared to the noise, so we know which
measure can tell good explanations from bad ones one unit at a time.

### Results: residual + LayerNorm

- **Layer 1, channel 0.** Switched off: loss +0.00021 (SE 0.00005), MRR
  −0.0006, KL 0.00012. Category means: loss +0.00028 (SE 0.00005), KL
  0.00011.
- **Layer 2, channel 0.** Switched off: loss −0.00012 (SE 0.00005), so the
  loss went slightly *down*; MRR −0.0005, KL 0.00012. Category means: the
  same to the precision shown.
- **Layer 3, channel 173 (Cardiolipin).** Switched off: loss −0.00006 (SE
  0.00011), indistinguishable from zero; MRR −0.0012, KL 0.00033. Category
  means: loss +0.00004 (SE 0.00010), KL 0.00028.
- **Layer 3, channel 26 (triacylglycerol versus genes).** Switched off: loss
  +0.00010 (SE 0.00003), MRR −0.0003, KL 0.00003. Category means: loss
  +0.00034 (SE 0.00003), KL 0.00004.

### Results: plain

- **Layer 1, channel 0.** Switched off: loss −0.00046 (SE 0.00006), an
  improvement, eight standard errors from zero; MRR +0.0007; KL 0.00019.
  Category means: loss +0.00009 (SE 0.00005), KL 0.00013.
- **Layer 2, channel 0.** Switched off: loss −0.00024 (SE 0.00003), also an
  improvement; KL 0.00004. Category means: loss −0.00012 (SE 0.00003).
- **Layer 3, channel 173.** Switched off: loss −0.00078 (SE 0.00007), an
  improvement eleven standard errors from zero; MRR +0.0001; KL 0.00017.
  Category means: loss −0.00011 (SE 0.00008).
- **Layer 3, channel 26.** Switched off: loss +0.00080 (SE 0.00022), MRR
  −0.0003, KL 0.00181. Category means: loss +0.00093 (SE 0.00021), KL
  0.00175.

### What these numbers mean for scoring single units

Switching off any one of these units changes the loss by a few ten-thousandths
on a loss of 0.25–0.29, about 0.1%. The standard errors are small enough
that most of these changes are real, but they are tiny, and in several cases
the loss goes *down*. A unit whose removal improves the loss has no
"damage" for an explanation to recover, so the recovery ratio from section
1.6 is meaningless for it. Even where the ratio is defined, the denominator
is so small that it swings wildly: for layer 3 channel 26 in the residual
run, category means come out at −257% by loss.

KL behaves better. It is always positive, it is never the wrong sign, and
it measures what a replacement test should: whether the model behaves the
same, not whether it happens to score better. So single units will be scored
by KL recovery, with loss and MRR reported alongside, and the main test of
whether explanations work will be replacing many units at once (whole
layers, or every labelled unit together), where the effects are large.

---

## 7. Observations

With the experiments set up, here is what they suggest, in order of how
firmly the data supports it.

**Single units barely matter on their own, in both models.** The largest
single-unit effect seen was a KL of 0.0018. Switching off a whole layer of
the residual model costs a KL of about 0.09–0.31; a layer of the plain model
costs about 1.4–1.7. With 256 units per layer, the model is highly
redundant at the level of single units. This is a statement about four
units; the full sweep will say whether it holds for all 768.

**Some single units make the plain model worse.** Three of the four plain
units improved the validation loss when switched off, by up to eleven
standard errors. The plain model was already overfitting by epoch 5, its
best epoch (results.md §7), and these units may be part of how it overfits.
This is a small sample and should be checked across the full sweep.

**In the plain model, node type explains much of a layer's effect on the
loss, and almost none of its effect on ranking.** Category means recover
34–63% of a layer's loss but 1–5% of its MRR. The plain model's layer-3
units are 90% type-pure by their top 100 nodes (results.md §9). This is
consistent with the reading there: that purity reflects how much the plain
model leans on node type, and node type is precisely what cannot rank
candidates that are already the right type. The plain model's units look
clean and do not explain its ranking.

**In the residual model, node type explains nothing a layer passes on.** By
both measures, category means recover nothing at layer 1 and do worse than
a constant at layers 2 and 3. Some of this is the confound from results.md:
type is already in the residual stream, so a layer has no reason to repeat
it. The worse-than-constant result is not understood yet (section 4) and
should be explained before it is used.

**Weak activations carry a substantial part of what layers do, in both
models.** Keeping only each unit's strongest 10% of values, with the rest set
to the median, keeps 70–85% of a layer's contribution in the residual model
and 57–83% in the plain model. Keeping the strongest 1% keeps only 16–44%.
In raw loss the plain model looks far more dependent on weak values (+109% to
+198% at the 92.2% fraction, against +11% to +25%). Most of that difference
comes from a plain layer being worth more, as section 5 shows, not from its
units working differently. This puts a ceiling on any explanation that only
describes the poles: such labels could keep at most about 70–85% of a
layer's function, less at the plain model's layer 3. If channels are to
count as interpretable, explanations will have to describe the graded part
too. For instance, a rule could predict a value that rises with a neighbour
count, rather than give a yes-or-no about the top nodes.

**What this means for the main question.** Nothing here says yet whether
the channels can be explained: no explanation has been tested. What it says
is what an explanation will have to do to pass. It will have to beat node
type, which in the residual model is a low bar and in the plain model a
high bar on loss but a low one on ranking. It will have to capture more
than the top and bottom 200 nodes. And it will mostly be judged in groups,
because single units are too small to measure one at a time except by KL.

---

## 8. What happens next

- The full per-unit sweep, all 768 units of each model with both baselines,
  is running on ASHE. It gives every unit's importance (how much switching
  it off costs) and how much node type alone recovers, unit by unit.
- The worse-than-constant category result in the residual model needs a
  direct check before it is relied on.
- Labelling, and then the dashboards, follow: candidate explanations from
  the top nodes and their neighbourhoods, turned into rules, scored by this
  harness against these baselines.

Reproduction: `replace-units` with `--whole-layers --weak-fractions 0.5 0.8
0.9 0.922 0.95 0.99 --units 1:0 2:0 3:173 3:26`, seed 0, on
`checkpoint_epoch_0012.pt` of the residual run and `checkpoint_epoch_0005.pt`
of the plain run (code at commit `5c7e017`).
