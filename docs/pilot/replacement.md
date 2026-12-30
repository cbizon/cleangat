# Does the model use what the label describes? The calculation

*Supplement to [where-we-are.md](../where-we-are.md), section 9.5. Figure
made by `python -m cleangat.pilot_report`; the numbers come from
`score-labels`. The test itself is described at length in
[replacement-first-look.md](../replacement-first-look.md).*

## The claim

"57 of 66 labels beat their own shuffle. A label recovers about a quarter of
what its unit contributes."

## The idea

A label says what a unit computes. If that is right, we should be able to
delete the unit, put the label's numbers in its place, and have the model
carry on as before.

## What was run

For each of the 66 real channels (33 per model), the model was run four more
times. Each time, that one unit's value at every node was overwritten with
something else, and everything downstream was recomputed.

| Replacement | What goes in the unit's place |
|---|---|
| **Switched off** | the same number at every node: the unit's average |
| **Node type** | the unit's average over nodes of the same type |
| **The label** | the label's prediction: node type plus the rule |
| **The shuffled label** | the label's prediction, attached to the wrong nodes |

**What a shuffle is.** Take the label's prediction. Within each node type,
shuffle which node gets which value. Every gene still gets a value some gene
had, so the type averages and the spread are untouched, but the rule's
information about *which* gene is destroyed. If the label does no better than
this, the rule was not picking out nodes the model cares about. It was only
adding the right amount of variation.

**How "carry on as before" is measured.** The model predicts a probability
for each of 98,550 candidate edges: 20,000 real validation edges and false
ones drawn the way training draws them. The same set is used every time. For each replacement we measure how
far those probabilities moved from the untouched model's, using KL
divergence, averaged over edges. Zero means no change. Bigger means the model
behaves more differently.

**"Beats its shuffle."** For each edge, take the KL with the shuffled label
minus the KL with the label. Average over edges and divide by the standard
error. If that is 3 or more, the label is reliably closer to the real model
than its shuffle.

**"Recovers."** Recovery is 1 − (KL with the replacement ÷ KL when switched
off). 1 means the replacement is as good as the real unit; 0 means it is no
better than switching the unit off.

## The result

![Label against its own shuffle](figures/replacement-shuffle.png)

Each dot is one real channel. Across: how far the model moves with the
shuffled label in place. Up: how far with the label. Below the dashed line,
the label is the better stand-in.

| | Residual + LayerNorm | Plain |
|---|---|---|
| Label reliably closer than its shuffle | 29 of 33 | 28 of 33 |
| No clear difference | 2 | 2 |
| Shuffle reliably closer | 2 | 3 |

Median KL from the untouched model (smaller is better):

| Replacement | Residual + LayerNorm | Plain |
|---|---|---|
| Switched off | 0.000105 | 0.000195 |
| Shuffled label | 0.000094 | 0.000181 |
| Node type | 0.000080 | 0.000167 |
| The label | 0.000071 | 0.000164 |

So, as recovery: the label recovers about 25% and 21% of what switching the
unit off loses; node type alone about 16% and 10%.

## Reading it honestly

- **The label wins often, but by little.** Almost every dot is below the
  line, and almost every dot is very close to it. The label moves the model
  about 10% less than its own shuffle does (median ratio 0.91 and 0.89).
- **Most of the unit is not in the label.** A label leaves the model three
  quarters as disturbed as deleting the unit outright.
- **All of these numbers are tiny.** Switching off one unit of 768 changes
  the model's predictions by about 0.0001 to 0.0002. The model does not
  depend much on any single unit.
- **Five labels are worse than their own shuffle.** Putting the rule's values
  on the right nodes disturbed the model more than putting them on the wrong
  ones. Those labels are wrong in a way that matters to the model.

## What it does and does not show

- The labels point at nodes the model uses, more often than chance would.
- They capture a small part of what a unit does.
- The test was only run on real channels. Fake units were not replaced: an
  untrained network predicts nothing, and replacing a blend means replacing
  a direction, which the code does not do. So this test says nothing about
  real against fake.
- With 11 units per layer replaced together, the picture is uneven: 25% to
  35% recovered in four of six layers, less than nothing in one. The table is
  in [pilot-results.md](../pilot-results.md), section 6.
