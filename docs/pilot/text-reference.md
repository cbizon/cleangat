# How much of a unit is in the text? The calculation

*Supplement to [where-we-are.md](../where-we-are.md), section 9.4. Figure
made by `python -m cleangat.pilot_report`; the numbers come from
`score-labels`.*

## The claim

"The text yardstick explains about 60% of a typical unit. The labels explain
about 30%."

## Background

Every node enters the model with a SapBERT embedding: 768 numbers that
summarise its name and description. Rules are not allowed to use those
numbers. This page measures what that restriction leaves out.

## What was run

For each of the 90 units (duplicates left out), four predictions of the
unit's value at every node. Each is fitted on the half of the nodes the
labeller saw and scored on the other half.

1. **Node type alone.** Predict a node's value as the average of the unit
   over nodes of its type.
2. **The label.** Node type, plus the rule's terms with fitted weights.
3. **The text reference.** Node type, plus a weighted sum of the node's 768
   text numbers. The 768 weights are fitted by least squares (with a very
   small ridge term so the arithmetic is stable). This is a *linear probe*:
   the simplest possible formula from the text to the unit.
4. **The label, then text.** Take what the label leaves unexplained, and fit
   the same text formula to that remainder.

The score for each is **R²**: the share of the unit's node-to-node variation
on held-out nodes that the prediction accounts for. 0 is nothing; 1 is
everything.

The text reference uses only the node's *own* text, not its neighbours'.

## The result

![Text against label](figures/text-reference.png)

Left: each dot is one unit. Across is the label's R², up is the text
reference's. Every dot is above the dashed line, so text beats the label on
every unit.

Right: one bar per unit. Grey is what node type explains, blue is what the
label adds, orange is what text adds after the label.

Medians over the 90 units:

| Prediction | R² on held-out nodes |
|---|---|
| Node type alone | 0.17 |
| The label (type + rule) | 0.33 |
| The text reference (type + text) | 0.61 |
| The label, then text | 0.62 |

- The text reference beats the label on **all 90 units**.
- Adding text after the label always helps by at least 0.05.
- Adding the label to text barely helps: 0.61 to 0.62. Nearly everything the
  rules capture is also readable from the text.

By kind of unit (median text-reference R²):

| | Layer 1 | Layer 2 | Layer 3 |
|---|---|---|---|
| Real channels | 0.64 | 0.62 | 0.58 |
| Random blends | 0.60 | 0.64 | 0.56 |
| Untrained channels | 0.53 | 0.58 | 0.68 |

Fake units are as readable from text as real ones.

## What it does and does not show

- **About 60% of a typical unit is a simple function of the node's own
  text.** Rules reach about half of that.
- **A probe is not an explanation.** It says the information is there in the
  text. It does not say what the unit is about. That is the reason rules
  were not allowed to use it.
- **It does not show the units ignore the graph.** The reference uses only a
  node's own text. Neighbours' text, which is what the graph layers add, is
  not in it. The remaining 40% could be graph structure, neighbours' text, or
  noise; this measurement cannot say which.
- **It explains the fake-unit result in part.** An untrained network is a
  random function of the same text (see
  [what an untrained channel is](untrained-channels.md)), so of course text
  explains it.
- **It makes the verdict `text` nearly useless as built.** The automatic
  verdict calls a pole `text` when text adds enough to the label. Text adds
  to every label.
