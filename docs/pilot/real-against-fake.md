# Real channels against fake units: the calculation

*Supplement to [where-we-are.md](../where-we-are.md), section 9.2. Figures
are made by `python -m cleangat.pilot_report`.*

## The claim

"Fake units got explanations about as good as real ones."

## What was compared

Three kinds of unit, per model. Duplicates are left out, so no unit counts
twice.

| Kind | What it is | Units per model |
|---|---|---|
| Real channel | one channel of a trained model | 33 |
| Random blend | a random mix of all 256 channels of one layer of a trained model | 6 |
| Untrained channel | one channel of the same network before training | 6 |

Every unit was labelled by an agent that did not know which kind it had.

## What a rule produces

A rule is not a yes-or-no test. Each *term* of a rule gives one number at
every node. Some terms are yes-or-no and give 0 or 1 ("is a small molecule").
Others are graded and give a count ("how many genes affect this node's
transport"). A label has up to three terms per pole.

The label's **prediction** for a node is:

> the average of the unit over nodes of that node's type
> + a fitted weight × term 1 + a fitted weight × term 2 + ...

The weights are fitted by least squares on the half of the nodes the labeller
saw. So a prediction is a continuous number, though with yes-or-no terms it
takes only a few distinct values.

## The three measures

All are computed on the half of the nodes the labeller never saw.

1. **What the label adds to node type (added R²).** R² is the share of the
   unit's node-to-node variation that a prediction accounts for. Compute it
   for the full prediction, compute it again using node type alone, and
   subtract. Zero means the rule adds nothing to knowing the node's type.
2. **Precision against the strongest 1%.** Take the 1% of held-out nodes
   where the unit is strongest towards a pole (about 1,580 nodes). Rank the
   held-out nodes by the rule's own value. Take the rule's top picks, as many
   as the target holds, or as many as the rule names if fewer. Precision is
   the share of those picks that are in the target. Chance is 1%. The figure
   shows each unit's better pole.
3. **Precision inside the node types, as a multiple of chance ("lift").** The
   same, but done separately inside each node type that holds at least 20% of
   the target, and divided by what chance would give inside that type. A rule
   that only says "it's a pathway" scores 1 here.

## The result

![Distributions by kind of unit](figures/real-against-fake.png)

Each dot is one unit; the black line is the group's median.

Medians:

| | Residual + LayerNorm | | | Plain | | |
|---|---|---|---|---|---|---|
| | Real | Blend | Untrained | Real | Blend | Untrained |
| Added R² | 0.08 | 0.09 | 0.02 | 0.14 | 0.13 | 0.07 |
| Precision | 44% | 23% | 38% | 41% | 36% | 36% |
| Lift | 10 | 21 | 15 | 14 | 10 | 30 |

## Is the similarity driven by a few lucky units?

Look at the dots, not the lines.

- **Random blends sit inside the cloud of real channels** on all three
  measures, in both models. There is no sign that a few lucky blends are
  pulling a median up: the six are spread across the same range as the 33.
  One plain-model blend is the best-fitted unit in the whole pilot (added R²
  0.63).
- **Untrained channels are bunched low on added R².** In the residual model
  five of six are below 0.06, under the real channels' median; in the plain
  model all six are at or below 0.10. This is the one place the kinds
  separate by eye, and it is not a matter of one or two units.
- **On precision and lift, untrained channels are not low.** They spread
  across the same range as real channels.

## How sure is any of this

Two checks.

**Bootstrap interval on the difference of medians** (resample each group with
replacement 2,000 times, recompute the difference; 95% interval):

| Model | Fake kind | Added R², real minus fake | Lift, real minus fake |
|---|---|---|---|
| Residual | blend | −0.010 [−0.168, +0.045] | −11.1 [−25.3, +5.6] |
| Residual | untrained | +0.057 [−0.012, +0.099] | −4.6 [−15.6, +5.0] |
| Plain | blend | +0.007 [−0.261, +0.144] | +4.3 [−12.3, +10.0] |
| Plain | untrained | +0.071 [−0.010, +0.152] | −16.0 [−30.4, +8.1] |

Every interval includes zero.

**Rank test** (Mann-Whitney). It asks: pick one real unit and one fake unit
at random; how often is the real one higher? 50% means no difference.

| Measure | Fake kind | Residual | Plain | Both models pooled |
|---|---|---|---|---|
| Added R² | blend | 44% (p = 0.66) | 53% (p = 0.84) | 49% (p = 0.96) |
| Added R² | untrained | **78% (p = 0.03)** | 66% (p = 0.24) | **71% (p = 0.02)** |
| Precision | blend | 56% (p = 0.66) | 54% (p = 0.81) | 56% (p = 0.53) |
| Precision | untrained | 59% (p = 0.51) | 46% (p = 0.81) | 53% (p = 0.77) |
| Lift | blend | 38% (p = 0.39) | 59% (p = 0.53) | 48% (p = 0.87) |
| Lift | untrained | 44% (p = 0.66) | 42% (p = 0.56) | 42% (p = 0.36) |

That is 18 tests. With no real differences anywhere, about one would come out
below 0.05 by chance. Two did, both on the same comparison.

## What it does and does not show

- **Random blends: no difference from real channels on anything.** A real
  unit beats a blend about half the time on every measure.
- **Untrained channels: probably lower on fit, not on precision.** A real
  channel has the higher added R² about 71% of the time. That is modest
  evidence, from 12 untrained units, and it would not survive a strict
  correction for running 18 tests.
- **A labeller will write a confident, checkable rule for a fake unit**, and
  the rule will score as well on precision as one written for a real unit.
- The pilot was too small to say more. Section 10 of the main document
  proposes more fake units.

## Related pages

- [Is a unit's strongest 200 different from 200 random nodes?](strongest-against-random.md)
- [What an untrained channel is](untrained-channels.md)
- [Worked examples](examples.md)
