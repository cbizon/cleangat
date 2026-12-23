# Real channels against fake units: the calculation

*Supplement to [where-we-are.md](../where-we-are.md), section 9.2. Figures
are made by `python -m cleangat.pilot_report`.*

## The claim

"Fake units got explanations about as good as real ones."

## What was compared

Four kinds of unit, per model, pooled over two labelling passes: the pilot
(20 December) and a second pass of 192 units (21 December). Duplicates are
left out, so no unit counts twice.

| Kind | What it is | Units per model |
|---|---|---|
| Real channel | one channel of a trained model | 57 |
| Random blend | a random mix of all 256 channels of one layer of a trained model | 30 |
| Untrained channel | one channel of the same network before training | 30 |
| Type-shuffled | a real channel with its values dealt out again at random among nodes of the same type | 24 |

The type-shuffled unit was added for the second pass. It keeps a channel's
average for each node type and nothing else, so its strongest nodes are a
random draw with that channel's type bias. Nothing should explain it beyond
node type.

Labellers were not told which kind a unit was. How well that held is in
[blinding.md](blinding.md): for 258 of the 282 units here, labellers knew
what kinds of control existed, though not which unit was which.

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

Medians. Rows are kinds of unit, columns are models.

**What the label adds to node type (added R²)**

| Kind of unit | Residual + LayerNorm | Plain | Both |
|---|---|---|---|
| Real channel | 0.070 | 0.079 | 0.075 |
| Random blend | 0.070 | 0.110 | 0.092 |
| Untrained channel | 0.051 | 0.067 | 0.057 |
| Type-shuffled | 0.000 | 0.000 | 0.000 |

**Precision against the strongest 1%, better pole**

| Kind of unit | Residual + LayerNorm | Plain | Both |
|---|---|---|---|
| Real channel | 41% | 42% | 41% |
| Random blend | 26% | 37% | 32% |
| Untrained channel | 34% | 28% | 31% |
| Type-shuffled | 0% | 0% | 0% |

**Precision inside the pole's node types, as a multiple of chance ("lift")**

| Kind of unit | Residual + LayerNorm | Plain | Both |
|---|---|---|---|
| Real channel | 14 | 12 | 13 |
| Random blend | 13 | 16 | 14 |
| Untrained channel | 15 | 13 | 14 |
| Type-shuffled | 1 | 1 | 1 |

## Is the similarity driven by a few lucky units?

No. Look at the dots, not the lines.

- **Random blends and untrained channels sit inside the cloud of real
  channels** on all three measures, in both models. Each group is spread over
  the same range; no handful of units is pulling a median.
- **Type-shuffled units are all at the floor.** Every one of the 48 is at
  exactly zero added R², because no labeller wrote a rule for any of them.

## How sure is this

**Rank test** (Mann-Whitney). Pick one real unit and one fake unit at random;
how often is the real one higher? 50% means no difference.

| Comparison | Measure | Residual + LayerNorm | Plain | Both |
|---|---|---|---|---|
| Real vs random blend | Added R² | 50% (p = 1.00) | 45% (p = 0.40) | 47% (p = 0.54) |
| Real vs random blend | Precision | 66% (p = 0.01) | 52% (p = 0.82) | 59% (p = 0.05) |
| Real vs random blend | Lift | 55% (p = 0.47) | 47% (p = 0.67) | 51% (p = 0.78) |
| Real vs untrained | Added R² | 60% (p = 0.12) | 53% (p = 0.61) | 56% (p = 0.16) |
| Real vs untrained | Precision | 56% (p = 0.37) | 65% (p = 0.02) | 61% (p = 0.02) |
| Real vs untrained | Lift | 48% (p = 0.79) | 56% (p = 0.32) | 52% (p = 0.66) |
| Real vs type-shuffled | all three | 100% | 100% | 100% |

That is 18 tests against blends and untrained channels. With no real
differences, about one would come out below 0.05 by chance. Four did, all on
raw precision.

**What changed from the pilot alone.** With 6 fake units a group, the pilot
hinted that untrained channels fit worse than real ones (71%, p = 0.02). With
30 a group that has faded to 56% (p = 0.16). The pilot showed nothing on
precision; the pooled data show a small edge for real channels.

## What it does and does not show

- **The method can tell structure from no structure.** Type-shuffled units
  got no rule 48 times out of 48 and score zero. Labellers do not invent a
  pattern for nodes that have nothing in common, and the scoring does not
  reward nothing.
- **On fit, a real channel is no better explained than a random blend of
  channels or a channel of an untrained network.**
- **On raw precision, real channels have a small edge**, about 10 points.
  It disappears when precision is measured inside node types, so it mostly
  reflects which node types a pole holds. Precision also depends on how a
  rule happens to be written (see the note below), so this is the weaker of
  the two measures.
- **Labellers cannot tell the kinds apart.** In the second pass they guessed
  "control" for 4 of the 96 blends and untrained channels, and for 1 of the
  48 real channels. They called 47 of the 96 `feature`, against 18 of the 48
  real channels.
- **This does not say the layers are uninterpretable.** It says that what
  labellers can explain is not specific to a trained channel. The reason is
  in [directions.md](directions.md): a layer's 256 channels amount to a dozen
  or a few dozen directions, a channel is a mix of them like any blend, and
  much of that structure is there before training.

## Known weakness of the precision measure

A pole's precision is judged on the nodes its rule "points at": those whose
fitted contribution towards the pole is above zero. Which nodes those are
depends on where a term's zero sits. Two rules that differ only by a constant
fit identically, since node type's free average absorbs the constant, but can
be judged on very different sets of nodes. One labeller showed 29.1% and
16.0% for the same rule written two ways. Added R² does not have this
problem.

## Related pages

- [Is a unit's strongest 200 different from 200 random nodes?](strongest-against-random.md)
- [What an untrained channel is](untrained-channels.md)
- [Worked examples](examples.md)
- [How well the blinding held](blinding.md)
- [What a layer's 256 channels amount to](directions.md)
- [Every rule, with what it uses](rule-kinds.md)
