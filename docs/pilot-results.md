# The labelling pilot: results

*Labelled and scored 20 December 2026. The design is in
[labelling-strategy.md](labelling-strategy.md); the instructions labellers
worked from are in [labelling-guide.md](labelling-guide.md). No thresholds
have been set from this pilot yet, so there are no computed verdicts here.*

*A second pass of 192 units followed on 21 December. Its results, pooled with
these, are in [where-we-are.md](where-we-are.md) section 9 and
[pilot/real-against-fake.md](pilot/real-against-fake.md). Two statements
below were overtaken by it: blinding was only partial
([pilot/blinding.md](pilot/blinding.md)), and the hint that untrained
channels fit worse than real ones did not hold with more units.*

---

## 1. Summary

- The pipeline ran end to end: 98 blind units labelled, every score
  computed, both models put through replacement.
- **Null units labelled about as well as real channels.** No comparison
  between channels and either kind of null excludes zero. There were only 6
  nulls per group, so this is "no difference seen", not "no difference".
- **The controls worked.** Labellers could not tell the models apart or spot
  a null, and precision on held-out nodes matched precision on the nodes they
  pruned on.
- **A linear probe on the node's text explains twice what the labels do**, on
  every unit, nulls included.
- **Labels recover about a quarter of what a unit does** in the model, and
  beat their own shuffle on 57 of 66 units.
- The pilot found two tool faults, fixed during it, and several design
  questions that need a decision before a full pass (section 7).

## 2. What was run

**Units.** 98 rows of a blind store built with seed 20261220:

| Kind | Per model | Total |
|---|---|---|
| Real channel (11 per layer) | 33 | 66 |
| Rotated direction (2 per layer) | 6 | 12 |
| Random-initialisation channel (2 per layer) | 6 | 12 |
| Duplicate of a real channel | 2 plain, 6 residual | 8 |

Four duplicates were shown the same half of the nodes as their original and
four the complementary half. The draw put six of the eight on the residual
model.

**Labelling.** 13 batches, four agents at a time, all on Opus 5.5, at commit
2096102. Each agent read only the guide, its own dossiers and its own label
files.

**Scoring.** `score-labels` on ASHE, once per model, at the same commit. The
parts that need no model came out identical in the two runs.

### What did not go to plan

- **A first pass was set aside.** Batches 1 to 4 were first labelled by
  Fable 5.2. They are kept in `data/labels/pilot-archive/` and not used: the
  tool then had a fault (below), and the rest was to be labelled by a
  different model.
- **Two tool faults were found and fixed mid-pilot**, then the whole pilot
  was relabelled on the fixed tool:
  - Per-term precision read 0% for every negative-pole term, in `check` and
    `suggest`. A term was ranked by its value times the pole's sign, so no
    negative term pointed at its pole. The fault predates this pilot. All
    four first-pass labellers reported it.
  - Dossiers printed node counts taken on the half of the nodes shown. The
    halves differ (158,909 and 158,043 nodes), so a duplicate shown the
    complementary half stood out from its batch. One first-pass labeller
    noticed. Counts of graph facts are now taken over every node.
- **Safeguards stopped three of the 13 batches** (2, 5 and 8) on a biology
  flag. Finished labels were kept, and the seven units left unfinished were
  labelled one agent per unit, also on Opus 5.5. None of those was stopped.
  Batches 2, 5 and 8 sent no fault report.
- **Usage limits interrupted the run twice.** Agents were resumed where they
  stopped; no unit was labelled twice.
- **Dossiers are 50,000 to 68,000 tokens**, not the 20,000 the strategy doc
  says. Showing all 200 nodes per pole with full descriptions is most of it.

`data/labels/pilot-key/labellers.json` records how each unit was labelled.

## 3. Channels against nulls

Medians over units, duplicates left out.

| Kind | Model | n | Type-only R² | Added R² | Held-out precision | Within-type lift | Called `feature` by its labeller |
|---|---|---|---|---|---|---|---|
| Real channel | plain | 33 | 0.175 | +0.141 | 41% | 14 | 15 |
| Real channel | residual | 33 | 0.174 | +0.077 | 44% | 10 | 22 |
| Rotated | plain | 6 | 0.239 | +0.134 | 36% | 10 | 4 |
| Rotated | residual | 6 | 0.151 | +0.087 | 23% | 21 | 5 |
| Random-init | plain | 6 | 0.324 | +0.070 | 36% | 30 | 6 |
| Random-init | residual | 6 | 0.147 | +0.019 | 38% | 15 | 2 |

Held-out precision is a unit's better pole at the 1% target. Lift is that
precision inside the pole's dominant types, over its base rate there.

Differences, channels minus null, with 95% bootstrap intervals on the
difference of medians:

| Model | Null | Added R² | Within-type lift |
|---|---|---|---|
| plain | rotated | +0.007 [−0.261, +0.144] | +4.3 [−12.3, +10.0] |
| plain | random-init | +0.071 [−0.010, +0.152] | −16.0 [−30.4, +8.1] |
| residual | rotated | −0.010 [−0.168, +0.045] | −11.1 [−25.3, +5.6] |
| residual | random-init | +0.057 [−0.012, +0.099] | −4.6 [−15.6, +5.0] |

- All eight intervals include zero.
- The nearest thing to a signal is added R² against random-initialisation
  channels, positive for both models and just short of excluding zero.
- Precision does not favour real channels in any comparison. In three of
  four the nulls score higher.
- Labellers called 17 of the 24 nulls `feature`, against 37 of the 66 real
  channels.

**Against the readings fixed in advance** (strategy, section 6.3): the
outcome is "no difference seen" on both contrasts, at a sample size the
strategy says cannot show anything but a large difference. So neither "the
channel basis is not special" nor "the feature rate is a property of the
graph" is established. What can be said: nothing here supports the opposite,
and untrained channels pass the precision gate as readily as trained ones.
If that holds with more nulls, precision cannot be the evidence that a
trained channel computes something.

## 4. Did the controls work?

- **Blinding held.** Model guesses were 49 right of 98, exactly chance. No
  labeller guessed any unit to be a control: not one of the 24 nulls, and not
  one real channel. After the dossier fix, no labeller flagged a
  complementary-half unit.
- **Pruning on precision did not overfit.** Per pole, median precision is
  24.9% on the held-out half and 24.8% on the fitting half, with a median gap
  of zero.
- **Duplicates agree moderately.** The correlation between what two labels
  add to type is a median 0.75 for pairs shown the same dossier and 0.69 for
  pairs shown complementary halves. Four pairs each, ranging from 0.41 to
  0.97. Too few to say the arms differ.

## 5. What the other measures show

185 of 196 poles have a rule.

- **Rules describe broad populations, not extremes.** Median precision per
  pole is 4% against the strongest 0.1%, 25% against 1% and 50% against 5%.
- **Text explains twice what the labels do.** The SapBERT probe's median
  held-out R² is 0.60; the labels' is 0.30; label then probe is 0.62. The
  probe adds at least 0.05 to the label on all 98 units. Under the verdict
  logic as built, every pole that fails on precision would be called `text`
  at any threshold near that.
- **Blocks.** 73 poles have 60% or more of their target in one source
  vocabulary. The sources that most often lead a pole are PUBCHEM.COMPOUND
  (56), SMPDB (38) and CHEBI (34). With the dominant source removed, 181
  poles are still testable and 133 of them score at least three times their
  base rate.
- **The source split tested about half the poles.** 99 of 185 were testable.
  On those, the label adds a median 0.091 R² inside the held-out source,
  about what the random split gives (0.082); 69 add more than 0.02 and 9
  add less than nothing. The other 86 could not be tested because nothing
  outside the source informs the rule's slope.
- **Within type.** 183 poles have a type holding 20% of the target. Median
  lift is 7; 40 poles are below 3.

### Saturated poles

Three units have a pole that sits on a plateau, all on the triacylglycerol
series: about 7,000 nodes at nearly the same value, of which the "strongest
1%" is an arbitrary 1,589. Precision at 1% is capped there whatever the rule.
The 5% target shows it:

| Unit | Pole | Recall | Precision at 1% | Precision at 5% |
|---|---|---|---|---|
| 2:11 | positive | 93.0% | 30% | 98% |
| 2:27 | negative | 98.9% | 16% | 88% |
| 3:4 | positive | 99.7% | 22% | 99% |

A saturated pole can be detected from the dossier's own quantiles: the 1%
and 0.1% quantiles nearly coincide.

## 6. Replacement

Real channels only, 33 per model. Null units and duplicates are not replaced.

| | Residual | Plain |
|---|---|---|
| Ablation KL, median | 0.00010 | 0.00020 |
| KL recovery, node type | 0.16 | 0.10 |
| KL recovery, label | 0.25 | 0.22 |
| KL recovery, shuffled label | 0.13 | 0.08 |
| Label beats its shuffle (paired, z ≥ 3) | 29 of 33 | 28 of 33 |
| Label worse than its shuffle (z ≤ −3) | 2 | 3 |
| Label closer to the model than node type | 29 of 33 | 26 of 33 |

- Single units barely move the model, as in the first look.
- A label does better than the same values on the wrong nodes for 57 of 66
  units, so the labels are picking out nodes the model uses.
- They recover about a quarter of the unit's effect, against a sixth to a
  tenth for node type alone.

All 11 labelled units of a layer replaced together:

| Model | Layer | KL recovery: type | label | shuffled | Loss recovery: label |
|---|---|---|---|---|---|
| residual | 1 | +0.07 | −0.09 | +0.06 | −0.92 |
| residual | 2 | +0.19 | +0.30 | +0.10 | −0.10 |
| residual | 3 | +0.12 | +0.26 | −0.01 | −0.15 |
| plain | 1 | +0.04 | +0.35 | +0.10 | +0.03 |
| plain | 2 | +0.09 | +0.25 | +0.03 | −0.10 |
| plain | 3 | +0.01 | +0.05 | −0.10 | −2.55 |

- By KL, labels recover 25% to 35% in four of six cases, do worse than
  switching the units off at residual layer 1, and recover almost nothing at
  plain layer 3.
- By loss, labels are worse than switching the units off in five of six
  cases. The first look found the same of category means and discussed why
  (replacement-first-look.md, section 4).
- 11 of 256 units is a small part of a layer; ablation KL for the group is
  0.001 to 0.004.

## 7. What the labellers reported

Ten of 13 batches and all seven single-unit agents sent a report. Items
marked *(first pass)* come from the four archived Fable 5.2 batches, which
read the same guide.

### Design questions that need a decision

- **Graded slope against precision.** The guide says both "prefer graded
  rules" and "prune on precision". One slope (small molecules by how many
  genes affect their transport or abundance) recurs across the pilot,
  carries most of the R², and ranks hubs at the top. On 3:16 the pole reads
  7.6% precision and fit 0.454 with it, 21.8% and 0.250 without. Labellers
  resolved it both ways, which adds noise to precision and to R² that is not
  about the units.
- **Name patterns inside neighbour predicates.** Several of the sharpest
  terms count neighbours whose names match a list of genes (CHRM1-5,
  FGFR1-4, JAK1/2/3, PRKC). The guide discourages name lists and does not
  cover this. Two labellers asked for a ruling.
- **Name patterns for lipid series.** The SMPDB cardiolipin and
  triacylglycerol series and the lipid species they involve lead a pole in a
  large share of units, and at layer 3 the precise rules pick a subset by
  acyl-chain text such as `CL(i-12:0/a-21:0`. These score up to 100% alone.
  Labellers read them as series membership, not structure. On 3:31 both
  poles are naming series and the label adds +0.632 R².
- **Saturated poles** (section 5): precision at 1% is not meaningful there.
- **The anchor atom.** At one hop from a gene it was among the sharpest
  terms (MC4R 97.9% on 330 nodes; JAK family 59.5%). At two hops it failed
  even from modest anchors (a GO term of degree 63 gave 2.8%; cerebral
  cortex 3.9%). No evidence yet on whether it lets nulls pass.
- **Limits.** The 8-atom limit bit on an `or` of ontology roots four times.
  The 3-term limit forced one merge of unrelated themes *(first pass)*.
- **No verdict fits a sharp sliver.** A precise term that reaches a small
  part of a diffuse pole was marked `feature` on 3:5 (13.2% precision, 8.9%
  recall) and `block` on 3:14 (77.7%, 4.6%).

### Guide and tool fixes, none blocking

- `check` prints "at best N%" with N equal to recall even when the rule
  names fewer nodes than a full pole, so a precision can print above its own
  bound (100.0% beside "at best 36.6%"). Display only.
- `--stamp` prints no confirmation. Three batches reported it.
- A pole's headline can fall below its best term's, and moves by about half
  a point when only the other pole changes, because both poles are fitted
  together. Correct, but the guide does not say so.
- The guide's advice to cap a count with `min` backfires when a whole series
  sits at the cap: hubs get the same value and are predicted wildly wrong.
- `descendant_of` under-covers the lipid series: only 395 triacylglycerol
  nodes sit under the ChEBI root.
- The dossier's type-only R² is held-out and `check`'s is on the fitting
  half; the guide does not say why they differ.
- "Strongest 1%" in the dossier reads as 1% of the graph; it is 1% of the
  half shown.
- The guide names `data/.../edge_types.json` for edge names; `label-tool
  vocab` is what labellers should use.
- `lookup` prints nothing for a text search with no match *(first pass)*.
- Labels are written to one shared directory, so blinding between labellers
  rests on instructions.
- With four agents running, a `label-tool` call took one to three minutes or
  more, and several were pushed to the background by the harness.

## 8. What this pilot cannot say

- **Channels against nulls is underpowered.** Six nulls per group.
- **One labeller model.** Everything is Opus 5.5. The archived first pass is
  a second labelling of 32 units by another model, made with a faulty tool.
- **Eight duplicate pairs**, six of them on one model.
- **No thresholds, so no computed verdicts.** The verdict counts here are the
  labellers' own.
- **Replacement covers 11 units per layer**, and not the null units at all.
- **One training run per architecture**, as before.

## 9. Where the data is

All under `data/`, which is not in git.

- `data/labels/pilot/blind/`: the blind store.
- `data/labels/pilot/dossiers/`, `data/labels/pilot/labels/`: what labellers
  read and wrote.
- `data/labels/pilot-key/key.json`: what each row was.
- `data/labels/pilot-key/labellers.json`: how each unit was labelled.
- `data/labels/pilot-key/scores_plain.json`,
  `scores_residual_layernorm.json`: the scores. The two differ only in
  `replacement`, `layers_together` and `reference`.
- `data/labels/pilot-archive/`: the first pass, with a note.
