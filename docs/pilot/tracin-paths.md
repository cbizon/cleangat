# Does TracIn return paths where there is nothing to copy?

*MRR, similarity, near-copy, copying and hidden edge are defined in [the findings](../findings.md).
This follows [What TracIn's top edges point to](tracin.md).*

If RotatE predicts an edge by similarity, TracIn should not return a path, because the
similarity is built from edges TracIn cannot credit. That gives a prediction to test. Take
edges that RotatE gets right. Where a nearly identical node can be copied from, TracIn should
give scattered edges and no path. Where there is nothing to copy, the right answer must rest
on something else, and TracIn should give paths.

**The prediction mostly holds.** With a nearly identical node to copy from, TracIn almost
never returns a path, and the model does not depend on paths. With nothing to copy, TracIn returns
paths more often than chance, and RotatE does depend on them: trained without them, it does clearly
worse. Three things limit this:

- Even with nothing to copy, TracIn returns a path for only 36% of predictions, and much of
  that is because these nodes have few edges to choose from.
- Most of those paths say what the two ends have in common. They do not
  lead from one to the other.
- How scattered the credit is depends on how many edges the nodes have, not on similarity.

## What was done

We took the hidden ROBOKOP edges that RotatE ranks in the top 3 from both ends, against at
least 100 rivals each time. There are 233,273, from the tuning and final edges together. We
grouped them by the similarity of the closest node to copy from and drew 500 from each group.

| Closest node to copy from | Accurate predictions | Commonest relations | Edges of the less connected end* | Of the more connected end* |
|---|---|---|---|---|
| None at all | 3,773 | `subclass_of` 36%, `related_to` 18%, `precedes` 14% | 4 | 9 |
| Under 0.1 | 8,483 | `subclass_of` 33%, `related_to` 24%, `has_part` 9% | 13 | 55 |
| 0.3 to 0.7 | 52,722 | `actively_involved_in` 22%, `expressed_in` 11%, `related_to` 10% | 42 | 557 |
| Over 0.9 | 46,493 | `affects:abundance` 70%, `related_to` 26% | 31 | 13,444 |

*\*Median number of distinct neighbours in training. The other 121,802 predictions fall between groups.*

The groups are very different. The one over 0.9 is nearly all lipids and the genes that act on
them. The one with nothing to copy is mostly small corners of ontologies. So we also made **matched
pairs**: a prediction with similarity under 0.1 (or none), and one from a higher group with the same
relation and about the same number of edges at each end. There are 500 such pairs with the 0.3
to 0.7 group and 257 with the group over 0.9.

**What counts as a path** was written down and committed before any scores were seen:

- *Two steps*, S – x – O. TracIn can see both edges. It returns the path if x is among the
  top ten neighbours at S and also among the top ten at O.
- *Three steps*, S – x – y – O. TracIn cannot see the middle edge. It returns the path if a
  top neighbour at S and one at O are joined by a training edge.

Where an end has fewer than 20 neighbours, we used the top half. Each count is compared with
other neighbours of the same two nodes: equally connected ones, and ones reached by the same
relations.

## Are there paths to find?

![Share of predictions joined by a two-step path in training](figures/tracin-paths-exist.png)

*Blue: the predicted edge. Grey: the same first node with a wrong answer that fits the relation and is
about as well connected. Lines are 95% intervals.*

Yes, for more than half of every group. With nothing to copy, 62% of predictions have a
two-step path and only 11% of wrong answers do, so a path is a strong hint there. Over 0.9
it is a weak one, 52% against 34%.

It also means that 38% of the accurate predictions with nothing to copy have no two-step path
either. No hidden edge has a second edge directly between its ends in training, because
ROBOKOP was split so that all edges between two nodes stay together.

## Does TracIn return them?

![Two-step paths among TracIn's top neighbours](figures/tracin-paths-returned.png)

*Average number of two-step paths made entirely of top neighbours. Left: 500 predictions
from each group. Right: matched pairs.*

TracIn returns at least one two-step path for 36% of predictions with nothing to copy, 23% of
those under 0.1, 8% of those from 0.3 to 0.7, and 0.4% of those over 0.9.

Much of that fall is chance. A node with four edges has a short list, and two short lists
overlap easily. What TracIn adds is the gap between orange and grey. It is 0.17 paths per
prediction with nothing to copy, 0.18 under 0.1, 0.03 in the middle, and none over 0.9.

The gap remains in the matched pairs. It is 0.30 under 0.1 against 0.08 over 0.9 (difference 0.22,
95% interval 0.11 to 0.34), and 0.22 against 0.09 for the middle group (difference 0.13, 0.07 to
0.19).

Relations differ, though. The result comes mainly from `subclass_of`: in its 101 matched pairs, TracIn returns a
path for 40% of predictions under 0.1 and 4% of those over 0.9. `related_to` agrees (17% against
2%, 63 pairs). `has_part` goes the other way (46% against 82%, 28 pairs).

**Does it prefer the edges on paths?** Mildly, in every group. Comparing neighbours that are equally
connected and reached by the same relation, one on a path outscores one that is not 63% to 67%
of the time, where 50% is no preference. This does not depend on similarity. Over 0.9 the
preference is there too, but the few neighbours on paths are buried among thousands that score higher.

**Three-step paths** are no more common than chance at either end of the scale. The top neighbours are joined
2 to 3 points more often than equally connected ones at the low end, and that disappears for
nodes with more than 20 neighbours. Over 0.9 they are joined 8 points less often.

## Is the credit scattered?

![Edges that hold half the credit](figures/tracin-paths-diffuse.png)

*The fewest edges at one end that together hold half of its positive TracIn score.*

As the predictions come, it looks just as expected: two or three edges hold half the credit
when there is nothing to copy, and about 2,300 do over 0.9. But that only reflects how many
edges the nodes have. In the matched pairs the numbers are nearly equal, 48 and 44. In every
group about 30% of an end's edges hold half its credit.

Most of the credit is not at the ends at all. Edges that share only the relation hold 93% of the
total with nothing to copy and 47% over 0.9, spread over tens of thousands of edges.

## Does the model need the paths?

TracIn could favour paths that the model does not use. So we took edges out and trained RotatE
again from scratch. We used 250 predictions from each group, all with a two-step path. In one
version we removed the best-scoring path of each, in another up to ten of them. For comparison
we removed as many of the best-scoring neighbours that are not on a path, and as many random ones.
Each version, and the full graph, was trained three times.

![Change in MRR without the paths](figures/tracin-paths-retraining.png)

*Change in the MRR of those predictions, against RotatE trained on every edge.*

With nothing to copy, the paths matter. Without them the MRR falls by 0.21, from 0.82. Removing
as many other top neighbours costs 0.04, and random ones 0.01. A single path costs 0.14,
against 0.06 for other top neighbours.

The effect fades as similarity rises. Under 0.1, paths cost 0.13 and other top neighbours 0.08.
From 0.3 to 0.7 there is no clear difference (0.12 and 0.14). Over 0.9 both cost 0.03, and the MRR stays
above 0.95.

Two things to keep in mind:

- Removing ten neighbours takes away far more of a small node than of a large one: typically 15%
  of the edges at the two ends with nothing to copy, and 0.1% over 0.9. The comparison to trust
  is between the versions within a group, which cut equally many neighbours. The path
  versions do cut slightly more edges, because some neighbours are joined by two (7.2 against 7.0
  with nothing to copy, 12.5 against 7.9 over 0.9).
- These groups were not matched on relation.

The removal of top neighbours hurts more than random ones in every group. So TracIn does
find edges that matter, whether or not they form a path.

## Do they read as explanations?

Sometimes. We sorted the returned paths by shape after reading some of them, so this part was
not planned.

| Best returned path | Nothing to copy | Under 0.1 |
|---|---|---|
| Both ends have the same kind of edge to x | 125 | 72 |
| x already has the predicted edge, and is a neighbour of the other end | 31 | 37 |
| Anything else | 16 | 4 |
| *Predictions with a returned path, of 500* | *172* | *113* |

**The second kind reads best.** It is the kind of rule
[the findings](../findings.md#4-what-about-edges-with-no-near-copy) describe, where an edge is
passed along to a neighbour.

- *15,16-dihydrobiliverdin is a subclass of bilins.* It is related to biliverdin, and
  biliverdin is a subclass of bilins. These are TracIn's first choices at both ends.
- *ALAS2 is genetically associated with inherited porphyria.* ALAS2 is associated with
  erythropoietic protoporphyria, which is a subclass of inherited porphyria.

**The first kind is likeness again**, this time between the two ends of the prediction
and not between one end and some other node.

- *(S)-chlozolinate is related to (R)-chlozolinate.* Both are subclasses of dichlozolinate,
  and both are parts of chlozolinate. This is reasonable: they are mirror images.
- *A step that moves ATF6B to the nucleus precedes the step that cuts it.* Both occur in the
  cytosol, and both belong to the same pathway. The second fact helps. Neither explains the order.
- *NODAL increases the expression of CRIPTO.* Both genes have the phenotype vomiting. This
  explains nothing.

**Over 0.9 there is nothing to read.** For *APOE affects the abundance of a certain
triglyceride*, the top edges at APOE go to other triglycerides, and those at the triglyceride
come from other lipid genes (P4HB, APOA1, CES1). Its best path, through APOA5, is ranked 1,071st at
APOE. The list of similar nodes is the explanation.

Some accurate predictions with nothing to copy have no readable explanation either. *Beta-lactamase
inhibitors are a subclass of enzyme inhibitors* returns drugs at one end, and kidney injury and
erythromycin at the other.

## What we do not know

- What RotatE uses for the 38% of predictions with nothing to copy and no two-step path.
- Whether this holds outside ROBOKOP, or for DistMult.
- Whether TracIn summed over training would agree. Only RotatE's best epoch was saved.
- Whether the retraining result holds within a single relation.

## Suggested wording for the findings

For section 6, in place of the paragraph that begins "The results fit":

> The results fit. When RotatE gets an edge right and has a nearly identical node to copy from,
> TracIn almost never returns a path (0.4% of predictions), and taking paths out of training
> hurts no more than taking out other edges. When there is nothing to copy, it returns one for
> 36% of predictions, more than chance, and RotatE needs them: without the paths its MRR on
> those edges falls from 0.82 to 0.61, against 0.78 without as many other top edges. Most of these paths
> say what the two ends have in common, and do not lead from one to the other
> ([details](pilot/tracin-paths.md)).

The section's last line could then read: "So for most predictions, a more useful explanation is a
list of the similar nodes behind it and what they share. A path is worth looking for only when
there is no similar node."

## Details

- `cleangat.tracin_paths` chooses the predictions, measures the paths and plans the removals.
  `cleangat.tracin_paths_page` summarises and draws the figures.
  `slurm/hatteras/tracin-paths.sh` has every run.
- Results are in `data/tracin_paths/`. `summary.json` holds every number here and its interval.
- Retrained models used the settings of the original: 50 epochs, learning rate 0.01, best epoch
  kept. Between two full trainings, a prediction's reciprocal rank moves by 0.02 to 0.13 on average,
  so effects are read over 250 predictions and never one at a time.
