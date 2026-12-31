# Why do irrelevant copies hurt DistMult?

*Written 31 December 2026. Follows [the clone experiment](graph-surgery.md)
and Part 1 of [why our GAT falls short](../why-the-gat-falls-short.md). MRR,
overlap, stand-in and twin are defined there. Figures are drawn by
`python -m cleangat.tracin_page`.*

## The answer

FB15k-237 was given clones of its nodes that copy training edges only, so they
offer nothing to copy for any held-out edge. DistMult still fell, from 0.591
to 0.425. We asked why.

**The 0.591 was inflated by a fault in training, and the clones undid part of
that fault.** Training makes false edges by swapping one end of a true edge.
If the result was an edge of any split, held-out ones included, the code threw
it away and drew again. A held-out edge was therefore the only kind of absent
edge that the model was never told is false. After enough epochs the model can
tell which edges were never denied. We say held-out edges were *shielded*.

When only training edges are thrown away, DistMult scores 0.262 on the
unchanged graph and 0.256 with every node cloned. Irrelevant copies then do
almost no harm.

The guess we set out to test was half right. Clones' versions of held-out
edges being called false is what hurts. But it hurts by spoiling the leak, and
not by damaging something the model had properly learned.

## 1. Retraining with different false edges

![DistMult against share of nodes cloned, under different rules for false edges](figures/distmult-tracin-rules.png)

**What was done.** DistMult was retrained from scratch on the unchanged graph
and on the graphs with 10%, 25%, 50% and 100% of nodes cloned. Settings were
those of the earlier runs: 256 numbers per node, Adam at 0.001, 600 epochs,
best epoch by validation. Every point ranks the same 17,535 original
validation edges against the same candidates. Only the false edges changed.
On the left held-out edges are shielded, as in all earlier runs. On the right
they are not. The lines rule out more kinds of false edge on top of that:

- **Clones' versions of held-out edges.** If S r O is held out and S′ is a
  clone of S, S′ r O is never drawn as false. Likewise for O, and for both.
  This uses the held-out edges to make training data. It is a diagnostic and
  can never be a method.
- **Swaps between a node and its clone.** This uses training edges only.
- **Clones' versions of training edges.** The 10% of edges each clone did not
  copy are never called false. This also uses training edges only.
- **Clones that resemble nobody.** A control for having more to learn. The
  far ends of the clones' edges were shuffled within each relation. Every
  node keeps its number of edges, and each relation keeps the same nodes to
  draw false edges from.

**What came out, with held-out edges shielded.**

- Ruling out the clones' versions of held-out edges brings the scores back to
  0.580, 0.575, 0.571 and 0.568. At 100% that recovers 0.143 of the 0.166
  lost and leaves 0.023.
- This recovery flatters the guess. Ruling those edges out also tells the
  model more about which edges are held out.
- The two rules that use training edges only do not help. Never swapping
  clones gives 0.420 at 100%, and sparing the clones' training edges gives
  0.352, which is worse than doing nothing.
- Clones that resemble nobody cost as much as real ones: 0.447 against 0.425
  at 100%. So likeness is not needed to hurt a shielded model.

**What came out without the shield.** The unchanged graph gives 0.262 with
both seeds. Real clones cost 0.006 to 0.008 at every dose. Clones that
resemble nobody cost more, up to 0.031.

## 2. Is it really a leak?

![Shielded and unshielded edges, real and made up](figures/distmult-tracin-shield.png)

A score could also drop without the shield because calling true edges false
damages the model. Two runs on the unchanged graph tell the two apart.

**Made-up edges.** The validation edges were replaced by 15,995 made-up ones,
each a validation edge with one end swapped, true in no split. DistMult was
trained with them shielded and again with them not shielded, and ranked them
as if they were held out. Shielded, they score 0.195. Not shielded, 0.041.
There is nothing true to learn about these edges, so the difference is the
leak.

**One model, two sets.** One model shielded the validation edges and not the
test edges. It scores 0.570 on validation and 0.245 on test. The same vectors
do both, so general damage cannot explain the gap.

## 3. Edge by edge: which held-out edges do the clones hurt?

![Change in reciprocal rank by how many ends of the edge have a clone](figures/distmult-tracin-ends.png)

**What was done.** When only some nodes are cloned, a held-out edge with
neither end cloned has no clone's version that could be called false. We
compared how far each edge fell from the unchanged graph, by how many of its
ends have a clone. All runs here are shielded. Lines are two standard errors.

**What came out.** With half the nodes cloned, edges with neither end cloned
fell by 0.03, with one end by 0.08, and with both by 0.14. With the clones'
versions of held-out edges ruled out, the falls are 0.03, 0.02 and 0.02. So
the extra harm to an edge comes from its own clones' versions being called
false.

The nodes that resemble nobody lower all three groups about equally, by 0.08
to 0.10. That is a different effect, spread over the whole model. We did not
measure its cause. One possibility is that with more nodes to draw, each wrong
answer is called false less often, which would blur the leak.

## 4. What TracIn says

### How it was built

TracIn credits a training edge with the change that each step using it makes
to a prediction. For DistMult only edges that share a node or the relation
with the prediction can earn any. False edges are credited like true ones.
`cleangat.tracin` differs from the paper in three ways:

- It works inside the training loop, on every step. No checkpoints are saved
  and the false edges need no record.
- It credits the score, not the loss, so the credits should add up to the
  final score.
- The models train with sparse Adam. Each coordinate is scaled as Adam scaled
  it at that step. Adam's momentum is not followed: all of an edge's effect is
  credited to the step that drew it.

It was checked in two ways. On a small graph every credit matches one worked
out from autograd, for SGD and for Adam. On the real runs the credits of each
prediction were added up and compared with the real change in its score: the
correlation is above 0.999 and the slope between 0.99 and 1.00, in all eight
runs.

### FB15k-237

![What the lead of held-out edges is made of](figures/distmult-tracin-lead.png)

**What was done.** 1,500 validation edges were traced, with up to two wrong
answers at each end. An edge's *lead* is its score less the mean score of its
wrong answers. The bars split the lead at the best epoch by what earned it,
over the 1,450 edges with a wrong answer to compare with. True and false edges
of the same shape push hard in opposite directions, so their sum is shown. The
two panels have different scales.

**What came out.**

- With the shield, near-duplicates' versions drawn as false take 1.7 off the
  lead when every node is cloned, and add 0.1 on the unchanged graph. That
  change of 1.8 is three quarters of the 2.4 by which the mean lead falls.
- Edge by edge this does not hold. How much an edge lost this way hardly
  goes with how far its rank fell (correlation 0.02). At 25% cloned the mean
  lead even rises by 0.7 while MRR falls. The lead is a loose guide to rank:
  changes in the two correlate at 0.46.
- So TracIn finds the harmful false edges but does not by itself account for
  the drop. The evidence for that is the retraining in sections 1 and 3.
- TracIn credits examples that were used. The shield works by examples that
  were *not* used, so it has no bar of its own.

## 5. ROBOKOP

![DistMult on ROBOKOP under four rules for false edges](figures/distmult-tracin-robokop.png)

**What was done.** DistMult was trained for 50 epochs with and without the
shield. Each was repeated with near-duplicates never swapped for each other:
when a false edge is made from S r O, S is not replaced by a node that
overlaps it by 0.5 or more, and likewise O. There are 143 million such pairs.
The rule reads training edges only, so it can be used honestly. The left panel
ranks each best epoch. The split by twin uses 30,000 validation edges.

**What came out.**

- Without the shield DistMult falls from 0.543 to 0.245, on validation and
  test alike. The lookup scores 0.374.
- The near-duplicate rule raises the honest score to 0.296 (0.297 on test).
  All of the gain is on edges with a twin, 0.38 to 0.50. Edges without one
  stay at 0.13. Two seeds of other ROBOKOP models differ by about 0.01; this
  comparison has one seed.
- With the shield the rule changes nothing (0.544).
- Both honest runs peak at epoch 5 or 6 and then decline.

**How often are near-duplicates called false?** One epoch draws 26.5 million
false edges. Without the shield, 636,000 of them (2.4%) swap a node for a
near-duplicate. With the shield it is 118,000. The other 518,000 or so were
held-out edges: about four in five of these swaps land on an edge that is
true and hidden. Held-out edges of every kind are drawn 1.5 million times an
epoch, about twice each. False edges are drawn to be plausible, so they land
on hidden true ones often.

![What the lead is made of on ROBOKOP](figures/distmult-tracin-robokop-lead.png)

**How much comes from stand-ins?** 1,500 validation edges were traced, 645 of
them with a twin. The panels have different scales.

- Without the shield, edges with a twin gain 23.3 from near-duplicates'
  versions of them in training. They lose 16.1 to near-duplicates' versions
  drawn as false and 4.4 to being drawn as false themselves. The net lead is
  7.5. The stand-ins our overlap measure finds are the largest source by far,
  and the sampler takes most of it back.
- Edges without a twin get nothing from near-duplicates, by definition, and
  end with a lead of 3.5.
- With the shield the loss to near-duplicates drawn as false shrinks to 2.8.

![How often the best edges at the two ends are joined](figures/distmult-tracin-middles.png)

**Do the best edges form paths?** For each prediction S r O we took the five
edges with the most credit at S (to nodes x) and the five at O (from nodes
S′), and counted how many of the 25 pairs of x and S′ are joined by a
training edge. This used the 1,312 predictions with at least ten neighbours
at both ends. We compared random edges at the same nodes, and other edges
whose far ends are about as well connected as those of the best.

- Without the shield, 22% of the best pairs are joined, 19% of equally
  connected ones and 23% of random ones.
- With it, 18%, 17% and 24%.
- So the edges TracIn picks are joined no more often than random ones, and at
  most slightly more than equally connected ones.

## 6. Is 0.26 DistMult's level, or our settings?

![Honest DistMult on FB15k-237 under 18 settings](figures/distmult-tracin-settings.png)

**What was done.** This is a small check and not a search. On the unchanged
graph without the shield, we changed the learning rate, an L2 penalty, the
number of false edges, the vector size, and whether wrong nodes are drawn
uniformly from all nodes. Each ran 150 epochs. The best epoch was picked on
validation edges.

**What came out.**

- Nothing beats the usual settings by more than 0.005. The best is 1,024
  numbers per node, 0.267 on validation and 0.262 on test. A lower rate delays
  the peak and does not raise it. Neither the penalty nor more false edges
  helps. So the decline after epoch 25 is not cured by any of these.
- Published scores rank against every entity, which is a different test. On
  it our model scores 0.061, because it is only taught to tell apart nodes
  that fit the relation. Trained with uniform wrong nodes it scores 0.221
  (Hits@10 0.384). [Dettmers et al.](https://arxiv.org/abs/1707.01476) list
  DistMult at 0.241 (0.419). So our DistMult is a little below that published
  figure, without tuning for it.
- We did not try a different loss, such as scoring all entities at once.

## What this means

- Scores of trained models made before this page were made with the shield, on
  every graph, and cannot be trusted. That includes "DistMult beats
  everything". The lookup is not affected.
- `--negative-filter train` turns the shield off in `cleangat.train` and
  `cleangat.kge`.
- On a graph full of near-duplicates, `--near-duplicates` is worth using. It
  cannot rescue DistMult on ROBOKOP by itself: the lookup is still ahead.

## What remains unknown

- Why nodes that resemble nobody lower a shielded model evenly.
- What makes up the last 0.023 in section 1.
- Whether a wider rule, sparing any edge that a near-duplicate has in
  training, or a lower overlap, would do better on ROBOKOP. Only 0.5 was
  tried.
- Whether the rule helps other models or graphs.
- How far a GAT is inflated by the shield. Only DistMult was run here.

## Limits

- One seed per run, except the unchanged FB15k-237 without the shield.
- The traced runs use `cleangat.kge`, which has a sparse Adam and stops at 200
  epochs. They score 0.589, 0.541 and 0.425 where the runs in section 1 score
  0.591, 0.544 and 0.425.
- The best epoch is chosen on the validation edges that are then scored, as
  everywhere in this project.

## Reproducing it

- `slurm/hatteras/negative-rules.sh`: sections 1 to 3.
- `slurm/hatteras/distmult-traces.sh fb` and `robokop`: sections 4 and 5.
- `slurm/hatteras/distmult-tuning.sh`: section 6, with `cleangat.full_ranking`
  on the best checkpoints.
- `cleangat.tracin_report` turns runs into the small files in
  `data/distmult_tracin/` (not in git). Runs are on Hatteras in
  `~/cleangat/distmult-tracin`, best checkpoints only.
