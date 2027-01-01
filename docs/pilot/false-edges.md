# How false edges shape a link predictor

*MRR, near-copy, hidden edge and copying are defined in [the findings](../findings.md).*

Link predictors learn from two kinds of example: the true edges in the training data,
and false edges made by swapping one end of a true edge for another node that
appears in the same place of the same relation. We use four false edges for every
true one. This page is about which false edges to make. Everything here was done
with DistMult.

In short: on a graph full of near-copies, never swap a node for its own near-copy.
And never use the hidden edges to decide which made-up edges are allowed.

## 1. Near-copies should not be called false

**What was done.** DistMult was trained on ROBOKOP for 50 epochs twice. In one run false
edges were made as usual. In the other, a node was never swapped for a node whose
similarity to it is 0.5 or more. ROBOKOP has 143 million such pairs. The rule uses
training edges only. Each run was scored at its best epoch on all 369,519 tuning
edges, and the split by near-copy uses 30,000 of them.

**What came out.** The score rises from 0.245 to 0.296, and from 0.245 to 0.297 on the
final edges. All of the gain is on edges with a near-copy, which go from 0.38 to
0.50. Edges without one stay at 0.13. Copying, at 0.374, is still ahead.

**Why it helps.** We used TracIn to credit every training example, true or false, with
the change it made to 1,500 hidden edges' scores. The measure is an edge's lead: its
score less the mean score of its wrong answers. For hidden edges with a near-copy,
the near-copy's true edge adds 23.3 to the lead, by far the largest source. Near-copies'
versions of the edge being called false take 16.1 away again. So the usual way of making
false edges undoes most of what the model learns from near-copies.

It happens often. One epoch makes 26.5 million false edges, and 636,000 of them swap a
node for its near-copy. About four in five of those land on an edge that is true but
hidden.

Our TracIn works inside the training loop, on every step, and follows the scaling that
the Adam optimizer applied. Its credits add up to the real change in each score: the
correlation is above 0.999 in all eight runs. On a small graph every credit matches one
worked out by automatic differentiation.

## 2. Hidden edges must not be protected

It is natural to throw away a made-up edge that turns out to be true. The question is
what counts as true. Checking against the training edges is right. Checking against
all edges, hidden ones included, gives the answers away: hidden edges become the only
missing edges that the model is never told are false.

![DistMult on ROBOKOP under four rules for false edges](figures/distmult-tracin-robokop.png)

*"Shielded" runs check against all edges, hidden ones included. The others check
against training edges only.*

Protecting the hidden edges raises DistMult from 0.245 to 0.543 on ROBOKOP and from 0.262
to 0.591 on FB15k-237. Two tests on FB15k-237 show that this is leakage and not better
training:

- **One model, two hidden sets.** We protected the tuning edges and not the final ones.
  The same model scores 0.570 on the first and 0.245 on the second.
- **Made-up hidden edges.** We replaced the tuning edges with 15,995 made-up ones that
  are true nowhere. Protected, they score 0.195. Not protected, 0.041. There is nothing
  true to learn about them.

Nothing in the training curves gives it away. The leaking model's score on hidden edges
keeps rising for hundreds of epochs, as if it were learning.

## 3. Is this as good as DistMult gets?

![DistMult on FB15k-237 under 18 settings](figures/distmult-tracin-settings.png)

On FB15k-237 we varied the learning rate, a penalty on large numbers, the number of false
edges, the vector size, and whether wrong nodes are drawn from all nodes. Nothing beat
our usual settings by more than 0.005. The best scores 0.267 on tuning edges and 0.262 on
the final ones, level with copying.

Published scores rank against every node in the graph, which is a different test. A model
trained for that test, with wrong nodes drawn from all nodes, scores 0.221 on it.
[Dettmers et al.](https://arxiv.org/abs/1707.01476) list DistMult at 0.241.

## What we do not know

- Whether sparing near-copies helps RotatE, a GAT, or other graphs.
- Whether a cut-off other than 0.5 would do better.
- Whether a different loss, such as scoring every node at once, would change the picture.

## Details

- One seed per run, except the FB15k-237 run without protection, where two seeds both
  score 0.262.
- `cleangat.train` and `cleangat.kge` check false edges against training edges by default.
  `--near-duplicates` takes the list of pairs never to swap, which `cleangat.negatives`
  writes.
- Jobs: `slurm/hatteras/negative-rules.sh`, `distmult-traces.sh` and `distmult-tuning.sh`.
  TracIn is `cleangat.tracin`. Small result files are in `data/distmult_tracin/`.
