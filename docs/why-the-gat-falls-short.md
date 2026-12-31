# Why our GAT falls short

> **Warning, 31 December 2026: the scores of trained models here are wrong.** Training leaked which edges were held out. See [the
> summary](summary.md) for what is and is not affected. The models are being rerun.

*Written 30 December 2026. Follows [what we learned](what-we-learned.md) and
joins the results of two investigations it led to. All terms are defined
here, so it can be read alone. Figures are drawn by
`python -m cleangat.followups` from the investigations' result files.*

*For the two-page version, read [the summary](summary.md).*

## Which GAT this is about

- **"The GAT" here means our original design: a GAT over fixed node
  features.** The features are text on ROBOKOP and random numbers on
  FB15k-237. The model learns how to combine neighbours, but never adjusts an
  individual node's vector.
- **That is not the usual design for this task.** When every node is seen in
  training, message-passing models normally learn a vector for each node as
  well, as [R-GCN](https://arxiv.org/abs/1703.06103) did in 2017. Part 2
  arrives at that design. It calls it a GAT with free vectors.
- **So Part 1 is about the original design only.** Its GATs read fixed random
  vectors or fixed text. Whether a GAT with free vectors ignores twins, or is
  hurt by copies, is being tested.
- **Finding that layers add little is not new either.**
  [Li et al. (2023)](https://arxiv.org/abs/2205.10652) replaced message
  passing with a plain network in three such models, and scores barely
  changed.

## The two questions

The earlier work found that on ROBOKOP our GAT, a message-passing model,
predicts held-out edges no better than a lookup that copies from similar
nodes. It reads fixed node features. Two things needed explaining:

1. **Why does the GAT beat that lookup on FB15k-237, a graph of general
   knowledge, but not on ROBOKOP?** The idea to test: ROBOKOP is full of
   near-identical nodes, and they overwhelm the GAT.
2. **What is DistMult doing right?** It has no message passing and beats
   everything else on every graph, once PrimeKG's undirected edges are ranked
   fairly ([section 6](what-we-learned.md)). The idea to test: message passing is the
   handicap.

## The short version

- **Near-identical nodes explain the lookup's success, not the GAT's
  weakness.** Adding them to FB15k-237 takes the lookup from 0.26 to 0.75.
  The GAT does not use them and drifts down, 0.39 to 0.35.
- **They do harm the GAT, moderately.** Copies that offer nothing to copy
  from still take it from 0.39 to 0.30.
- **Removing them from ROBOKOP does not rescue it.** The GAT with text leads
  the lookup by about 0.03 on what is left. Without text it is behind.
- **DistMult beats our GAT mainly because each node has its own trainable
  vector that starts very small.** Giving the GAT such vectors, the usual design, with DistMult's score,
  takes it from 0.39 to 0.53 on ROBOKOP. Trainable vectors that start large
  do no better than the GAT unless they are trained at a higher rate or
  given the node's text as well.
- **Message passing is a handicap, but the smaller one.** Removing the GAT's
  layers from that improved model takes it from 0.53 to 0.56. Layers also
  cost on FB15k-237 and Hetionet.
- **Text is what the GAT has going for it.** It matters where there is
  nothing to copy. The best model found uses text and trainable vectors, and
  no message passing.

## Terms

**The graph and the task**

- **ROBOKOP** here means our filtered graph: 316,952 nodes, 7,392,256 edges,
  207 relations. That is 6% of the nodes and 8% of the edges of ROBOKOP
  Baseline 1.0.5.
- **FB15k-237** has 14,541 nodes, 310,116 edges and 237 relations.
  **Hetionet** (47,031 nodes, 2,250,197 edges) is used for a few checks.
- **Training edges** are what a model learns from. **Held-out edges** are
  hidden from it and used to score it. They come in two sets, validation and
  test. Numbers here are on validation edges unless they say otherwise.
- **MRR** is the score. For each held-out edge, hide one end and rank the
  true node among 999 others that appear in the same position of the same
  relation, after removing any that are also true. The score is 1 for first
  place, 1/2 for second, and so on, averaged over both ends of every edge.
  Chance on ROBOKOP is about 0.008.

**Similarity**

- A node's **neighbourhood** is its list of training edges, each written as
  (relation, direction, other node).
- The **overlap** of two nodes is the entries both have, divided by the
  entries either has. It runs from 0 to 1.
- A **stand-in** for a held-out edge "S r O" is another node that could be
  swapped in for S or O to give an edge that is in training: S′ with
  "S′ r O", or O′ with "S r O′".
- An edge's **best stand-in overlap** is the highest overlap between any
  stand-in and the node it replaces. It says how close the nearest thing to
  copy from is.
- An edge **has a twin** when that number is at least 0.5. Two nodes are
  twins of each other when their overlap is at least 0.5.
- The **similarity lookup** is not a model and has no training. A candidate
  answer scores the sum of squared overlaps of all stand-ins that support
  it. It is untuned throughout.

**Where a node's vector comes from.** Every model here turns each node into
a list of 256 numbers, its vector, and scores an edge from the two nodes'
vectors and the relation.

- A **text vector** is a language model's embedding of the node's name and
  description (SapBERT). It is an input and never changes. With it go 50
  yes-or-no flags for the node's categories.
- A **fixed random vector** replaces the text with random numbers, drawn once
  and never changed. It tells the model which node this is and nothing more.
  FB15k-237 has no text of this kind, so its GAT uses these.
- A **free vector** also starts random, but it belongs to the model and is
  adjusted in training like any other weight. Each node is moved to wherever
  makes its own edges easiest to predict. A model with free vectors can say
  nothing about a node it was not trained on.
- The **start** is how large a free vector's random numbers are before
  training. A **large start** is a standard normal draw, typical size 1. A
  **small start** is within ±0.0044 on ROBOKOP, about 400 times smaller.

**How a vector is used**

- **Message passing**, or a **layer**: a node's vector is rebuilt from its
  neighbours' vectors. The **GAT** does this three times, weighting
  neighbours by learned attention. A model with **no layers** scores the
  node's own vector directly.
- The **scorer** turns two node vectors and a relation into one number. The
  **MLP scorer** is a small neural network, and is what our GAT uses. The
  **product scorer** multiplies the two vectors and a relation vector number
  by number and adds up the results.
- **DistMult** is free vectors, no layers, and the product scorer. Nothing
  else.

## Part 1. Changing the graphs

Every GAT in this part reads fixed features, not free vectors.

The plan was to make each graph look like the other and watch the GAT's lead
over the lookup, always on the same edges.

### What was done: adding near-copies to FB15k-237

- 10%, 25%, 50% or 100% of the nodes were picked at random. Each got a
  **clone**, a new node with a random 90% of the original's edges.
- If two linked nodes were both cloned, the clones were linked too when both
  kept that edge. So everything a clone is linked to matches something its
  original is linked to.
- A clone got its own unrelated fixed random vector. Only its edges show
  that it resembles its original.
- There were two kinds, trained and scored separately:
  - **Twins** also copy the original's held-out edges, as training edges. If
    "S r O" is held out, the clone S′ usually has "S′ r O" in training. The
    held-out edge now has a close stand-in, as in ROBOKOP. S and O
    themselves are still not linked in training.
  - **Bystanders** copy training edges only. The graph gains just as many
    near-copies, but none of them helps with any held-out edge.
- A new GAT was trained on each graph: residual + LayerNorm version, learning
  rate 0.001, best validation epoch kept. The lookup was run on each graph.
- Every version was scored on the original 17,535 validation edges against
  the original candidates. Clones were never candidates.

### What was done: thinning ROBOKOP

**Thinning** means choosing nodes to leave out, and dropping every edge that
touches them from training, validation and test. A new GAT is then trained
from scratch on what is left. Two methods were used:

- **One node per family at 0.5.** Among nodes with at least 5 training edges,
  any two with overlap of 0.5 or more are linked. Each connected group is a
  family. Only its best-connected member is kept. Members can be linked
  through a chain, so two of them need not be alike directly. Candidate
  pairs were found by hashing and then checked exactly, so a few pairs may
  be missed.
- **No two nodes at 0.3 or more.** Nodes are taken in order, most edges
  first. A node is left out if its overlap with any node already kept is 0.3
  or more. Every pair is compared exactly and there is no minimum number of
  edges. Overlaps are measured before anything is removed, so a few kept
  pairs can end up above 0.3.

| | Nodes left out | Training edges left | Validation edges left | Of those, with a twin |
|---|---|---|---|---|
| Whole graph | 0 | 6,653,118 | 369,519 | 45.2% |
| One node per family at 0.5 | 96,694 | 3,813,423 | 214,584 | 4.7% |
| No two nodes at 0.3 or more | 181,321 | 2,897,362 | 161,322 | 0.1% |

For comparison, 6.6% of FB15k-237's validation edges have a twin.

![Best stand-in overlap of validation edges in five graphs](figures/followup-distributions.png)

Share of validation edges in each tenth of best stand-in overlap. Dark bars
are edges with a twin. Cloning a quarter of FB15k-237 gives it ROBOKOP's
share of twins. Thinning brings ROBOKOP below FB15k-237's.

### What came out: the lookup rises, the GAT does not

![GAT and lookup as nodes are cloned](figures/followup-clones.png)

MRR on the same 17,535 edges in every graph. The number above each pair is
GAT minus lookup.

- **At ROBOKOP's share of twins (45%), the GAT's lead is gone.** It was
  +0.13 and becomes −0.01.
- **That is the lookup rising.** It goes 0.26, 0.32, 0.40, 0.51, 0.75. The
  GAT goes 0.39, 0.40, 0.39, 0.38, 0.35.
- **The GAT leaves the new twins unused.** On edges that a clone gave a
  stand-in, it scores 0.35 to 0.49. The lookup scores 0.59 to 0.75.
- **Bystanders hurt the GAT and leave the lookup alone.** The GAT falls to
  0.30 while the lookup stays at 0.26. Two seeds on the unchanged graph
  differ by only 0.006.

![The GAT by overlap as bystanders are added](figures/followup-bystanders.png)

The bystander graphs only, by each edge's best stand-in overlap in the
original graph. The edges, and what there is to copy, are the same for every
line. Tenths with fewer than 50 edges are left off.

- **The GAT loses its use of partial look-alikes.** Between 0.3 and 0.8
  overlap it falls by 0.16 to 0.29. With every node cloned it is no better than
  the lookup there.
- Edges below 0.2 hardly change.

### What came out: thinning ROBOKOP opens no real lead

![The lookup and two GATs on two thinned graphs](figures/followup-thinned.png)

Within a panel, every point is the same edges against the same candidates.
Left: models trained on the whole graph, and the lookup reading it. Right:
the same on the thinned graph.

- **With text, the GAT leads by 0.028 and 0.033.** On those edges it already
  led by 0.020 and 0.014 before thinning. FB15k-237's lead is 0.127.
- **Without text, the GAT trails the lookup** by 0.028 and 0.024. This is the
  fair comparison with FB15k-237, whose GAT has no text either.
- **Thinning helps the GAT a little**: 0.016 to 0.020 without text, 0.004 to
  0.009 with. Two ROBOKOP seeds differ by about 0.01, so only the first is
  likely to be real.

### Does a node mostly hear from its own copies?

- Copies are rarely linked to each other. They share neighbours, so one
  reaches another in two steps. In the trained ROBOKOP GAT with text,
  attention was multiplied over the last two layers to see where a node's
  input comes from. This was done for 20,000 random nodes.
- **For nodes with 1,000 or more twins, 58% comes from their own twins.** If
  every neighbour counted equally it would be 50%, so most of this is the
  shape of the graph. For nodes with fewer than 10 twins it is under 4%.
- This shows that "passing messages with itself" happens. It does not show
  that it does harm. The bystander result is the evidence of harm, and it is
  from a different graph.

## Part 2. Taking DistMult apart

DistMult and the GAT differ in several ways at once. Here they are changed a
few at a time. Every model was trained on all 6,653,118 ROBOKOP training
edges, with 4 false edges per true one.

### What came out: from the GAT to DistMult

![ROBOKOP models from the GAT to DistMult](figures/followup-ladder.png)

Left: all 369,519 validation edges. Right: the 621 edges with no stand-in, in
a random sample of 30,000. Blue models pass messages and orange ones do not.

- **Changing only the scorer does nothing**: 0.386 to 0.390.
- **Adding free vectors to the text helps**: 0.464.
- **Adding them with a small start and the product scorer helps much more**:
  0.531. The start and the scorer were changed together, so their separate
  effects inside the GAT are not known.
- **Removing the layers helps again**: 0.562. This is the best of these
  models, and scores the same on test edges.
- **Removing the text costs a little overall** (0.543, which is DistMult) and
  a great deal where there is nothing to copy (0.156 against 0.488).

DistMult with 512 numbers per node scores 0.585, so larger vectors help. Size
is not why it wins: with 32 it already beats the GAT, 0.407.

### The start matters, and so does the learning rate

**What was done.** Free vectors alone, with no layers and no text, were
trained for 50 epochs on ROBOKOP with each start, scorer and learning rate.
The learning rate sets how far a vector can move in one training step.

![Start, scorer and learning rate for free vectors](figures/followup-start.png)

- **At the lower rate, a large start is costly for both scorers**: 0.16 for
  the product, 0.13 for the MLP.
- **Free vectors are not enough by themselves.** With a large start and the
  lower rate they score 0.36 to 0.38, no better than the GAT.
- **At the higher rate the start matters little** to the MLP. That would fit
  large vectors simply being slow to move, but we have not tested it.
- **The product scorer leads the MLP** by 0.01 to 0.05 at equal settings.

Every GAT used the lower rate, and no GAT was tried at the higher one.

### Does message passing hurt?

**What was done.** The same model was trained with and without the three GAT
layers, both with small-start free vectors and the product scorer. ROBOKOP's
pair also has text.

![The same model with and without layers, by overlap](figures/followup-layers.png)

MRR by best stand-in overlap: 30,000 sampled validation edges for ROBOKOP,
all of them for FB15k-237.

- **Layers cost on all three graphs tried**: 0.031 on ROBOKOP, 0.058 on
  FB15k-237, and 0.086 on Hetionet, where both are compared at epoch 30.
- **Part of the ROBOKOP gap may be training time.** The model with layers had
  20 epochs and the one without had 50. At epoch 20 they stood at 0.523 and
  0.545, on the 20,000 edges checked after each epoch. So the gap is about
  0.02 at equal epochs, and the model with layers was gaining little by then.
- **The cost is at partial overlap**, from 0.2 to 0.8.
- **Layers help where there is nothing to copy**: 0.60 against 0.49 on
  ROBOKOP edges with no stand-in.
- **The cost only shows when the vectors are well trained.** With large
  starts or the MLP scorer, three layers change FB15k-237 scores by 0.013 or
  less. ROBOKOP's one large-start pair without text is also level (0.361 with
  layers after 20 epochs, 0.360 without after 50, same learning rate).

### The GAT knows more about similarity than it uses

**What was done.** The similarity lookup was rerun with one change: a node's
look-alikes were its nearest nodes by a trained model's vectors, in place of
by overlap.

![Each model beside a lookup that uses its vectors](figures/followup-own-lookup.png)

- **A lookup using the GAT's vectors beats the GAT**, 0.416 to 0.386. The
  GAT's vectors record who resembles whom, but its predictions do not make
  full use of it.
- **DistMult is more than a better similarity measure.** A lookup using its
  vectors reaches 0.456, and DistMult itself 0.543. What the rest comes from
  was not separated.
- The nearest-node lookups were tuned on these same edges, over nine
  settings. That flatters them slightly.

### The GAT does not fit the edges it was trained on

**What was done.** Each model ranked 100,000 edges from its own training set,
in the same way as held-out edges.

![MRR on training and validation edges](figures/followup-fit.png)

- **The GAT scores 0.40 on edges it has already seen.** DistMult scores 0.78.
  So the GAT is not memorising and failing to generalise. It never learned
  its training edges.
- Models that fit their training edges better mostly predict held-out edges
  better too.

### What was ruled out

- **An unfair ranking.** DistMult cannot tell "A r B" from "B r A", and our
  ranking never asks it to. Removing the candidates this would affect moves
  DistMult from 0.543 to 0.546, so it does not explain the lead. It is still
  a real weakness: asked for the direction of an edge, DistMult is at 50% and
  the GAT at 63%.
- **More training.** DistMult passes the GAT's best score in its third epoch.

## Putting the two together

**Beating the lookup is not the same as being good.** FB15k-237 looked like
the graph where the GAT works. But the lookup is weak there because little
can be copied. Against DistMult, the GAT is as far behind on FB15k-237 (0.39
to 0.59) as on ROBOKOP (0.39 to 0.54). It falls short on both. What
differs is the lookup, which ROBOKOP's copies make strong.

**The GAT makes poor use of similarity, and both investigations show it.** It
ignored twins added to FB15k-237. On ROBOKOP it scores below a lookup built
from its own vectors.

**What it loses is the partial look-alike.** Bystander copies and
message-passing layers both do their damage at middling overlap. DistMult's
lead over the GAT is largest there too. It is also where there is most room
to differ, since near-exact copies are easy for every model and edges with
nothing similar are hard for most. One account would fit all of this: message
passing blurs a node into its surroundings, and copies make the surroundings
more alike. **We have not tested that.**

**Text is a separate strength.** It accounts for the GAT's lead on thinned
ROBOKOP and for its high score on edges with no stand-in. It does not need
message passing to be useful, though layers add to it there.

### The two ideas we set out to test

- **"The GAT is overwhelmed by similar nodes": partly right.** Copies harm
  it, and nodes in large families do hear mostly from their copies. But
  taking the copies away gains at most 0.02 on ROBOKOP.
- **"DistMult wins because it does not pass messages": partly right.** Layers
  cost 0.02 to 0.03 on ROBOKOP. Free vectors with the right start and score are worth
  about 0.14.

## What we do not know

- **Why bystander copies hurt the GAT.** One candidate is that training may
  use "S′ r O" as a false edge when "S r O" is held out, which teaches the
  wrong lesson about S. Others are the noise from unrelated random vectors,
  and there being more edges to learn.
- **Why the GAT ignores the added twins.** Their unrelated random vectors may
  be part of it. Clones with free vectors would test that.
- **Whether DistMult would use the added twins.** Only the GAT and the lookup
  were run on the changed graphs.
- **Why a partial look-alike is worth more to the GAT on FB15k-237.** At 0.3
  to 0.4 overlap it scores 0.49 there, and 0.17 on thinned ROBOKOP without
  text. Thinning did not touch this, so question 1 is only half answered.
- **Whether the GAT would do better at a higher learning rate.** The
  free-vector models had two rates to choose from and the GAT had one.
- **Why the GAT cannot fit its training edges.**

## Limits

- One seed per model, except the unchanged FB15k-237 GAT, which has two.
- MRR is against 999 sampled candidates, so it is not comparable with
  published scores.
- The epoch kept was chosen on the validation edges reported here. For the
  main ROBOKOP models, test scores agree to within 0.001.

## Where the detail is

Each investigation has its own page:

- [Changing the graphs](pilot/graph-surgery.md): every dose
  and thinning, including three thinnings not described here.
- [Taking DistMult apart](pilot/distmult.md): vector sizes,
  relation-by-relation results, and the full grid on FB15k-237.
