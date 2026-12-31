# Summary: what link prediction on ROBOKOP is really doing

> **Warning, 31 December 2026: the scores of trained models here are wrong.**
> Training discarded any made-up false edge that was really true, and checked
> against all edges, including the hidden ones used for testing. So hidden
> edges were never used as false examples, and a model could learn which
> edges were hidden. With this fixed, DistMult's validation MRR on FB15k-237
> falls from 0.591 to 0.263, the same as the lookup that has no model.
>
> - **Do not rely on** any score of a GAT, DistMult, RotatE or other trained
>   model, or on conclusions that compare them. The models are being rerun.
> - **Not affected:** how many look-alikes each graph has, where the lipids
>   come from, and the scores of the similarity lookup.

*Written 30 December 2026, for someone who has not seen the project. The
detail behind each point is linked at the end.*

## The question and the answer

We set out to learn whether the internals of a graph neural network, trained
to predict missing links in ROBOKOP, could be read by a person. The controls
for that question kept pointing to a different one: what is a link predictor
actually doing?

**Mostly, it is copying from similar nodes.** A hidden edge is easy to predict
when a near-copy of one of its nodes already has the same edge. That is true
of every model we tried, on five graphs. The model that does it best is one of
the simplest: DistMult, which learns a vector for each node and passes no
messages between them.

## How the test works

- About 5% of a graph's edges are hidden for validation and another 5% for
  testing. Models learn from the rest.
- For each hidden edge, such as "gene G is expressed in spleen", one end is
  removed. The model ranks the right answer against up to 999 plausible wrong
  ones. The same is done for the other end.
- The score is **MRR**: 1 if the right answer is first, 1/2 if second, and so
  on, averaged. Chance on ROBOKOP is about 0.008. Scores below are on
  validation edges.
- **Overlap** says how alike two nodes are: the share of their edges they have
  in common, from 0 to 1.
- For each hidden edge we ask how good the best thing to copy from is. If gene
  G′ is known to be expressed in spleen, a model can copy from G′ to G. The
  **best stand-in overlap** is the overlap of the closest such node with the
  one it stands in for, at either end of the edge. At 0.5 or more we say the
  edge **has a twin**.
- The **similarity lookup** is a yardstick with no model and no training. It
  does nothing but copy from overlapping nodes.

## What we found

### 1. How well an edge is predicted depends on whether it can be copied

![Score against best stand-in overlap for four predictors on five graphs](figures/learned-graph-lookup.png)

Left to right in each panel: hidden edges with little to copy from, up to
those with a near-identical node to copy from.

- Every model on every graph scores much better at high overlap than at low.
  The climb is not always smooth: PrimeKG dips at the far right, where one
  hard relation dominates, and the GAT falls back on Hetionet.
- On ROBOKOP, DistMult scores 0.88 on edges with a twin and 0.26 on the rest.
- How well a relation is predicted on ROBOKOP follows how many of its edges
  have a twin, more closely than how much data it has.

### 2. Biomedical graphs are full of near-copies

![How close the best stand-in is, for the hidden edges of five graphs](figures/learned-overlap-distribution.png)

Dark bars are edges with a twin.

- Between 41% and 78% of hidden edges in the four biomedical graphs have a
  twin. In FB15k-237, a graph of general knowledge, 7% do.
- In ROBOKOP the largest groups are lipids. One source lists a separate
  pathway for each combination of fatty acids, and gives every lipid of a
  class the same genes. Thousands of nodes have thousands of look-alikes.

### 3. A simple model wins, and our graph neural network did not

![Four predictors on five graphs](figures/learned-graph-models.png)

Read the right-hand panel. The left one counts some true answers as wrong,
which matters only for PrimeKG.

- DistMult is best on all five graphs, by a clear margin.
- Our original network, a graph attention network (GAT), clearly beats the
  no-model lookup only on FB15k-237. On Hetionet and PrimeKG it loses to it.
- **That GAT was the wrong baseline.** It read fixed text about each node, or
  fixed random numbers, and never learned a vector per node. Learning one is
  standard when every node is seen in training.

### 4. Learning a vector per node is what matters most; message passing is not

![ROBOKOP models from the original GAT to DistMult](figures/followup-ladder.png)

"Free vectors" are learned vectors, one per node. "No stand-in" edges have
nothing at all to copy from.

- Adding learned vectors to the GAT, with DistMult's scoring and small
  starting values, takes it from 0.39 to 0.53.
- Removing its message-passing layers then takes it to 0.56. Part of that last
  step may be longer training. Published work has also found that message
  passing adds little on this kind of task.
- Text helps where there is nothing to copy. That is only 2% of ROBOKOP's
  hidden edges. The best model here uses both text and learned vectors.

### 5. The network's channels were not especially readable

- People and AI agents often try to explain a network one internal unit, or
  channel, at a time. AI agents labelled the GAT's channels blind, and the
  labels were tested on nodes they had not seen.
- Random mixtures of channels, and channels of an untrained network, could be
  explained about as well as the real ones.
- What could be explained was mostly the graph's repeated structure, such as
  the lipid families. That is there before any training.
- This was only done for the original GAT. One with learned node vectors has
  not been looked at.

## What to do with this

**When judging a link predictor on ROBOKOP, or a graph like it:**

- Report the similarity lookup's score beside the model's. A model is only
  interesting where it beats that.
- Split the score by whether the edge has a twin. One average mostly measures
  how repetitive the graph is.
- Include DistMult. It is cheap (90 seconds an epoch on 16 CPU cores) and hard
  to beat.

**If the goal is new biology, this is the wrong test.** It mostly rewards
filling in edges between near-duplicates. The edges worth finding have no
close copy, and there even our best model with standard-sized vectors scores
only 0.30 on ROBOKOP.

## What we do not know

- **Whether anything can predict the edges with no close copy**, or whether
  the graph simply does not hold the information. One large relation,
  `regulates`, is near chance for every model.
- **How any of this works for new nodes.** Every node in our tests was seen in
  training. Learned vectors cannot handle a new node at all, and text-reading
  models can. Our tests hide the main advantage of those models.
- **Why extra copies in a graph make models worse.** Adding irrelevant copies
  of nodes to FB15k-237 lowers DistMult from 0.59 to 0.43. It has no message
  passing, so that cannot be the only cause. The same test on a GAT with
  learned vectors is still running.

## Limits

- Most models were trained once. Differences of about 0.01 mean little.
- The right answer is ranked against a sample of wrong ones, not every node,
  so these scores cannot be compared with published ones.
- Little tuning was done. The GATs were tried at one learning rate, and the
  other models at one or two.

## Where the detail is

- [What we learned](what-we-learned.md): the copying result, the lookup, the
  five graphs and the lipids.
- [Why our GAT falls short](why-the-gat-falls-short.md): learned vectors,
  DistMult and message passing. Its Part 1 will be revised when the last test
  finishes.
- [Where we are](where-we-are.md): the full account in the order it happened,
  including the channel labelling. Each experiment has its own page in
  `docs/pilot/`.
