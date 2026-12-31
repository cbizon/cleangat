# What we learned

> **Warning, 31 December 2026: the scores of trained models here are wrong.** Training leaked which edges were held out. See [the
> summary](summary.md) for what is and is not affected. The models are being rerun.

*Written 27 December 2026; PrimeKG added 30 December. A synthesis of the investigations into why these
link predictors score as they do. Each section says what was run and then
what came out. The step-by-step account is [where-we-are.md](where-we-are.md);
the figures here are drawn by `python -m cleangat.synthesis` from the result
files the separate analyses wrote.*

*For the two-page version, read [the summary](summary.md).*

## Which GAT this is about

*Added 30 December 2026.*

- "The GAT" in this document is a GAT over **fixed node features**: text on
  ROBOKOP, random numbers on the other graphs. It learns how to combine
  neighbours, and never adjusts an individual node's vector.
- That is not how message-passing models are normally used when every node is
  seen in training. The usual design, since
  [R-GCN](https://arxiv.org/abs/1703.06103), also learns a vector for each
  node. Fixed features are mainly for predicting on new nodes, which nothing
  here tests.
- So "the GAT does no better than the lookup" is a statement about this
  design, not about GATs. One with learned node vectors was run later, on
  ROBOKOP. It scores 0.531 against the lookup's 0.374, and the same model
  without its message-passing layers scores 0.562. See
  [why the GAT falls short](why-the-gat-falls-short.md).
- The findings about the graphs, the lookup, DistMult and RotatE do not
  depend on this.

## The short version

- **Link prediction on ROBOKOP is mostly copying from look-alikes.** A
  held-out edge between S and O is predicted well when training already
  holds the same edge with a near-copy of S, or of O, in its place. How
  close that nearest copy is predicts the score better than anything else we
  measured.
- **A lookup that does only that matches our fixed-feature GAT on ROBOKOP.** No model, no
  training: MRR 0.39 against the GAT's 0.39.
- **Depending on look-alikes is not special to the GAT.** Every kind of model
  we trained follows the same curve. The GAT is among the worse ones at using it: models that
  learn a free vector per node beat it clearly.
- **Nor is it special to ROBOKOP.** In Hetionet, ogbl-biokg, PrimeKG and
  FB15k-237 too, every model tried does better on edges with a look-alike.
  What differs is how many held-out edges have one: 78% in PrimeKG, 45% in
  ROBOKOP, 7% in FB15k-237. ROBOKOP is extreme in another way: it has the
  largest families of near-copies.
- **Good models do much more than the simple lookup, on every graph; our GAT
  clearly does so only on FB15k-237.** DistMult is the best model on every
  graph and beats the lookup by 0.17 to 0.46, once PrimeKG is ranked fairly.
  As first ranked it was level with RotatE there, because undirected edges
  stored one way were counted as wrong answers. That correction changes the
  order of the models on no other graph. DistMult still follows the same
  curve, so it looks like better use of likeness, not something different in
  kind.
- **Taking the look-alikes away does not make the models better at the
  rest.** On ROBOKOP edges without one, every model scores between 0.10 and 0.33,
  and one of the largest relations, `regulates`, is at chance for all of
  them.

## The setup everything shares

**The graph.** ROBOKOP baseline 1.0.5 after our filter: 316,952 nodes,
7,392,256 edges, 207 relations. Each node comes with a SapBERT embedding of
its name and description (768 numbers) and 50 yes-or-no flags for its
Biolink categories.

**The split.** Edges are divided by node pair: every edge between the same
two nodes, in either direction and of any relation, goes to the same part.
90% are training (6,653,118 edges), 5% validation (369,519) and 5% test
(369,619). So a held-out edge's two nodes are never directly linked in
training.

**The task.** Given a node and a relation, rank the right node at the other
end above wrong ones.

**The GAT.** Each node starts from its text embedding and category flags,
which are fixed.
Three attention layers of 256 channels with 4 heads each rebuild a node's
vector from its neighbours' vectors. A small network, the scorer, takes the
two nodes' final vectors and a learned vector of 32 numbers for the
relation, passes them through one hidden layer of 256, and gives one number:
how likely the edge is. Two versions were trained: "plain", and
"residual + LayerNorm", in which each layer adds to the node's vector
instead of replacing it and the result is normalised.

**Training.** For every true training edge the model also sees 4 false ones,
made by swapping one end for another node that appears in that position of
the same relation somewhere in training. It learns to score true edges high
and false ones low. Neighbours are sampled 15, 10 and 5 deep; Adam at 0.001;
batches of 4,096 edges; 20 epochs, about 16 minutes each on one H100 on
ASHE. The epoch kept is the one with the best validation score.

**Scoring a model.** Each held-out edge is tested twice, once hiding each
end.

- The true node is ranked among 999 other nodes drawn from the nodes that
  appear in that position of that relation in training, in proportion to how
  often they appear.
- Any of the 999 that is itself a true edge is removed, which leaves 788 on
  average.
- The reciprocal of the true node's rank is the score for that query: 1 for
  first place, 0.5 for second. **MRR** is the mean. Chance is about 0.008.
- **Edge-averaged MRR** is the mean over all queries, so a relation counts in
  proportion to its edges. **Relation-averaged MRR** takes each relation's
  own MRR and averages those, so each relation counts once.

Every model in this document is ranked on the same edges against the same
999 candidates, and the rank of every edge is saved, so any two can be
compared edge by edge.

**Fixed and free vectors.** Several experiments below replace a node's text
embedding with a vector of numbers that starts out random. There are two
kinds, and they behave very differently.

- A **fixed random vector** is drawn once and never changes. To the model it
  is an input, like the text embedding: the model can learn what to do with
  it but cannot alter it. Two nodes with the same edges get unrelated
  numbers, and nothing can bring them together. All the vector tells the
  model is which node this is.
- A **free vector** also starts random, but it is one of the model's own
  weights and is adjusted at every training step. By the end it is not
  random: training has moved each node to wherever makes its edges easiest
  to predict, so nodes with the same edges end up with nearly the same
  vector.

"No text" runs use fixed random vectors. "Free vector" models use the
second kind. A free vector lets a model memorise each node, and it means the
model can say nothing about a node it did not see in training.

**What a look-alike is.** No model is involved in any of this. Nodes are
compared using training edges only, so a held-out edge never counts toward
its own answer.

*Two nodes can be compared.*

- A node's **neighbourhood** is the list of its training edges, each written
  from the node's point of view as (relation, direction, other node). For a
  gene G that might be: (expressed_in, out, liver), (expressed_in, out,
  kidney), (interacts_with, in, gene H).
- The **overlap** of two nodes is how much of that list they share: the
  number of entries both have, divided by the number either has. It runs
  from 0 (nothing in common) to 1 (exactly the same edges).
- Two nodes are **look-alikes** to the degree their overlap is high. A
  node's "look-alikes at X" are the other nodes whose overlap with it is at
  least X.

*A held-out edge can then be asked: is there something to copy it from?*

Take a held-out edge from subject S to object O with relation r, for example
"gene G expressed_in spleen". A model could get it right by copying, in one
of two ways:

- **Copying from a node like S.** Some other node S′ has the edge "S′ r O" in
  training: another gene that is expressed_in spleen. If S′ is a look-alike
  of S, a model can reason "G is like S′, and S′ is expressed in spleen".
- **Copying from a node like O.** Some other node O′ has the edge "S r O′" in
  training: another tissue that G is expressed_in. If O′ is a look-alike of
  O, a model can reason "spleen is like O′, and G is expressed in O′".

Such an S′ or O′ is a **stand-in**: a node that is not part of the held-out
edge, and that has in training the edge you get by putting it in place of S
or of O. A held-out edge may have many stand-ins on each side, or none.

Each stand-in is scored by its overlap with the node it replaces: S′ with S,
or O′ with O.

- The edge's **best stand-in overlap** is the highest of those scores, over
  every stand-in on either side. It is one number per held-out edge, from 0
  to 1, and it says how close the nearest thing to copy from is. The figures
  label it "overlap of the edge's closest look-alike".
- The edge **has a twin** when that number is at least 0.5.
- An edge with **no stand-in** has nothing to copy from at all.

So "look-alike" is always a relation between two nodes. When this document
speaks of an edge having a look-alike or a twin, it means the edge has a
stand-in that is a look-alike of the node it replaces.

## How we got here

The project began by asking whether the channels of a GAT are interpretable.
Units were labelled blind with a text description and a rule, and scored on
held-out nodes. The controls kept pointing somewhere else:

- Random blends of channels, and channels of an untrained model, could be
  labelled as well as real channels.
- A layer has only 12 to 35 independent directions of 256, and the largest
  are the same few things every time: node type, and huge families of nearly
  identical lipid pathways and lipid chemicals.
- Those directions are there before training and survive replacing the node
  text with noise, so they come from the graph.
- The best-predicted relations are the ones about those lipid families.

That raised the question this document answers: is the model learning
biology, or learning which nodes are copies of which?

## 1. Twins, not size, decide which relations are easy

**What was done.**

- Took the per-relation MRR of each trained model, using the 40 relations
  with enough held-out edges to trust (at least 20 in a sample of 20,000;
  together they hold 98.7% of held-out edges).
- For each relation, sampled up to 300 validation edges, found up to 20
  stand-ins on each side of each, and recorded the share of edges that have
  a twin.
- Counted each relation's training edges.
- Computed the rank correlation, across the 40 relations, of MRR with twin
  share and of MRR with size.

![Relation MRR against twin share and against relation size](figures/learned-relations.png)

One dot per relation, for the residual + LayerNorm GAT on the test split.

**What came out.**

- **A relation scores well when its held-out edges have twins in training**
  (rank correlation 0.82). For the eight models of section 4 it is between
  0.82 and 0.89.
- **Its size tells you almost nothing** (0.11). `regulates` has 244,000
  training edges and scores 0.02.
- **The lipid relations (orange) are the extreme case**, not a separate
  phenomenon: nearly all their held-out edges have a twin, and they score
  0.91 to 0.98.
- **The headline number depends on how you average.** The residual GAT
  scores 0.39 edge-averaged, 0.29 with the three lipid relations set aside,
  and 0.24 relation-averaged. The ranking of the two GATs is the same under
  every average.

## 2. A similarity lookup does as well as our fixed-feature GAT

**What was done.** A predictor with no parameters and no training, run on
all 369,519 validation edges against the GAT's own candidates.

- To answer "S relation ?", find the other nodes whose neighbourhood
  overlaps S's by at least X. These are S's look-alikes at X.
- A candidate answer C gets support from each look-alike that has
  "look-alike relation C" in training. Only that relation counts.
- Four ways of turning support into a score were tried: 1 if any look-alike
  supports it (the rule as first proposed: "give a node all the edges of its
  look-alikes"); the number that support it; the sum of their overlaps; and
  the sum of their squared overlaps, so that near-copies count for more.
- Candidates are ranked by score. One with no support scores zero, and ties
  are broken at random, with the same random numbers the GAT's evaluation
  used. Nothing is ranked optimistically.
- X was swept from "any overlap at all" to 1 in 15 steps. "?" at the subject
  end is answered the same way.
- The setting with the best validation MRR was then run once on the test
  split.
- It was compared with the residual GAT's saved ranks, query by query.

The lookup compares every node with every other, so it ran as an array of
jobs on Hatteras.

![The similarity baseline swept over its threshold, and against the GAT by look-alike overlap](figures/learned-similarity.png)

Left: the lookup's MRR at each X, for the four scores. Right: the lookup and
the GAT on the same edges, grouped by best stand-in overlap. "None" is the
edges with no stand-in.

**What came out.**

- **The rule exactly as first stated ranks poorly** (orange, at best 0.13).
  It only says yes or no, so it cannot order the candidates.
- **Weighting look-alikes by how close they are fixes that.** Summed squared
  overlap reaches 0.394 at X = 0.1, against the GAT's 0.386, and hardly
  needs a threshold: with no threshold at all it scores 0.374.
- **The lookup matches the GAT on the test split too:** 0.393 against 0.385.
- **By relation they are not the same.** The lookup is ahead by more than
  0.02 in 38 of 76 relations and the GAT in 20, though they agree on which
  relations are easy (rank correlation 0.80).
- **The GAT's own contribution is at the far left of the right-hand panel.**
  For 4.5% of queries no node that shares anything with the query's node has
  the edge, so there is nothing to copy. The GAT scores 0.56 there. These
  are mostly hierarchy relations such as `subclass_of`, `has_part` and
  `precedes`, and they are 6.5% of its total score.
- **Everywhere else the lookup is level or ahead:** 0.41 against 0.38 on the
  other 95.5% of queries.
- **That left-hand point is not a small-sample effect.** It is 7,166 edges,
  and the relations behind it are large: a third of the no-support queries
  are `subclass_of`, then `related_to`, `has_part` and `precedes`. Section 5
  shows what the GAT is using there.
- **The drop to the next point is mostly a change of relations, not of
  overlap.** Edges with no stand-in are 60% ontology relations
  (`subclass_of`, `related_to`, `has_part`, `precedes`), which the GAT
  predicts at about 0.7. Edges with a stand-in of under 10% overlap are
  mostly gene-to-gene relations (`directly_physically_interacts_with`,
  `regulates` and its two directed forms), which it predicts at 0.01 to
  0.04. Those relations nearly always have some stand-in, because genes have
  many edges, but rarely a close one. If the second group had the first
  group's mix of relations it would score 0.46, not 0.14.
- **Some of the drop is real.** Within a relation the GAT still does better
  with no stand-in than with a distant one: `related_to` 0.73 against 0.51,
  `has_part` 0.77 against 0.47. `subclass_of` is nearly flat, 0.60 to 0.69
  at every overlap, so for it likeness hardly matters. We have not worked
  out why a distant stand-in is worse than none.

## 3. Removing the look-alikes does not help the rest

One reading of the above is that redundant families crowd out everything
else during training, so a model trained without them would learn the harder
relations better. Two experiments tested it.

**What was done: thinning.**

- Grouped nodes into families: connected sets of nodes whose neighbourhoods
  overlap by at least 80%, each with at least 5 neighbours. (The floor keeps
  out thousands of ontology leaves that have one parent and nothing else.)
- Kept the best-connected member of each family and left the rest out of
  training: 63,308 nodes, 20% of all nodes and 21% of training edges,
  including 84 to 97% of the three lipid relations.
- Retrained the residual GAT with the same seed and settings.
- Did it again with families formed at 50% overlap, the level a twin is
  judged at.
- Ranked all three models, at epoch 12, on the same 214,584 validation edges
  (those touching no node left out at 50%), against candidates drawn only
  from training edges that touch none.

**What was done: merging.**

- Found every set of nodes with exactly identical edges: one set of 11,527
  lipid chemicals and 7,204 smaller sets.
- Merged each set into one node, taking the graph from 316,952 nodes to
  240,402, and retrained both GATs.
- Compared scores on the validation edges whose two ends merging left alone.

![The GAT trained on everything and with look-alikes thinned out](figures/learned-thinning.png)

Each point is the MRR of the edges with that best stand-in overlap,
measured in the full graph. The same edges for all three lines, from a sample
of 30,000. Bins with fewer than 200 edges are left off.

**What came out.**

- **The three models score 0.197, 0.201 and 0.201** on the shared edges.
- **The curves coincide.** Thinning changes how many edges sit at each point
  on the curve, not the curve.
- **Merging gave the same answer.** On untouched edges the plain GAT goes
  from 0.249 to 0.231 and the residual GAT from 0.298 to 0.305.
- **What did change:** without the families, the layers' largest directions
  are anatomy, genes and broad chemical classes instead of lipid pathways.
  The number of effective directions stayed the same.

So the look-alikes inflate the headline and fill the layers' largest
directions, but they are not the reason the models are weak elsewhere.

One limit: even thinned at 50%, 3% of the tested edges still have a twin,
because of the 5-neighbour floor and because families were formed in one
pass.

## 4. Every model scores better the closer the stand-in

This section makes one point: the dependence on look-alikes is the same
whatever the model. Which model is better is section 5.

**What was done.** Six more models were trained on the same training edges
as the two GATs and ranked on the same held-out edges and candidates. All
use the same loss and the same 4 negatives per true edge, and each keeps its
best epoch by validation. One seed each.

Every one turns a node into a vector and scores a candidate edge from the
two nodes' vectors and the relation. They differ in where the vector comes
from, and in the score.

*Vector built from the node's text and its neighbours (blue):*

- **GAT, plain** and **GAT, residual + LayerNorm.** As described above.
- **R-GCN, residual + LayerNorm.** The residual GAT with each attention
  layer swapped for an R-GCN layer: neighbours of one edge type are averaged
  equally, and each edge type has its own transformation (shared through 8
  bases). Inputs, depth, width, scorer and training are the GAT's. It tests
  whether attention is what matters. Trained on ASHE, 20 epochs.

*Vector learned freely, one per node, with no inputs (orange):*

- **DistMult.** Each node gets its own vector of 256 numbers, started at
  random and adjusted in training. Nothing about the node's text or
  neighbours goes in. The score is a product of the two node vectors and a
  relation vector.
- **RotatE.** Also one free vector per node (256 complex numbers). The score
  treats the relation as a rotation that should carry the first node's
  vector onto the second's.
- **Free vectors + scorer.** One free vector per node, as in DistMult,
  scored by a network of the same design as the GAT's scorer. Nothing is
  taken from the trained GAT: the vectors and the scorer start at random and
  are trained together. It separates the two ways DistMult differs from the
  GAT: where the vectors come from, and how they are scored.

These three were trained for 50 epochs on Hatteras CPUs, each at two
learning rates (0.001 and 0.01), keeping the better by validation. Nothing
else was tuned.

*Other:*

- **Text and categories + scorer (grey).** The GAT with its three layers
  removed: the scorer applied to each node's own text embedding and category
  flags. The model never looks at a neighbour. Trained from scratch like the
  others, it shows what the inputs give by themselves.
- **node2vec + scorer (green).** node2vec makes a vector of 128 numbers for
  each node from random walks over the training graph, ignoring edge types,
  so that nodes reached by similar walks get similar vectors. Those vectors
  are then frozen and a scorer of the GAT's design is trained on top.

"Free" is as defined in the setup: a vector the model adjusts in training,
not a fixed input. The last three share one scorer design and
differ only in what it is given as a node's vector. The detail page calls
"text and categories + scorer" "scorer alone".

Then, on the validation split:

- 60,000 edges were sampled and each one's best stand-in overlap found.
- For each model, the edges were grouped into tenths of overlap and the MRR
  of each group taken.
- The similarity lookup of section 2 (summed squared overlap, X = 0.1) was
  scored on exactly the same 60,000 edges and groups, so it can sit on the
  same axes. It has no parameters and was not trained.
- Separately, each model's per-relation MRR was correlated with the
  relation's twin share and with its size, as in section 1.

![MRR against best stand-in overlap: eight models and the similarity lookup](figures/learned-model-curves.png)

**What came out.**

- **All nine lines rise.** A model that reads text and neighbours, one that
  reads only text, one built from random walks, three that learn a free
  vector, and a lookup with no model at all: each scores better the closer
  the stand-in.
- **They meet at both ends.** With a near-copy (overlap above 0.9) every
  line but the R-GCN's is between 0.92 and 1.00. With almost nothing to copy
  (below 0.1) every line is between 0.07 and 0.19.
- **The same holds per relation.** For every model, a relation's MRR follows
  its twin share (rank correlation 0.82 to 0.89) and not its size (0.11 to
  0.34). These correlations are on the test split.
- **`regulates` is near chance for every model** (0.02 to 0.06).

So the curve is a property of the task on this graph, not of any one way of
building a model.

## 5. Which models do better, and why

Section 4 said every model follows the curve. This section is about the
gaps between the lines.

**What was done.** The same eight models and rank files. Here they are
compared on the test split: over every test edge, over the sampled edges
with no twin in training (63% of the sample), and over the sampled edges
with no stand-in at all (1,288 of 60,000).

![MRR of eight models on all edges and on edges without a twin](figures/learned-model-bars.png)

Filled dots are MRR over every test edge; hollow dots are the edges with no
twin.

**What came out.**

- **Free vectors are ahead.** DistMult (0.54), free vectors under the scorer
  (0.48) and RotatE (0.45) beat both GATs (0.38 and 0.33), on all edges and
  on the edges without a twin.
- **Their lead is in the middle of the curve.** In section 4's figure the
  orange lines pull away between about 0.2 and 0.7 overlap: edges with a
  partial look-alike. At the two ends there is little between any of them.
- **The similarity lookup sits between the two groups.** It is above both
  GATs and the R-GCN from 0.2 to 0.8 overlap, and below the free-vector
  models. So through the middle, counting look-alikes does better than
  message passing and worse than a learned vector.
- **Attention is not the reason the GAT trails.** The R-GCN, which has none,
  scores 0.37 against the GAT's 0.38.
- **Nor is the scorer.** Giving the GAT DistMult's score in place of its own
  moves it only from 0.386 to 0.390 on validation edges.
- **Where the node vectors come from matters, but so does how they are
  trained.** Free vectors under the same scorer design beat the GAT by 0.10
  when trained at a learning rate of 0.01. The GAT was only trained at
  0.001, and at that rate they score 0.360, below its 0.386. They pull ahead
  at 0.001 if they start very small (0.490). *Corrected 30 December 2026:
  this first read as a like-for-like comparison. See
  [why the GAT falls short](why-the-gat-falls-short.md).*
- **Reading the graph adds little over not reading it.** Text and
  categories under the scorer, with no graph at all, scores 0.33, the same
  as the plain GAT.
- **Which relations differ.** The embedding models are far ahead on the
  large association relations (`expressed_in` 0.84 against 0.23,
  `has_adverse_event` 0.51 against 0.08). The GAT is ahead only on the
  hierarchy-like ones (`subclass_of` 0.64 against 0.43).
- **Where there is no stand-in at all, the order reverses**, and models
  split by whether they read the node's text:

  | Model | Reads text | MRR, edges with no stand-in | MRR, all edges |
  |---|---|---|---|
  | R-GCN, residual + LayerNorm | yes | 0.62 | 0.37 |
  | GAT, residual + LayerNorm | yes | 0.61 | 0.38 |
  | Text and categories + scorer | yes | 0.54 | 0.33 |
  | GAT, plain | yes | 0.50 | 0.33 |
  | RotatE | no | 0.35 | 0.45 |
  | node2vec + scorer | no | 0.22 | 0.26 |
  | DistMult | no | 0.18 | 0.54 |
  | Free vectors + scorer | no | 0.07 | 0.48 |


  Text and categories alone reach 0.54 with no graph; reading neighbours
  adds about 0.07 more; the free-vector models, best overall, are worst
  here. The lookup scores 0.03 on these edges, since it has nothing to
  count. They are mostly ontology relations, where the two ends tend to
  have similar names. That last point is an inference from which models
  succeed, not something we measured.

Caveats: one seed per model; two GAT seeds differ by about 0.01, so gaps of
that size mean nothing. The embedding models got the GAT's 4 negatives per
edge and 50 epochs, less than they are usually given, so they are if
anything low. The R-GCN's best epoch was its last, so it had not levelled
off. No test node is unseen in training, so the one thing free vectors
cannot do is not tested.

## 6. Do models do more than simple similarity, and does it depend on the graph?

**What was done.** The same comparison on four graphs built by other
people, beside ROBOKOP.

| Graph | What it is | Nodes | Edges | Relations |
|---|---|---|---|---|
| ROBOKOP | Ours | 316,952 | 7,392,256 | 207 |
| Hetionet v1.0 | Biomedical, integrated from 29 databases | 47,031 | 2,250,197 | 24 |
| ogbl-biokg | Biomedical, from the Open Graph Benchmark | 93,773 | 4,762,677 | 51 |
| PrimeKG | Biomedical, integrated from 20 sources | 129,375 | 4,050,064 | 30 |
| FB15k-237 | General knowledge, from Freebase | 14,541 | 310,116 | 237 |

- Each was converted to this project's input format. Hetionet,
  ogbl-biokg and PrimeKG were split by node pair, 5% and 5%, as ROBOKOP was. FB15k-237
  keeps its published split, which has the same property: no held-out edge
  joins two nodes that are directly linked in training.
- **PrimeKG's edges have no direction**, and its file lists each one both
  ways. The two were folded into one edge. An edge between two types always
  points the same way; one between two nodes of the same type (44% of edges,
  most of them drug to drug) points from the lower node number to the higher,
  which means nothing. Hetionet lists its undirected edges once in the same
  way, but they are 10% of it; ogbl-biokg lists such edges both ways. The
  effect is measured below.
- Four predictors were run on each graph, trained and scored exactly as on
  ROBOKOP (false edges from the relation's own nodes, 999 candidates from
  the relation's own nodes):
  - **The similarity lookup** of section 2, with one untuned setting: summed
    squared overlap, no threshold.
  - **The residual + LayerNorm GAT.** These graphs have no text like
    ROBOKOP's, so each node got a fixed random vector plus flags for its
    node type where the graph has types. Trained on Hatteras CPUs until
    validation MRR stopped rising: 15 epochs for Hetionet, 8 for ogbl-biokg,
    11 for PrimeKG, 222 for FB15k-237, whose epochs are 67 batches.
  - **DistMult and RotatE**, which use no node inputs. Each at two learning
    rates (0.001 and 0.01), keeping the better by validation, as on ROBOKOP.
    Epochs were set so each graph gets about as many training batches as
    ROBOKOP's 50 epochs: 165 for Hetionet, 80 for ogbl-biokg, 92 for PrimeKG,
    and 600 for FB15k-237.
- All four were ranked on every validation edge against the same
  candidates. Then 30,000 validation edges per graph were sampled (all
  17,535 for FB15k-237), each compared with every stand-in to find its best
  stand-in overlap, and every predictor binned on those same edges.
- Separately, every node of each graph was compared with every other to
  count its look-alikes.
- The same sampled edges were also binned by the degree of their nodes, to
  see whether degree explains what overlap appears to.
- Every graph was then ranked a second time with one correction. When an
  undirected edge between A and B is stored only as A to B, A can still be
  drawn as a wrong answer for B. The corrected ranking removes such
  candidates. It does so only in undirected relations, since where a relation
  has a direction the reversed edge is not known to be true. Which relations
  count as undirected:
  - ROBOKOP: the 18 predicates Biolink marks as symmetric.
  - Hetionet: the four edge types with no direction between nodes of one kind.
  - PrimeKG: the ten relations between nodes of one type.
  - ogbl-biokg and FB15k-237: the 46 and 27 relations that list at least half
    of their edges both ways.

![The lookup and three models on five graphs](figures/learned-graph-models.png)

MRR over every validation edge. Left: as first ranked, which is what every
other figure in this section uses. Right: corrected.

| Graph | Edges in undirected relations | Queries that lose a wrong answer | Lookup, first ranked | corrected | GAT, first ranked | corrected | RotatE, first ranked | corrected | DistMult, first ranked | corrected |
|---|---|---|---|---|---|---|---|---|---|---|
| ROBOKOP | 25% | 8.3% | 0.374 | 0.375 | 0.386 | 0.387 | 0.455 | 0.456 | 0.543 | 0.546 |
| Hetionet | 10% | 5.5% | 0.282 | 0.283 | 0.200 | 0.201 | 0.383 | 0.384 | 0.583 | 0.588 |
| ogbl-biokg | 76% | 0% | 0.200 | 0.200 | 0.243 | 0.243 | 0.354 | 0.354 | 0.658 | 0.658 |
| PrimeKG | 44% | 34.7% | 0.425 | 0.428 | 0.356 | 0.360 | 0.569 | 0.602 | 0.565 | 0.675 |
| FB15k-237 | 14% | 1.4% | 0.263 | 0.265 | 0.388 | 0.389 | 0.466 | 0.468 | 0.594 | 0.599 |

![The lookup and three models against best stand-in overlap, one panel per graph](figures/learned-graph-lookup.png)

The same four predictors by best stand-in overlap. Bins with fewer than 50
edges are left off.

**What came out: do models do more than the lookup?**

- **DistMult does, on every graph, by a wide margin**: 0.54 against 0.37 on
  ROBOKOP, 0.58 against 0.28 on Hetionet, 0.66 against 0.20 on ogbl-biokg,
  0.57 against 0.43 on PrimeKG, 0.59 against 0.26 on FB15k-237.
- **RotatE does too**: ahead of the lookup by 0.08 to 0.20.
- **The GAT does not, on the biomedical graphs.** It is level with the
  lookup on ROBOKOP (0.39 against 0.37), behind it on Hetionet (0.20
  against 0.28) and PrimeKG (0.36 against 0.43), and just ahead on
  ogbl-biokg (0.24 against 0.20). On FB15k-237 it is clearly ahead (0.39
  against 0.26).
- **So the answer depends on the model much more than on the graph.**
  DistMult and RotatE are ahead of the GAT and the lookup on every graph.
  Which of the last two trails varies.
- **DistMult and RotatE are level on PrimeKG only because of how its edges
  are stored** (0.565 and 0.569). DistMult gives "A r B" and "B r A" the same
  score, so it ranks a true neighbour stored the other way high and is marked
  wrong. Corrected, it leads by 0.675 to 0.602. Nearly all of the change is in
  `drug_drug`, where 71 wrong answers a query are removed and DistMult goes
  from 0.33 to 0.65.
- **Elsewhere the correction moves nothing by more than 0.006**, and it
  changes the order of the four predictors on no other graph. ogbl-biokg does
  not move at all: it has the most undirected edges, but lists every one both
  ways, so the reversed edge was already known to be true.
- **On PrimeKG the GAT was at its best after one epoch**, and at 0.29 by its
  seventh. The fall is all in `drug_drug`, a third of the edges. A second
  seed did the same. We have not looked into why. The lookup is ahead at
  either epoch.

**What came out: is the better model doing something other than similarity?**

- **Every predictor rises with stand-in overlap, in every graph.** The
  better models mostly sit higher along the whole curve.
- **On PrimeKG the three models dip at the last point, 0.8 to 0.9**, and the
  lookup stops rising. Nine in ten edges there are `drug_drug`. At 0.7 to 0.8
  two thirds are `anatomy_protein_present`, on which every predictor scores
  higher. For DistMult most of the dip is the storage effect above: with those
  candidates removed it goes from 0.86 to 0.78, not from 0.76 to 0.49.
- **DistMult's lead is where there is a partial stand-in.** Between about
  0.2 and 0.8 overlap it is 0.15 to 0.64 above the lookup. It gets far more
  out of a distant look-alike than counting shared neighbours does.
- **With almost nothing to copy, DistMult is poor too.** Below 0.1 overlap
  it scores 0.10 on ROBOKOP, 0.07 on Hetionet and 0.15 on PrimeKG.
  (ogbl-biokg and FB15k-237 have 0.19 and 0.22 there, on 320 and 2,288
  edges.)
- **On edges with no twin, DistMult is well above the lookup everywhere**:
  0.26 against 0.14 on ROBOKOP, 0.40 against 0.15 on Hetionet, 0.30 against
  0.08 on ogbl-biokg, 0.25 against 0.10 on PrimeKG, 0.57 against 0.24 on
  FB15k-237.
- **A relation's MRR still follows its twin share for every predictor** on
  ROBOKOP, Hetionet and ogbl-biokg (rank correlation 0.66 to 0.92). On
  FB15k-237 it is about 0.5 for all four.
- **On PrimeKG that depends on the predictor**: 0.73 for DistMult, 0.54 for
  the lookup, 0.34 for RotatE and -0.05 for the GAT. Two relations,
  `anatomy_protein_present` and `drug_drug`, hold 71% of its edges, and 99%
  of each have a twin. The GAT scores 0.57 and 0.40 on those and 0.04 on the
  rest. That includes seven relations where at least half of the edges have a
  twin: it scores 0.01 to 0.10 on them.

Our reading: the stronger models are not escaping the dependence on
look-alikes. They are using likeness better than a count of shared
neighbours can, most of all when the look-alike is only partial. What they
cannot do, any more than the lookup, is predict an edge when nothing in
training resembles it.

**What came out: how the graphs differ.**

![Share of validation edges in each tenth of best stand-in overlap, one panel per graph](figures/learned-overlap-distribution.png)

How close the best stand-in is, for the sampled validation edges of each
graph (30,000; all 17,535 for FB15k-237). Each bar is a tenth of overlap.
Darker bars are edges with a twin (overlap 0.5 or more). The dashed line is
the median. Edges with no stand-in at all are in the first bar.

- **PrimeKG is mostly above 0.5**: 78% of its edges have a twin, the most
  of any graph, and over a third are between 0.7 and 0.8. Ignoring the
  direction of edges within a type would make it 80%.
- **ROBOKOP has two humps**: a third of its edges below 0.2 and a third
  above 0.7, with few between. No other graph has this shape.
- **Hetionet and ogbl-biokg sit in the middle.** Almost none of their edges
  are below 0.1 or above 0.9. A third of ogbl-biokg's are between 0.6 and 0.7.
- **FB15k-237 is nearly all below 0.5**: 93% of its edges have no twin.
- So an overall MRR averages over very different mixes. The curves above
  compare the graphs at the same overlap; this shows how much of each graph
  is at each point on them.

**What came out: is it degree instead?**

A node with many edges might be easier or harder to predict for whatever
reason, and might also be more or less likely to have a look-alike. So the
same sampled edges were binned by degree in place of overlap.

- A node's degree is the number of training edges it is on. An edge has two
  nodes; it is placed by the degree of the less connected one. (Placing it
  by the more connected one was also computed and is in the result files.)
- Bins double in width: 1, 2 to 3, 4 to 7, and so on. Bins with fewer than
  50 edges are left off, as are the few edges with a node of degree 0.

![Best stand-in overlap against degree, one panel per graph](figures/learned-degree-overlap.png)

Best stand-in overlap against degree. The line is the median edge in each
degree bin; the band holds the middle half.

- **Overlap is only loosely tied to degree.** The rank correlation over
  edges is between -0.31 and +0.45, and its sign differs between graphs.
- **It is strongest on PrimeKG**, where the median overlap climbs from 0 at
  degree 1 to 0.7 at 64 and stays there.
- **ROBOKOP has a spike at degree 16 to 31**, where the median overlap is
  0.84. Away from the spike the median is 0.25 to 0.55. We have not checked
  which nodes sit in the spike; the lipid families of section 7 are the
  obvious candidates.
- **ogbl-biokg drops above degree 1,000**: almost no edge there has a twin
  (1% or less above 2,000, against 65 to 85% from 4 to 1,000).
- The bands are wide. Within one degree bin, edges run from almost no
  stand-in to a near-exact one.

![MRR against degree for the lookup and three models, all edges and edges with no twin](figures/learned-graph-degree.png)

MRR against degree. Top: every sampled edge. Bottom: only edges with no
twin (best stand-in overlap below 0.5), so that most of the difference in
overlap between bins is taken out.

- **MRR follows overlap more closely than degree.** Over edges, the
  rank correlation of an edge's reciprocal rank with its overlap is 0.32 to
  0.76 for every predictor on every graph. With degree it is between -0.53
  and +0.33. It is negative or near zero on ROBOKOP, Hetionet and ogbl-biokg,
  weakly positive on FB15k-237, and positive on PrimeKG for all but DistMult.
  For each predictor on each graph, overlap is the stronger of the two.
- **Where MRR does move with degree, it mostly moves with overlap.** In the
  top row ROBOKOP's curves peak at degree 16 to 31 and ogbl-biokg's
  collapse above 1,000, which are the shapes of the overlap figure above.
  PrimeKG's climb between 16 and 255, as overlap does there. In the bottom
  row the ROBOKOP spike and PrimeKG's climb are gone for every predictor.
- **DistMult falls on PrimeKG above degree 512**, where nearly every edge has a
  twin, so overlap does not explain it. RotatE and the lookup do not fall
  there. Part of it is the storage effect: without those candidates DistMult
  scores 0.65 and 0.49 in the last two bins, not 0.33 and 0.19.
- **Degree does matter to DistMult on its own.** Among edges with no twin
  its MRR rises with degree on Hetionet (0.13 at degree 1, 0.44 at 64 to
  127), on ogbl-biokg (0.09 at 2 to 3, 0.63 at 128 to 255), on PrimeKG
  (0.13 at degree 1, 0.38 at 512 to 1,023) and on FB15k-237 (0.43 at 2 to 3,
  0.80 at 128 to 255).
  A free vector is learned from the node's edges, so a node with few edges
  has a poorly placed vector. The lookup does not rise this way. On
  ROBOKOP DistMult is flat, 0.2 to 0.3 at every degree.
- **The GAT on ROBOKOP is best on poorly connected nodes with no twin**:
  0.55 to 0.6 at degree 1 to 7, twice DistMult and the lookup, falling to
  0.1 above degree 32. This is the one place the node's text shows: a node
  with few edges still has its name. The GATs on the other graphs have no
  text and show nothing like it.
- **Very high degree is hard on ogbl-biokg for everything**: 0.22 or less
  for all four above degree 2,000, where almost no edge has a twin.

Our reading: degree is not the hidden cause behind the overlap curves.
Overlap sorts the edges better, and most of what degree shows is
overlap showing through. Degree adds two things of its own: models with
free vectors need edges to place a node, and text helps a node that has
few.

![With and without a look-alike, and the overlap curve, in five graphs](figures/learned-graphs.png)

The GAT only. Left: its MRR on held-out edges with a twin (filled) and
without (hollow). Right: its MRR by best stand-in overlap. ROBOKOP is shown
as trained and with its text replaced by fixed random vectors.

![How many look-alikes nodes have, by graph and by family](figures/learned-redundancy.png)

Left: nodes of each graph by how many look-alikes they have (other nodes
sharing at least half their edges). Right: within ROBOKOP, the typical
number for each family of node.

- **How many held-out edges have a twin differs a great deal**: 45% in
  ROBOKOP, 41% in Hetionet, 59% in ogbl-biokg, 78% in PrimeKG, 7% in
  FB15k-237.
- **FB15k-237 is the odd one out.** Nearly all its score is earned on edges
  without a twin, and every predictor does well there: even the lookup gets
  0.24, and DistMult 0.57.
- **ROBOKOP has by far the most nodes with a thousand or more look-alikes**:
  16% of its nodes, against 4% in PrimeKG and under 1% elsewhere. It is also
  the graph where the lookup comes closest to the best model, once PrimeKG is
  ranked without the candidates stored the other way (behind by 0.17 on
  ROBOKOP and 0.25 on PrimeKG; as first ranked, PrimeKG is closer, at 0.14).
- **In ROBOKOP those are the lipid families.** A typical lipid chemical has 13,906
  look-alikes; a typical gene, disease or GO term has none.
- **ogbl-biokg has its own version**: 21,941 Gene Ontology terms that mostly
  link to the same root.
- **So does PrimeKG**: 9,885 genes expressed in mostly the same tissues, and
  2,145 drugs that interact with many of the same drugs.
- **Replacing ROBOKOP's text with fixed random vectors costs the GAT about
  0.09 overall** (0.386 to 0.298): 0.10 on edges with a twin (0.627 to
  0.528) and 0.08 on edges without (0.187 to 0.111).

Caveats: one seed per run. The learning rate was chosen from two values;
0.001 won for both models on all four new graphs. Both ogbl-biokg embedding
runs peaked within their last four epochs, so they had not levelled off and
are if anything low. With the lookup's threshold tuned per graph it scores
0.39 on ROBOKOP, 0.33 on Hetionet, 0.25 on ogbl-biokg, 0.48 on PrimeKG and
0.27 on FB15k-237, which changes none of the comparisons with DistMult or
RotatE and puts it level with or ahead of the GAT on all four biomedical
graphs. Only the residual GAT was run on the other graphs, not
the node-vector variants.

**A note on comparing with published scores.** Trained as above, the
FB15k-237 GAT scores 0.03 when ranked the standard way, against every
entity, because its training never showed it wrong answers of the wrong
kind. Trained with false edges drawn from all entities it scores 0.26,
beside a published R-GCN's 0.25. So the code is sound, and the MRRs in this
document are on an easier, type-restricted task than published ones and
cannot be compared with them.

**Not done.** OptimusKG, PrimeKG's successor: Harvard Dataverse refused the
download. The loader is written.

## 7. Why the lipids

**What was done.**

- Defined the lipid block from the graph's structure: 29,363 SMPDB pathways
  belonging to four series (cardiolipin, triacylglycerol,
  phosphatidylcholine and phosphatidylethanolamine biosynthesis), plus the
  17,082 chemicals that take part in them or that at least 6 of 30 hub genes
  act on.
- Compared every node with every other to count twins, by family of node.
- Traced the block's edges to their upstream source, and through our own
  filtering steps.
- Measured how much of each layer's variation the block holds, in trained,
  untrained and no-text models.

**What came out.**

- **Its volume is ordinary.** The block is 14.7% of nodes and touches 15.4%
  of edges, yet holds 41% of the plain GAT's layer-3 variation. Genes touch
  67% of edges and hold 2%.
- **It is two grids.** 13,627 lipid chemicals each have an edge from the
  same 30 genes. Each pathway lists its series' 8 to 14 cofactors and
  differs from its nearest sibling by about 1 participant in 19.
- **One source.** 99.7% of the block's edges come from HMDB, which writes
  one pathway for every combination of fatty-acid chains and gives every
  lipid of a class the same list of genes. Nothing in our filter targets it.
- **Text repeats the signal and does not cause it.** Lipid names are the
  most alike of any family, but the block's share of the leading directions
  is the same without text.
- **Removing it would not fix the rest.** With the block left out, other
  lipid chemicals and series of drug-like compounds take over the leading
  directions, and the layers stay low-dimensional.

## What this means

**For the original question, whether GAT channels are "already clean".**
What can be described in a layer is mostly the graph's look-alike structure,
which is there without any training. That is why untrained models and random
mixtures of channels labelled as well as real channels. The model does use
its particular channels, but for a small part of what it does, in directions
our labels did not reach, and a second training run uses different ones. All of
this was measured on GATs over fixed features. The channels of a GAT that also
learns node vectors have not been looked at.

**For reading link-prediction scores on this kind of graph.** An
edge-averaged MRR mostly measures how redundant the graph is. Two cheap
additions make a score interpretable: the same number for a similarity
lookup, and the score split by whether the edge has a look-alike. A model is
only interesting where it beats the lookup. DistMult does, on all five
graphs; the fixed-feature GAT, the model this project set out to interpret,
mostly does not.

**For training.** Three things we tried or measured do not fix the weak
relations: removing the redundant families, changing the encoder, and
balancing by relation size (which section 1 says is aimed at the wrong
thing). The models that do best are the ones free to give each node its own
vector. The exception is the 2% of edges with nothing to copy from at all,
where reading the node's text is what works and free vectors fail. The open
question is the large middle: edges with a stand-in that is not much like
the node it replaces, where everything we trained is poor.

## What we do not know

- **Why the GAT uses likeness worse than free vectors.** We know it is not
  attention and not the scorer. A GAT whose input includes a
  free vector per node has since been run, and does better; see
  [why the GAT falls short](why-the-gat-falls-short.md).
- **Whether anything can predict the edges without a look-alike.**
  `regulates` is at chance for every model. Either the graph does not hold
  the information, or none of these models can use it.
- **How much is tuning.** One seed and little tuning per model. The ordering
  of model families is large enough to trust; small gaps are not.
- **Unseen nodes.** Nothing here tests prediction for a node absent from
  training, where free vectors cannot work at all. The edges with no
  stand-in are the nearest thing we have, and there the models that read
  text win easily; they are 2% of edges.

## Notes on the numbers

- Sections 1 and 5 use the test split; sections 2, 3, 4 and 6 use
  validation.
  The residual GAT scores 0.385 and 0.386 on the two.
- The share of held-out edges with a look-alike is 45% in section 6 and
  about 37% in sections 1, 4 and 5. Section 6 compares each edge against
  every stand-in; the others against a sample of 20 per side.
- Section 3's scores are lower (about 0.20) because they are on the subset
  of edges that remain after thinning, against candidates that remain.
- Scores of the first two GATs differ slightly between pages (0.338 or 0.331
  for plain, 0.388 or 0.389 for residual) because the training log and the
  later analyses sample validation edges differently.

## Where the detail is

| Question | Page |
|---|---|
| Per-relation scores and twins | [pilot/relation-scores.md](pilot/relation-scores.md) |
| Does similarity alone match the GAT? | [pilot/similarity-baseline.md](pilot/similarity-baseline.md) |
| Training with look-alikes thinned out | [pilot/no-twins.md](pilot/no-twins.md) |
| Is it a GAT problem? | [pilot/other-models.md](pilot/other-models.md) |
| Is it a ROBOKOP problem? | [pilot/other-graphs.md](pilot/other-graphs.md) |
| Why the lipids stand out | [pilot/lipids.md](pilot/lipids.md) |
| What "clean" can mean | [pilot/clean.md](pilot/clean.md), [pilot/stable.md](pilot/stable.md), [pilot/relations.md](pilot/relations.md) |
| Rotation and removal | [pilot/rotation.md](pilot/rotation.md) |
| A second seed, and no text | [pilot/runs.md](pilot/runs.md) |
