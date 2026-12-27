# What we learned

*Written 27 December 2026. A synthesis of the three follow-up investigations
(a similarity baseline, other graphs, other models) and the work that led to
them. The step-by-step account is [where-we-are.md](where-we-are.md); the
figures here are drawn by `python -m cleangat.synthesis` from the result
files those investigations wrote.*

## The short version

- **Link prediction on ROBOKOP is mostly copying from look-alikes.** A
  held-out edge is predicted well when some other node, with much the same
  neighbours, already has that edge in training. How alike the closest such
  node is predicts the score better than anything else we measured.
- **A lookup that does only that matches the GAT.** No model, no training:
  MRR 0.39 against the GAT's 0.39.
- **It is not a property of the GAT.** Every kind of model we trained follows
  the same curve. The GAT is in fact among the worse ones at using it:
  models that learn a free vector per node beat it clearly.
- **It is not a property of ROBOKOP, but ROBOKOP is the extreme case.** The
  same curve appears in Hetionet, ogbl-biokg and FB15k-237. What differs is
  how many held-out edges have a look-alike: 45% in ROBOKOP, 7% in
  FB15k-237.
- **Taking the look-alikes away does not make the models better at the
  rest.** On edges without one, every model scores between 0.10 and 0.33,
  and one of the largest relations, `regulates`, is at chance for all of
  them.

"Look-alike" throughout means a node whose training neighbourhood overlaps
another's: the share of (relation, direction, neighbour) entries the two have
in common. A "twin" is a look-alike with at least half in common.

## How we got here

The project began by asking whether the channels of a GAT are interpretable.
The controls for that question kept pointing somewhere else:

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

## 1. Every model follows the same curve

![MRR against the overlap of the closest look-alike, eight models](figures/learned-model-curves.png)

Each line is one model, scored on the same test edges against the same
candidates. Moving right, the edge's node has a closer look-alike in
training.

**What the eight models are.** Every one turns a node into a vector and then
scores a candidate edge from the two nodes' vectors and the relation. They
differ in where the vector comes from, and in the score.

*Vector built from the node's text and its neighbours (blue):*

- **GAT, plain.** Each node starts from its text embedding and category
  flags. Three layers each replace a node's vector with a weighted mix of its
  neighbours' vectors, the weights set by attention. A small network (the
  "scorer") then scores an edge from the two vectors and a relation vector.
- **GAT, residual + LayerNorm.** The same, except each layer adds to the
  node's vector instead of replacing it, and the result is normalised.
- **R-GCN, residual + LayerNorm.** The same again with the attention layer
  swapped for an R-GCN layer: neighbours of one edge type are averaged
  equally, and each edge type has its own transformation. It tests whether
  attention is what matters.

*Vector learned freely, one per node, with no inputs (orange):*

- **DistMult.** Each node gets its own vector of 256 numbers, initialised at
  random and adjusted during training. Nothing about the node's text or
  neighbours goes in. The score is a simple product of the two node vectors
  and a relation vector.
- **RotatE.** Also one free vector per node. The score treats the relation
  as a rotation that should carry the first node's vector onto the second's.
- **Free vectors + scorer.** One free vector per node, as in DistMult,
  scored by a network of the same design as the GAT's scorer. Nothing is
  taken from the trained GAT: the vectors and the scorer start at random and
  are trained together from scratch. It separates the two ways DistMult
  differs from the GAT: where the vectors come from, and how they are
  scored.

*Other:*

- **Text and categories + scorer (grey).** The GAT with its three layers
  removed: the scorer applied to each node's own text and category flags. The model
  never looks at a neighbour. It is trained from scratch like the others,
  and shows what the inputs give by themselves.
- **node2vec + scorer (green).** node2vec makes a vector for each node from
  random walks over the training graph, ignoring edge types, so that nodes
  reached by similar walks get similar vectors. Those vectors are then
  frozen, and a scorer of the GAT's design is trained from scratch on top of
  them.

Three of these share one scorer design and differ only in what it is given
as a node's vector: its text and categories, its node2vec vector, or a free
vector. The detail page calls the first of them "scorer alone".

"Free" means the vector is a parameter the model can set to anything. That
lets it memorise each node, and it also means the model can say nothing
about a node it did not see in training.

- **All eight rise.** Whatever the model reads (text, neighbours, random
  walks, or nothing but its own learned vector), it does better the closer
  the look-alike. At the right-hand end, where a near-copy exists, almost
  every model is near perfect.
- **At the left-hand end they converge at the bottom.** With almost no
  look-alike, everything scores between 0.09 and 0.19.
- **The middle is where models differ.** With a partial look-alike (20 to
  70% overlap), models that learn a free vector per node (orange) are far
  ahead of those that pass messages over neighbours (blue).

## 2. A similarity lookup does as well as the GAT

![The similarity baseline swept over its threshold, and against the GAT by look-alike overlap](figures/learned-similarity.png)

The baseline predicts an edge for a node by looking at which of its
look-alikes already have that edge. Left: its score as the bar for counting
as a look-alike (X) moves. Right: it and the GAT, by how close the edge's
best look-alike is.

- **The rule exactly as first stated, "give a node all the edges of its
  look-alikes above X", ranks poorly** (orange, at best 0.13). It only says
  yes or no, so it cannot order the candidates.
- **Weighting look-alikes by how close they are fixes that.** With squared
  overlap the lookup reaches 0.394 at X = 0.1, against the GAT's 0.386, and
  hardly needs a threshold at all.
- **By relation they are not the same.** The lookup is ahead in 38 of 76
  relations and the GAT in 20, though they agree on which relations are
  easy.
- **The GAT's own contribution shows at the far left of the right-hand
  panel.** For 4.5% of queries no node that shares anything with the query's
  node has the edge, so there is nothing to copy. The GAT scores 0.56 there.
  These are mostly hierarchy relations such as `subclass_of`, `has_part`
  and `precedes`, and they are 6.5% of its total score.
- **Everywhere else the lookup is level or ahead.**

## 3. Twins, not size, decide which relations are easy

![Relation MRR against twin share and against relation size](figures/learned-relations.png)

One dot per relation, for the residual GAT.

- **A relation scores well when its held-out edges have twins in training**
  (rank correlation 0.82). The same holds for every model, between 0.82 and
  0.89.
- **Its size tells you almost nothing** (0.11). `regulates` has 244,000
  training edges and scores 0.02.
- **The lipid relations (orange) are the extreme case**, not a separate
  phenomenon: nearly all their held-out edges have a twin, and they score
  0.91 to 0.98.

This is why the headline MRR is misleading as a measure of the model. It is
an average over edges, and the edges with twins carry it.

## 4. Removing the look-alikes does not help the rest

![The GAT trained on everything and with look-alikes thinned out](figures/learned-thinning.png)

One reading of the above is that the redundant families crowd out everything
else during training, so a model trained without them would learn the harder
relations better. It does not.

- **Three GATs, trained on everything and with look-alikes thinned at 80%
  and at 50% overlap, score 0.197, 0.201 and 0.201** on the edges all three
  can be ranked on.
- **The curves coincide.** Thinning changes how many edges sit at each
  point on the curve, not the curve.
- **Merging exact duplicates gave the same answer** by a different route: on
  the edges merging did not touch, the models score the same on either
  graph.

So the look-alikes inflate the headline and fill the layers' largest
directions, but they are not the reason the models are weak elsewhere.

## 5. It is not the GAT, and the GAT is not good at it

![MRR of eight models on all edges and on edges without a twin](figures/learned-model-bars.png)

Filled dots are MRR over every test edge; hollow dots are the edges with no
twin in training.

- **Free vectors win.** DistMult, RotatE and free vectors under the scorer
  beat both GATs, on all edges and on the edges without a twin.
- **It is not attention.** An R-GCN layer in place of the attention layer
  scores about the same as the GAT.
- **It is not the scorer.** Free vectors under the same scorer design beat
  the GAT by 0.10. The shortfall is in where the node vectors come from: building
  them from text and neighbours does worse than learning them freely.
- **Reading the graph adds little over not reading it.** Text and categories
  under the scorer, with no graph at all, matches the plain GAT.
- **Which relations differ:** the embedding models are far ahead on the
  large association relations (`expressed_in` 0.84 against 0.23,
  `has_adverse_event` 0.51 against 0.08). The GAT is ahead only on the
  hierarchy-like ones (`subclass_of` 0.64 against 0.43).

Caveats that matter here: one seed per model, little tuning, and the
embedding models were given the GAT's training budget, which is less than
they usually get. A free vector also cannot say anything about a node it
never saw in training; no test node here is unseen, so that weakness is not
tested.

## 6. It is not ROBOKOP, but ROBOKOP is the extreme

![With and without a look-alike, and the overlap curve, in four graphs](figures/learned-graphs.png)

The same GAT trained on three graphs built by other people. All use random
node vectors in place of text, so ROBOKOP is shown both ways.

- **The gap between edges with and without a look-alike is in every
  graph** (left), and the curve rises in every graph (right).
- **What differs is how many edges are on each side.** In the three
  biomedical graphs 41 to 59% of held-out edges have a look-alike. In
  FB15k-237 it is 7%, so nearly all of its score is earned without one.
- **Without text, ROBOKOP behaves like Hetionet.** Text helps most where
  there is no look-alike to copy.
- **FB15k-237 is the odd one out, and for a known reason.** It was built by
  removing one kind of leakage from an earlier benchmark.

![How many look-alikes nodes have, by graph and by family](figures/learned-redundancy.png)

- **ROBOKOP alone has a large mass of nodes with a thousand or more
  look-alikes** (16% of nodes; under 1% elsewhere).
- **Those are the lipid families.** A typical lipid chemical has 13,906
  look-alikes; a typical gene, disease or GO term has none.
- **The cause is one upstream source.** 99.7% of that block's edges come
  from HMDB, which writes one pathway for every combination of fatty-acid
  chains and gives every lipid of a class the same list of genes. Nothing in
  our filtering targets it.
- **ogbl-biokg has its own version**: 21,941 Gene Ontology terms that mostly
  link to the same root. Redundancy of this kind looks like a feature of
  biomedical graphs assembled from ontologies and databases, with ROBOKOP's
  lipids the largest instance.

One side finding from checking FB15k-237 against published numbers: this
project's MRRs are not comparable with published ones. Negatives here are
drawn only from nodes of the right kind for the relation, and ranking is
against those. Ranked against every entity, the same model scores 0.03;
trained with negatives from all entities it scores 0.26, in line with
published R-GCN results. The encoder is sound, but the two protocols measure
different things.

## What this means

**For the original question, whether GAT channels are "already clean".**
What can be described in a layer is mostly the graph's look-alike structure,
which is there without any training. That is why untrained models and random
mixtures of channels labelled as well as real channels. The model does use
its particular channels, but for a small part of what it does, in directions
our labels did not reach, and a second training run uses different ones.

**For reading link-prediction scores on this kind of graph.** An
edge-averaged MRR mostly measures how redundant the graph is. Two cheap
additions make a score interpretable: the same number for a similarity
lookup, and the score split by whether the edge has a look-alike. A model is
only interesting where it beats the lookup.

**For training.** Three things we tried or measured do not fix the weak
relations: removing the redundant families, changing the encoder, and
balancing by relation size (which the size plot says is aimed at the wrong
thing). The models that do best are the ones free to give each node its own
vector. The open question is what would help on edges with no look-alike,
where everything we trained is poor.

## What we do not know

- **Why the GAT uses likeness worse than free vectors.** We know it is not
  attention and not the scorer. The natural next test is a GAT whose input
  is a free vector per node; it has not been run.
- **Whether anything can predict the edges without a look-alike.**
  `regulates` is at chance for every model. Either the graph does not hold
  the information, or none of these models can use it.
- **How much is tuning.** One seed and little tuning per model. The ordering
  of model families is large enough to trust; small gaps are not.
- **PrimeKG.** Its only official source refused the download; the loader is
  written and waiting.
- **Unseen nodes.** Nothing here tests prediction for a node absent from
  training, which is where text and neighbours should earn their keep and
  free vectors cannot work at all.

## Notes on the numbers

- Sections 1, 3 and 5 use the test split; sections 2, 4 and 6 use
  validation. The GAT scores 0.385 and 0.386 on the two.
- The share of held-out edges "with a look-alike" is 45% in section 6 and
  about 37% in the model comparison. The first compares against every
  possible stand-in, the second against a sample of 20.
- Section 4's scores are lower (about 0.20) because they are on the subset
  of edges that remain after thinning, against candidates that remain.

## Where the detail is

| Question | Page |
|---|---|
| Does similarity alone match the GAT? | [pilot/similarity-baseline.md](pilot/similarity-baseline.md) |
| Is it a ROBOKOP problem? | [pilot/other-graphs.md](pilot/other-graphs.md) |
| Is it a GAT problem? | [pilot/other-models.md](pilot/other-models.md) |
| Per-relation scores and twins | [pilot/relation-scores.md](pilot/relation-scores.md) |
| Training with look-alikes thinned out | [pilot/no-twins.md](pilot/no-twins.md) |
| What "clean" can mean | [pilot/clean.md](pilot/clean.md), [pilot/stable.md](pilot/stable.md), [pilot/relations.md](pilot/relations.md) |
| Why the lipids stand out | [pilot/lipids.md](pilot/lipids.md) |
| Rotation and removal | [pilot/rotation.md](pilot/rotation.md) |
| A second seed, and no text | [pilot/runs.md](pilot/runs.md) |
