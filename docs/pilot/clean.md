# What can "already clean" mean for this GAT?

> **Warning, 31 December 2026: the scores of trained models here are wrong.** Training leaked which edges were held out. See [the
> summary](../summary.md) for what is and is not affected. The models are being rerun.

Back to [where we are](../where-we-are.md). This page reads two label-free
tests. Their full tables are generated pages:
[which directions serve which relations](relations.md) and
[what training adds that a second seed also finds](stable.md).

## The problem

- In an image network the inputs and the neurons are different things. A
  neuron's strongest inputs are a sample of images, and a label says what
  they have in common.
- In a GAT trained on one graph the instances are nodes, and a unit's value
  at a node is built from the node's neighbours. A unit's strongest nodes are
  a region of the graph, and a label describes the region.
- Regions can be described before any training. That is why untrained
  channels and random blends label as well as trained channels.

Two readings of "clean" survive the earlier controls, and each can be tested
without labels.

1. **Clean with respect to relations.** Make edges the instances. A relation
   type is a label from outside the model. A unit is clean if it serves few
   relations and a relation rests on few units, more than in an arbitrary
   basis of the same layer.
2. **Clean as what training reproducibly adds.** Define the unit as a
   direction that a second seed also has and the untrained layer does not.
   Count those before describing any.

## Test 1: edges as instances

Run with `python -m cleangat.relations`. Tables: [relations.md](relations.md).

What was run:

- **All relations, from the removal test's files.** 28 relations have at
  least 300 scored validation edges. For each, the loss added when a layer
  loses its 16 largest principal directions, and when it loses the other 240.
- **The last layer in finer pieces.** The decoder reads layer 3 directly, so
  a piece of it can be removed and the edges re-scored on the laptop without
  running the GAT. Pieces: four bands of principal directions, and the three
  parts from test 2.
- **One unit at a time, in three bases.** Each of layer 3's 256 units removed
  alone: channels, principal directions, and three random orthogonal bases.
  Edges are grouped by relation (28 groups), and more finely by relation
  together with the node type at each end (39 groups with at least 300
  edges).

### What it shows

**Which directions a relation needs follows how easy the relation is, in the
plain model.** MRR lost at layer 3 when a band of principal directions is
removed:

| Relation | MRR as trained | Without 1 to 4 | Without 5 to 16 | Without 17 to 64 | Without 65 to 256 |
|---|---|---|---|---|---|
| affects:transport:increased | 0.97 | 0.83 | 0.00 | −0.01 | 0.00 |
| affects:abundance | 0.93 | 0.78 | 0.01 | 0.01 | 0.00 |
| has_participant | 0.86 | 0.50 | 0.10 | 0.15 | 0.01 |
| related_to | 0.76 | 0.21 | 0.13 | 0.19 | 0.01 |
| subclass_of | 0.57 | 0.08 | 0.19 | 0.08 | 0.02 |
| actively_involved_in | 0.26 | 0.05 | 0.13 | 0.08 | 0.01 |
| expressed_in | 0.14 | 0.01 | 0.03 | 0.07 | 0.05 |

- The two lipid relations rest on the 4 largest directions and nothing else.
- Relations between genes, processes and classes rest mostly on directions 5
  to 64.
- `expressed_in` is the one common relation that needs the small directions
  most.
- Among relations that lose at least 0.1 of loss when the layer is
  destroyed, the 16 largest directions matter more than the other 240 for 23
  of 25 at layer 2 and 27 of 28 at layer 3. At layer 1 it is 12 of 25:
  gene-to-gene and gene-to-anatomy relations lean on the small directions
  there.
- Four or five relations are not learned at all (MRR under 0.05:
  `regulates`, its two directional forms, `correlated_with`, and `causes` in
  the plain model). Nothing removed changes them.

**The pieces of a layer are redundant in the plain model.** Removing the 16
largest and removing the other 240, done separately, add up to under half of
what destroying the layer costs (median 0.44 to 0.46 over relations). Either
part alone keeps much of the prediction alive. In the residual model the two
add up to 0.56 to 0.79 of it.

**In the residual model the last layer hardly matters to any relation.** Six
relations lose more than 0.1 of loss when layer 3 is destroyed, and no band
costs more than 0.022 of MRR. The relation structure of that model is set in
layer 1, which needs the GAT to test.

**The channel basis is not clean with respect to relations, by either
grouping.** Layer 3, one unit removed at a time. "Units" columns are out of
256. Random basis is the mean of three draws.

| Model | Basis | Units by variance | Units per relation | Relations per unit, of 28 | Units per finer group | Finer groups per unit, of 39 |
|---|---|---|---|---|---|---|
| Plain | Channels | 176 | 104 | 15.3 | 108 | 21.3 |
| Plain | Random basis | 215 | 135 | 16.8 | 135 | 23.0 |
| Plain | Principal directions | 9 | 17 | 14.9 | 20 | 20.4 |
| Residual | Channels | 115 | 119 | 16.5 | 118 | 22.2 |
| Residual | Random basis | 237 | 142 | 17.2 | 141 | 23.6 |
| Residual | Principal directions | 23 | 34 | 16.5 | 32 | 22.5 |

- A relation's sensitivity is spread over about 100 to 120 channels. A
  channel matters to about 16 of 28 relations.
- Channels are a little more concentrated than a random basis (104 against
  135, and 119 against 142). But channels also differ in size more than
  random directions do ("units by variance": 176 against 215, and 115 against
  237), and that alone concentrates effects on the larger ones. The
  concentration is no more than the difference in size accounts for.
- "Relations per unit" barely moves between bases: 15 to 17 of 28 in all of
  them, the principal directions included. No basis tried gives units that
  serve a few relations each.
- **The finer label gives the same answer.** Splitting each relation by the
  node types at its ends, a group still rests on 108 to 118 channels, and a
  channel matters to 21 to 22 of 39 groups against 23 to 24 for a random
  direction. Units do not sort by endpoint type any more than by relation.
- Principal directions concentrate a relation onto a few units because a few
  of them hold nearly all the variance, not because each serves its own
  relations.

### What it does not show

- **Layers 1 and 2 one unit at a time.** That needs the GAT forward pass and
  so the cluster. It matters most for the residual model, whose layer 3
  carries little.
- **Whether the pattern repeats across seeds.** The second-seed checkpoints
  are not on the laptop. The band result should repeat, since the layer
  statistics do; it has not been checked.
- **Labels of another kind.** Relation and endpoint type were tried. A unit
  could still be clean with respect to something that cuts across them, such
  as whether an edge has a near-twin in training, which the training session
  found is what a relation's score follows.
- Single-unit effects are small: for channels and random bases, 13 to 28% of
  (unit, relation) cells are more than 3 standard errors from zero. The comparison between bases is fair
  because all are measured the same way, but the absolute numbers are partly
  noise.
- One checkpoint per model, three random bases, and 5,000 ranking triples.

## Test 2: what training adds that a second seed also finds

Run with `python -m cleangat.stable`. Tables: [stable.md](stable.md).

What was run. Each trained layer is split, over all nodes, into three parts
that are uncorrelated and add up to the layer:

- **Before**: what the same layer of the untrained model predicts linearly.
- **Shared**: what the second seed's layer predicts of the remainder.
- **Own**: the rest.

![The three parts of each layer](figures/stable-parts.png)

### What it shows

**About a sixth of a layer is new and shared.** For the first seed; the
second seed gives the same shares to within two points.

| Model | Layer | Before | Shared | Own | Shared, with the stricter "before" |
|---|---|---|---|---|---|
| Plain | 1 | 70% | 16% | 14% | 3% |
| Plain | 2 | 75% | 12% | 13% | 4% |
| Plain | 3 | 74% | 18% | 8% | 7% |
| Residual | 1 | 67% | 15% | 18% | 6% |
| Residual | 2 | 63% | 15% | 22% | 5% |
| Residual | 3 | 63% | 16% | 21% | 6% |

- Two thirds to three quarters of every layer is linearly present in the
  untrained layer.
- The stricter "before" is node type, the text embedding and all the
  untrained layers together. Against that, 3 to 7% is new and shared. Most of
  what the two seeds agree on that the same untrained layer lacks is a
  re-weighting of type, text and neighbourhood averages that were already
  there one layer away.

**The shared part has very few directions of any size.** Number of directions
in the shared part that each hold more than 1% of the layer's variation:

| Model | Layer 1 | Layer 2 | Layer 3 |
|---|---|---|---|
| Plain | 1 | 2 | 3 |
| Residual | 0 | 0 | 1 |

- Seven directions in all, across six layers of 256 channels.
- The rest of the shared part is flat: it is worth 8 to 24 equal directions
  in the plain model and 40 to 47 in the residual model, none of them large.

**The few large ones are splits inside the lipid families.**

- Plain model, layer 3, the two largest (4.8% and 3.8% of the layer): one end
  is cardiolipin pathways, the other is triacylglycerol pathways or
  cardiolipin pathways with different chain names. 87 to 99% of each end is
  one node type from one source. Node type explains none of it, because both
  ends are pathways.
- Plain model, layer 2, the two largest: cardiolipin pathways against
  cardiolipin pathways, by chain name.
- Plain model, layer 1, the one large direction: triacylglycerol pathways
  against other pathways.
- The one direction in the residual model's layer 3 is the same kind.
- Below 1% of the layer the ends become mixed. In the residual model and in
  the plain model's layer 1 that is immediate: no node type above about 30%,
  no common source, tails near a bell curve, so no region to describe. In the
  plain model's layers 2 and 3 the lipid families still fill the ends of
  several of the smaller directions.

So what training adds reproducibly, and in a form large enough to see, is
finer separation inside the big redundant families that already dominated
the untrained layer. That is the structure the lipid relations rest on.

**The part specific to one seed does real work.** Layer 3, each part removed
at the decoder:

| Model | Part removed | Share of the layer's variation | Change in MRR |
|---|---|---|---|
| Plain | Before | 75% | −0.248 |
| Plain | Shared | 18% | −0.122 |
| Plain | Own | 7% | −0.083 |
| Residual | Before | 65% | −0.021 |
| Residual | Shared | 16% | −0.024 |
| Residual | Own | 19% | −0.016 |

- In the plain model the seed's own 7% costs a quarter of the model's MRR.
  `has_participant` loses 0.51 of its 0.86 without it, more than without the
  shared part (0.26).
- Per unit of variation, what is new matters two to five times more than
  what was there before, in both models. In the plain model the seed's own
  part matters most; in the residual model the shared part does.
- This agrees with the rotation and second-seed results: each run uses
  structure that another run does not reproduce.

### What it does not show

- **"Before" rests on one untrained model per architecture.** There are no
  untrained activations for the second seed's initial weights. A different
  random start would expose somewhat different combinations, so "new" is an
  upper bound. The stricter reference is a partial answer.
- **"Present" means linearly present.** Something an untrained layer holds
  in a nonlinear form counts as new here.
- **Shared between two seeds, not many.** Two seeds can agree by chance less
  than twenty would. With one pair there is no estimate of that.
- **The shared part is defined over nodes.** It finds directions whose
  values at nodes repeat across seeds. A function that repeats across seeds
  but is carried by different nodes' values would not appear.
- The descriptions are of the 2,000 nodes at each end and three example
  names. They are not labels and were not scored.

## Where this leaves "already clean"

| Reading of "clean" | Test | Result |
|---|---|---|
| A channel is the thing to describe | Labels against random blends and untrained channels | No |
| The basis the model uses is the unit | Rotation, second seed | Used, but different in every run |
| A unit serves few relations, or few relation and endpoint-type groups | One unit at a time, three bases | No, in any basis tried |
| A unit is what seeds share and training adds | Three-part split | Up to 3 per layer of any size, all lipid-family splits |

- The model's reproducible, trained content is a subspace, mostly small in
  every direction, plus a handful of larger directions that sharpen the lipid
  families.
- Relations differ in which part of the spectrum they need, and that is the
  clearest structure found: easy, redundant relations on the largest few
  directions, harder ones on the middle and the tail.
- Neither reading yields a set of units worth a labelling pass. A pass over
  the seven large shared directions would mostly re-describe lipid chain
  patterns that the principal-direction labels already found.

## What could be done next

None of this has been started.

- **Layers 1 and 2 one unit at a time**, and the layer-3 tables for the
  second seed. One cluster job of about the size of the rotation test. Worth
  doing only for the residual model's layer 1, where its relation structure
  is set.
- **A label that cuts across relations.** Repeat the single-unit test with
  edges grouped by whether they have a near-twin in training. Laptop only for
  layer 3, and it needs the twin measure from the training session's branch.
- **Take the families out.** A ninth of the nodes are near-identical lipid
  pathways and species, and every test so far finds them first. Collapsing
  them and retraining would show whether anything else is reproducible. That
  is a training change and belongs with the other session.

## Where the numbers come from

- `data/stable.json`
- `data/relations/plain.json`, `data/relations/residual.json`, and the
  single-unit tables beside them
- `data/rotation/plain/checkpoint_epoch_0005.json`,
  `data/rotation/residual_layernorm/checkpoint_epoch_0012.json`
