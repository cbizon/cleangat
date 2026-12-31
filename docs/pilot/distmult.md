# Why does DistMult win?

> **Warning, 31 December 2026: the scores of trained models here are wrong.** Training leaked which edges were held out. See [the
> summary](../summary.md) for what is and is not affected. The models are being rerun.

*Written 28 December 2026. Follows [is it a GAT problem?](other-models.md) and
[is it a ROBOKOP problem?](other-graphs.md). Every term (overlap, stand-in,
twin, fixed and free vectors) is defined in
[what we learned](../what-we-learned.md). Each section says what was run and
then what came out. The figures are drawn by `python -m cleangat.distmult_page
figures` from the small result files the runs wrote.*

## The answer

DistMult beats everything else we trained, on all four graphs. In order of how
much each thing was measured to matter on ROBOKOP (validation MRR, the GAT is
0.386 and DistMult 0.543):

1. **Each node has its own free vector, and it starts very small.** At one
   learning rate (0.001, the only one the GATs were given), every model with
   a small-start free vector scores 0.49 to 0.56, with or without GAT layers
   and under either scorer. No model without a free vector scores above 0.39.
   The start is as important as the vector: from a large start, free vectors
   alone score 0.382 under the product and 0.360 under the MLP, no better
   than the GAT. A learning rate ten times higher makes up much of that for
   the MLP (0.484).
2. **The product score beats the MLP scorer, by less.** From a small start
   0.543 against 0.490 at the same rate, or against 0.506 with the MLP at its
   better rate. From a large start 0.382 against 0.360 at the same rate.
3. **Message passing over the free vectors does not help on any of the three
   graphs tested, and the cost on ROBOKOP is small.** FB15k-237: 0.591 with
   no GAT layers, 0.507 with one, 0.533 with three. ROBOKOP: 0.562 with none
   after 50 epochs, 0.531 with three after 20. At epoch 20 the model with no
   layers was at 0.545 on the validation sample, against a best of 0.530 for
   the model with layers, so about half of the 0.03 gap is the longer
   training (section 5).
4. **Size helps but is not the reason.** DistMult keeps improving up to 512
   numbers per node (0.585), yet with 32 numbers per node it already
   matches the GAT's 256 (0.407 against 0.386).

Things that were measured and are **not** the reason:

- **Symmetry of the score, or the way we rank.** Removing every candidate
  that a symmetric score is bound to get wrong moves DistMult from 0.543 to
  0.546.
- **Training budget.** DistMult passes the GAT's best score in its third
  epoch, six minutes into training.
- **A better sense of which nodes are alike.** The GAT's vectors follow
  neighbourhood overlap as closely as DistMult's do. A lookup that uses the
  GAT's own vectors to find look-alikes scores 0.416, above the GAT itself.

On the guess that not doing message passing is a big part of it: it is the
smaller part. Giving the GAT a free vector per node, started small and scored
by the product, takes it from 0.386 to 0.531 with its layers still in place.
Taking the layers away as well gives 0.562. One caution on every GAT number:
no GAT was tried at a second learning rate, while the models with free
vectors alone had two.

The best model in this page is not DistMult. It is a free vector per node
added to a projection of the node's text and categories, started small,
scored by DistMult's product, with no message passing: 0.562 on validation
and on test, against DistMult's 0.543 on both. It also keeps most of what
text gives on edges with nothing to copy: 0.49 there, against 0.16 for
DistMult and 0.65 for the GAT.

What is conjecture is marked as such in each section and collected at the
end.

## 1. What our DistMult is

Read from `src/cleangat/kge.py`, PyTorch Geometric 2.6.1's
`torch_geometric.nn.kge.DistMult`, and the saved `config.json` of the run
every page reports (`other-models/runs/distmult_lr0.001` on Hatteras).

- **The model.** One vector of 256 numbers for each of the 316,952 nodes and
  one for each of the 207 relations. Nothing else: no text, no categories, no
  neighbours, no bias. 81,192,704 trained numbers, against the GAT's
  1,389,793.
- **The score** of an edge from s to o with relation r is
  `sum over d of e_s[d] * w_r[d] * e_o[d]`. Written with matrices it is
  `e_s' diag(w_r) e_o`: a bilinear form whose matrix is diagonal and belongs
  to the relation. Swapping s and o gives the same number, so the score is
  symmetric: DistMult cannot tell "s r o" from "o r s".
- **As a factorisation.** Stack one nodes-by-nodes table per relation, with 1
  where the edge exists. DistMult approximates every table as
  `E diag(w_r) E'` with the same node matrix `E` for subjects and objects and
  for every relation. That is a low-rank factorisation of the stack of tables
  in which a relation can only choose how much each of the 256 shared
  directions counts. It is the same family as matrix factorisation in
  recommender systems, fitted here by gradient steps on sampled entries with a
  logistic loss, not by an exact decomposition.
- **The loss.** Binary cross-entropy on the score, the loss the GAT uses.
  This is not PyTorch Geometric's own DistMult loss, which is a margin between
  a true and a false edge.
- **Negatives.** 4 per true edge, made by replacing the subject or the object
  (half each) with a node drawn from the same position of the same relation in
  training, in proportion to how often it appears there. A draw that lands on
  a real edge is redrawn; one still real after 16 tries is left out (449,006 of
  26.6 million per epoch).
- **Training.** Batches of 4,096 true edges, sparse Adam at 0.001, 50 epochs,
  seed 0. No dropout, weight decay, normalisation or reciprocal relations.
  The epoch kept is the one with the best MRR on 20,000 sampled validation
  edges: epoch 48. A second run at 0.01 was worse (0.527 against 0.549 on that
  sample).
- **The start.** PyTorch Geometric draws the node vectors uniformly within
  ±0.0044 (Xavier initialisation for a table of this shape). Section 4 shows
  this matters a great deal.
- **Cost.** 16 CPU cores on Hatteras, 90 seconds an epoch, 81 minutes in all.
  The saved model is 325 MB. A GAT epoch is 16 minutes on an H100 and 96
  minutes on 48 of the same cores.
- **Scores.** Validation 0.543, test 0.543, on every held-out edge.

## 2. Are we really running DistMult on all of ROBOKOP?

On all of the graph this project uses, yes. On all of ROBOKOP, no.

- **What it was trained on:** every one of the 6,653,118 training edges of
  the filtered graph (316,952 nodes, 7,392,256 edges, 207 relations), every
  epoch. Nothing was subsampled.
- **What that graph is:** ROBOKOP Baseline 1.0.5 has 5,079,734 nodes and
  90,839,673 edges. Our filter keeps 6% of the nodes and 8% of the edges. It
  drops organism-taxon nodes and their 67 million edges, non-human genes and
  proteins, text-mined edges and implied `subclass_of` edges, then removes
  poorly connected nodes.
- **Why it is cheap at this size.** Three choices, all shared with the GAT:
  - *Sampled negatives.* Each true edge is scored against 4 false ones. The
    usual alternative for these models scores each true edge against every
    node ("1-to-all"), which here is 316,952 scores per edge and side where
    we compute 5 per edge: about 127,000 times as many scores per epoch.
  - *Sparse updates.* A batch touches at most 41,000 of the 316,952 node
    vectors, and only those are changed.
  - *Sampled ranking.* A held-out edge is ranked against 999 candidates, not
    against every node.
- **What would be hard.**
  - *1-to-all training or full ranking on this graph.* Full ranking of the
    validation split is 739,038 queries times 316,952 nodes, 234 billion
    scores. That is a GPU job. We have not done it, so our MRRs are not
    comparable with published ones (the synthesis says so too).
  - *The unfiltered graph.* 5.1 million vectors of 256 numbers is 5.2 GB,
    which fits in memory. An epoch over 91 million edges with 4 negatives each
    would take about 20 minutes at our rate, so 50 epochs is under a day on 16
    cores. This is an estimate from our measured rate, not something we ran.
    1-to-all scoring against 5.1 million nodes is what would not fit.
- So if DistMult on ROBOKOP was remembered as too big, that is true of the
  usual way of training and scoring it on the whole graph, and not of what we
  ran.

## 3. What was run for this page

Everything uses the shared protocol: the same split, the same 4 negatives,
the same loss, and ranks for every validation edge against the same 999
candidates, saved per edge. One seed per run. ROBOKOP is the main graph;
FB15k-237 and Hetionet are used where a question needs many retrainings.
All runs are on Hatteras CPUs. `hatteras/distmult.sh` lists them.

- **The two GATs with a free vector per node** that an earlier session
  started (with and without text; large start, MLP scorer). They take 96
  minutes an epoch. Both finished 20 epochs; their best epochs were 19 (with
  text) and 15 (without).
- **A DistMult score on the GAT.** A new option, `cleangat.train
  --scorer distmult`: the GAT's final vectors are scored by DistMult's product
  with one weight vector per relation, in place of the MLP.
- **A choice of start for free vectors**, in both trainers
  (`--node-vector-init`, `--node-init`): "large" is a standard normal draw,
  PyTorch's default and what the earlier free-vector runs other than
  DistMult and RotatE used; "small" is PyTorch Geometric's draw for DistMult,
  about 400 times smaller on ROBOKOP.
- **A grid on FB15k-237**, all cells trained by the GAT's trainer so that
  only the named things differ: free vectors with a small or a large start;
  zero, one or three GAT layers over them; the MLP scorer or DistMult's
  product. Zero layers with the product is DistMult itself. The three-layer
  cells with a small start were repeated on Hetionet, 30 epochs.
- **Three ROBOKOP models from the same trainer**, each a free vector added to
  a linear projection of the node's text and categories, scored by the
  product: with no layers and a small start, with no layers and a large
  start (50 epochs each), and with the GAT's three layers and a small start
  (20 epochs, best 19). And the GAT over text alone with the product in place
  of its MLP (20 epochs, best 6). **The no-layer runs had 50 epochs and the
  layered runs 20**, because a layered epoch takes 96 minutes on 48 cores
  and a no-layer one 3 minutes on 32.
- **Learning rates.** Free vectors alone on ROBOKOP were trained at 0.001 and
  0.01, except the product from a large start, at 0.001 only. Every GAT and
  every model that reads text was trained at 0.001 only. Comparisons of
  start, scorer or layers below are within one rate unless they say
  otherwise.
- **DistMult at 16, 32, 64, 128 and 512** numbers per node on ROBOKOP and
  FB15k-237.
- **Measurements on the trained models** (`cleangat.distmult_probe`):
  vectors compared with neighbourhood overlap; a lookup that uses a model's
  vectors to find look-alikes; candidates a symmetric score must get wrong;
  whether a model can tell an edge from the same edge turned round; and each
  model's ranks on edges it was trained on.

## 4. Free vectors, their start, and the score

**What was done.** Every ROBOKOP model below was ranked on all 369,519
validation edges. "No twin" is the 55% of a 30,000-edge sample whose best
stand-in overlap is below 0.5.

![ROBOKOP models by what a node's vector is made from, how it starts and how it is scored](figures/distmult-ladder.png)

Validation MRR on ROBOKOP. Filled dots: every validation edge. Hollow dots:
sampled edges with no twin. Orange: a free vector per node and no message
passing. Blue: message passing. Grey: neither. Black: no model. The number
ending each label is the learning rate. Every run
is at its best epoch by validation: of 50 for the orange rows, of 20 for the
blue and grey ones.

**What came out.**

- **Free vectors alone, by start, scorer and learning rate:**

  | Start | Scorer | Rate 0.001 | Rate 0.01 |
  |---|---|---|---|
  | Small | Product (DistMult) | 0.543 | 0.520 |
  | Small | MLP | 0.490 | 0.506 |
  | Large | Product | 0.382 | not run |
  | Large | MLP | 0.360 | 0.484 |

  Validation MRR on every ROBOKOP validation edge; 256 numbers per node, no
  layers, no text, 50 epochs, best epoch.

- **The start matters to both scorers.** At 0.001 a small start is worth 0.16
  to the product and 0.13 to the MLP. At 0.01 it is worth only 0.02 to the
  MLP. Both large-start runs at 0.001 were still improving at their last
  epoch, so part of what a small start or a higher rate gives may be speed.
  That was not checked with longer runs.
- **The product is ahead of the MLP at each start, at the same rate of
  0.001**: by 0.05 from a small start and 0.02 from a large one. With each at
  its better rate from a small start, by 0.04.
- **The earlier page's gap mixed three things.** It compared DistMult (small
  start, 0.001) with free vectors under the MLP (large start, 0.01) and read
  the 0.06 as the scorer's.
- **A free vector is not enough by itself.** At 0.001 from a large start
  neither scorer beats the plain GAT (0.386).
- **One GAT is among the top models.** Over small-start free vectors and
  text, scored by the product, it reaches 0.531. The GATs without free
  vectors are at 0.386 and 0.390.
- **Adding the node's text to the free vector helps a little overall and a
  lot where nothing can be copied.**

  | Model | All edges | No twin | No stand-in at all |
  |---|---|---|---|
  | Free vectors + text, small start, product, no layers | 0.562 | 0.304 | 0.488 |
  | DistMult | 0.543 | 0.264 | 0.156 |
  | DistMult, 512 numbers per node | 0.585 | 0.325 | 0.198 |
  | GAT | 0.386 | 0.187 | 0.646 |

  Validation MRR on ROBOKOP. "No twin" and "no stand-in" are 16,454 and 621
  edges of the 30,000-edge sample. The first row is at 256 numbers per node;
  it was not run at 512.

  On test the first row scores 0.562 and DistMult 0.543. On edges with no
  twin it is at DistMult's level for well connected nodes and near the
  GAT's for poorly connected ones (0.52 at degree 2 to 7, where DistMult
  scores 0.26 to 0.31 and the GAT 0.54 to 0.61).
- **The same model from a large start scores 0.511**, so the start matters
  with text present too.

![ROBOKOP models by best stand-in overlap, and by degree on edges with no twin](figures/distmult-curves.png)

Left: validation MRR against best stand-in overlap, 30,000 sampled edges,
the same edges for every line. Right: the same against the number of
training edges of the edge's less connected node, on edges with no twin only.
Bins with fewer than 50 edges are left off.

- **DistMult's lead over the GAT is between 0.2 and 0.8 overlap**, as the
  synthesis found. The free-vector-plus-text model lies on DistMult's curve
  there and above it below 0.2 (0.20 against 0.10 in the first tenth).
- **Giving the GAT free vectors lifts the middle of its curve** (0.49 against
  0.32 at 0.5 to 0.6 overlap), and a small start with the product lifts it
  further (0.61). The same model with no layers is at 0.68 there.
- **Between 0.2 and 0.8 overlap the layers cost 0.05 to 0.09; where nothing
  can be copied they help.** On edges with no stand-in the model with layers
  scores 0.60 and the same model without 0.49. Those are 2% of edges.
- **By degree, on edges with no twin, the models split in two.** The ones
  that read text score 0.5 to 0.65 on nodes with under 8 edges and fall to
  0.1 to 0.15 above 32. DistMult is flat at 0.2 to 0.3. The two models with
  small-start free vectors and text follow the text models at low degree and
  come near DistMult at high degree (above 32: 0.24 to 0.27 with no layers,
  0.20 to 0.24 with layers).

**The same on FB15k-237**, with the GAT's trainer for every cell:

![Validation MRR by layers of message passing, start and scorer, on FB15k-237](figures/distmult-grid.png)

Each point is one training run of free vectors (256 numbers, no other node
input) under the GAT's trainer. Horizontal: how many GAT layers the vectors
pass through before scoring. Orange: DistMult's product. Blue: the MLP
scorer. Solid: small start. Dotted: large start. 600 epochs with no layers,
300 with one or three; each run's best epoch, ranked on all 17,535 validation
edges.

- **Zero layers, small start, product reproduces DistMult** on FB15k-237:
  0.591 against 0.594 from the embedding trainer. So the GAT's trainer is not
  what holds the GAT back.
- **Start:** with no layers, small against large is 0.591 against 0.483 for
  the product and 0.510 against 0.467 for the MLP.
- **Scorer:** with no layers and a small start, the product beats the MLP by
  0.08 (0.591 against 0.510).
- **From a large start the scorer makes little difference** (0.483 against
  0.467 with no layers, 0.473 against 0.476 with three).
- Every run in this grid is at 0.001.
- **The embedding trainer agrees at that rate.** Free vectors under the MLP
  there score 0.467 from a large start and 0.512 from a small one, and
  DistMult 0.482 and 0.594. At 0.01 the MLP scores 0.493 and 0.513, so there
  too the higher rate makes up for part of the large start. On Hetionet
  DistMult from a large start scores 0.493 against 0.583, both at 0.001.

## 5. Does message passing hurt once a free vector is there?

**What was done.** Two comparisons in which the only difference is the GAT
layers.

- FB15k-237: the grid above, read left to right.
- ROBOKOP: free vectors (small start) added to the text, scored by the
  product, with no layers and with the usual three GAT layers. Same trainer,
  batches, learning rate and seed, but not the same length: 50 epochs with
  no layers and 20 with three. So the two are compared both at their best
  epochs and at equal epochs.

![Training loss and validation MRR by epoch for the ROBOKOP models](figures/distmult-training.png)

Left: training loss, on a log scale. Right: MRR on 20,000 sampled validation
edges after each epoch. The GAT runs are 20 epochs long, the others 50.

**What came out.**

- **Layers never beat no layers once training is under way.**

  | Graph | Compared at | No layers | One layer | Three layers |
  |---|---|---|---|---|
  | FB15k-237 | best epoch (of 600; of 300 with layers) | 0.591 | 0.507 | 0.533 |
  | Hetionet | epoch 30 | 0.567 | | 0.481 |
  | ROBOKOP (free vector + text) | epoch 1 | 0.343 | | 0.393 |
  | ROBOKOP (free vector + text) | epoch 5 | 0.464 | | 0.463 |
  | ROBOKOP (free vector + text) | epoch 10 | 0.514 | | 0.500 |
  | ROBOKOP (free vector + text) | epoch 15 | 0.531 | | 0.526 |
  | ROBOKOP (free vector + text) | epoch 20 | 0.545 | | 0.523 |
  | ROBOKOP (free vector + text) | best epoch (of 50; of 20 with layers) | 0.562 | | 0.531 |

  Validation MRR of free vectors with a small start scored by the product.
  Rows at the best epoch: all validation edges. Rows at a numbered epoch: the
  20,000 edges sampled after each epoch. Hetionet's no-layer column is
  DistMult from the embedding trainer, which FB15k-237 shows to be the same
  model.

- **With the MLP scorer the layers change little** on FB15k-237: 0.510,
  0.504 and 0.497 from a small start.
- **On ROBOKOP the layers cost 0.031 as run, and about 0.015 at equal
  length.** The first is 0.562 against 0.531, each at its best epoch, on all
  validation edges (the same on test). The second is the best of the first 20
  epochs of each on the validation sample: 0.545 against 0.530. One seed
  each, and two GAT seeds differ by about 0.01, so the equal-length gap is
  not much more than noise. What can be said firmly is that the layers do not
  help overall.
- **The model with layers was close to flat at the end**: 0.523 to 0.530 over
  its last six epochs. The model without gained 0.020 between epochs 20 and
  50. Whether the layered one would also gain from 30 more was not run.
- **What the layers do add is on edges with no stand-in**: 0.60 against 0.49.
- **The earlier session's GATs with free vectors** (large start, MLP
  scorer), finished: 0.464 with text and 0.361 without (the same on test),
  against 0.386 for the GAT with text alone and 0.298 for the GAT with fixed
  random vectors. So a free vector adds 0.06 to 0.08 to a GAT at the same
  rate. **These two runs do not show that layers cost anything.** They were
  trained at 0.001, where the matching model with no layers (free vectors,
  large start, MLP) scores 0.360, level with the GAT without text at 0.361.
  That pair also differs in trainer and length (50 epochs without layers, 20
  with). The 0.484 this page used before is from a rate of 0.01, which no GAT
  was given. The evidence on layers is the small-start product pairs in the
  table above.
- **Start and scorer matter inside the GAT too, given free vectors.** The
  GAT over free vectors and text scores 0.531 with a small start and the
  product, and 0.464 with a large start and the MLP. For the GAT over text
  alone the scorer makes no difference: 0.390 against 0.386.
- **Fit.** How each model ranks 100,000 sampled edges *it was trained on*,
  against the usual 999 candidates:

  | Model | MRR, training edges | MRR, validation edges |
  |---|---|---|
  | DistMult | 0.783 | 0.543 |
  | Free vectors + text, small start, product, no layers | 0.759 | 0.562 |
  | Free vectors, large start, MLP scorer (rate 0.01) | 0.648 | 0.484 |
  | RotatE | 0.549 | 0.455 |
  | GAT | 0.402 | 0.386 |

  Each model's best epoch, ranked with `cleangat.evaluate --split train
  --limit 100000`. For the GAT the ranked edge is also present as a message,
  which can only help it.

  The GAT ranks edges it was trained on barely better than edges it has never
  seen. It is not memorising and failing to generalise; it is not fitting.
  Its training loss levels off at 0.22 where DistMult's reaches 0.04 (left
  panel above). The models that fit more also generalise more. With 1.4
  million shared weights against 81 million the GAT has much less room to
  fit, but section 6 shows DistMult squeezed to 32 numbers a node still
  matching it, so room is not the whole story. Why the GAT's fit stops where
  it does was not isolated.

## 6. Is DistMult simply memorising with more parameters?

**What was done.** DistMult retrained at five other sizes on ROBOKOP (50
epochs) and FB15k-237 (600 epochs), everything else as in section 1.

![DistMult's validation MRR against vector size on ROBOKOP and FB15k-237](figures/distmult-sizes.png)

Validation MRR on every validation edge against the numbers in each node's
vector. Dashed: the GAT with 256 channels. Dotted: the similarity lookup.

**What came out.**

- **It grows with size and has not levelled off at 512**: ROBOKOP 0.350,
  0.407, 0.460, 0.503, 0.543, 0.585 from 16 to 512; FB15k-237 0.383, 0.441,
  0.498, 0.547, 0.594, 0.621.
- **It does not need the size to beat the GAT.** At 32 numbers per node
  (10 million weights) it is ahead of the GAT on ROBOKOP, and at 16 it
  matches the GAT on FB15k-237 (0.383 against 0.388).
- **Small vectors lose most on edges with no twin**: at 16 numbers DistMult
  scores 0.088 there, below the lookup's 0.143, and 0.264 at 256. Copying
  from a near-identical node needs little room; using a partial look-alike
  needs a lot.
- **Budget.** DistMult's validation MRR by epoch is 0.264, 0.341, 0.392: it
  passes the GAT's best (0.389, at epoch 12 of 20) in its third epoch. Each
  epoch shows both models the same 6.65 million true edges and 26 million
  false ones.

## 7. Is DistMult just a better measure of likeness?

In a trained DistMult, two nodes with the same edges are pulled to the same
vector. If that were all, DistMult would be the similarity lookup with a
learned, softer likeness.

**What was done.**

- *Vectors against overlap.* 2,000 nodes with at least 5 training edges were
  sampled. From every pair they form with another node, up to 5,000 pairs
  were kept per tenth of neighbourhood overlap, plus 4,803 pairs that share
  nothing. The cosine of the two nodes' vectors was taken for DistMult, the
  GAT's final layer, the free vectors under the MLP, RotatE, and vectors from
  a plain factorisation (SVD, 256 dimensions) of the nodes-by-neighbourhood
  table, which involves no training.
- *A lookup by vectors.* The similarity lookup, with one change: a node's
  look-alikes are its nearest nodes by cosine of a model's vectors, where the
  original uses neighbourhood overlap. To answer "S r ?", a candidate scores
  the summed weight of S's look-alikes that have that edge in training. Run
  on all 369,519 validation edges, same candidates and tie-breaks. Nine
  settings were tried (10, 50 or 200 nearest nodes; weight cosine to the power
  1, 2 or 8) and the best by validation MRR is reported, so each number is
  tuned on the split it is reported on. The best was at the edge of the grid
  (200 nodes, power 8) for most.

![Cosine of two nodes' vectors against the overlap of their neighbourhoods](figures/distmult-likeness.png)

The median pair in each tenth of overlap; the band holds the middle half of
pairs.

![Each model beside a lookup that uses its vectors, by overlap and by degree](figures/distmult-lookups.png)

Left: MRR against best stand-in overlap for a 30,000-edge sample. Right: the
same predictors against the degree of the edge's less connected node, on
edges with no twin only. Bins with fewer than 50 edges are left off.

**What came out.**

- **DistMult's vectors do follow overlap**: the median cosine is 0.09 for
  pairs sharing nothing, 0.6 at half overlap and 0.97 above 0.7.
- **So do the GAT's, just as closely.** The rank correlation of cosine with
  overlap over the sampled pairs is 0.90 for both. Of a node's 10 nearest
  nodes by cosine, 40% are twins under DistMult and 36% under the GAT.
- **A lookup by DistMult's vectors gets halfway from the overlap lookup to
  DistMult**: 0.456, against 0.374 for overlap and 0.543 for DistMult. Its
  gain over the overlap lookup is at partial overlap, as DistMult's is.
- **A lookup by the GAT's vectors beats the GAT**: 0.416 against 0.386, and
  by 0.09 to 0.17 between 0.3 and 0.8 overlap. The GAT's vectors hold a
  usable likeness that its own scorer does not get out of them. The GAT is
  clearly ahead of that lookup only below 0.1 overlap (0.21 against 0.09)
  and on poorly connected nodes, where its text counts.
- **The untrained factorisation is worse than counting overlap**: 0.349. Low
  rank alone is not what helps; training on the task is.
- **RotatE is exactly its own lookup**: 0.455 both ways.
- **What DistMult adds over a lookup by its own vectors is 0.09**, between
  0.3 and 0.8 overlap. Two differences could account for it and were not
  separated: its score weighs the 256 directions differently for each
  relation, where the lookup uses one cosine for all; and it compares the
  query node with the candidate directly, where the lookup only compares the
  query node with other nodes that have the edge.

By degree, on edges with no twin, DistMult is flat on ROBOKOP (0.2 to 0.3)
and the lookup by its vectors tracks it about 0.05 lower. The GAT's lead at
degree 1 to 15 is the text.

## 8. Symmetry, relations, and whether our ranking flatters DistMult

**What was done.**

- For each relation: the share of its edges that also exist the other way
  round, and how far its subjects and objects are the same set of nodes.
- *Reverse rivals.* A symmetric score gives "c r s" and "s r c" the same
  number. So when ranking "s r ?", a candidate c with "c r s" in training is
  one DistMult was trained to score highly, wrongly. Every query's 999
  candidates were checked for these.
- Each model was ranked again with reverse rivals removed from the
  candidates (`cleangat.evaluate --filter-reversed`). The change is what they
  cost.
- *Direction.* For validation edges whose two nodes could each sit at either
  end of the relation, and whose reverse is not a known edge, each model was
  asked which of "s r o" and "o r s" it scores higher.

![The 30 largest relations: DistMult's MRR minus RotatE's and minus the GAT's](figures/distmult-relations.png)

Validation MRR per relation, all edges of the relation, with its number of
validation edges. "Same kind of node at both ends": the relation's subjects
and objects overlap by at least 15%.

**What came out.**

- **DistMult's lead is in the large relations that join two different kinds
  of node**: `expressed_in` 0.84 against the GAT's 0.23, `has_adverse_event`
  0.51 against 0.08, `located_in`, `causes`, `actively_involved_in`,
  `has_phenotype`. In these direction is given by the node types, so a
  symmetric score loses nothing.
- **It trails on hierarchy relations between nodes of one kind**:
  `subclass_of` 0.43 against the GAT's 0.64 and RotatE's 0.58, `has_part`,
  `related_to`, `occurs_in`. Whether that is the symmetry, or the missing
  text, or both was not separated; RotatE, which has no text either but is
  not symmetric, recovers most of the gap on `subclass_of`.
- **Reverse rivals are common but cost DistMult almost nothing.** 11% of
  queries have at least one, nearly all in gene-to-gene relations
  (`directly_physically_interacts_with` 69% of queries, `regulates` 67%).
  With them removed:

  | Model | Usual ranking | Reverse rivals removed |
  |---|---|---|
  | DistMult | 0.543 | 0.546 |
  | RotatE | 0.455 | 0.456 |
  | Free vectors, MLP scorer | 0.484 | 0.485 |
  | GAT | 0.386 | 0.387 |

  Validation MRR over all edges; the candidates are the same draw, with on
  average 1.3 of 788 removed.

  Queries with a reverse rival are hard for every model (0.09 to 0.12), the
  symmetric one no more than the others. Those relations are the ones with
  nothing to copy.
- **DistMult cannot tell direction, and the other models can only partly.**
  48,001 of the 369,519 validation edges (13%) can be asked.

  | Model | Scores the true direction higher |
  |---|---|
  | DistMult | 50% (every pair ties) |
  | GAT | 63% |
  | Free vectors, MLP scorer | 72% |
  | RotatE | 73% |

- **Does our ranking flatter a symmetric model?** It never asks the question
  DistMult must fail: the reversed edge is not among the candidates, because
  candidates replace one end and keep the relation's roles. Had it been
  asked, DistMult would lose on 13% of edges where the others are right two
  times in three. Within the ranking we do run, symmetry costs 0.003. So the
  protocol hides a real weakness of DistMult, and that weakness is not why it
  scores well.

## 9. What this suggests trying in a GNN

Only what the measurements above support. Each item says what supports it.

- **Give every node a free vector beside its text, started small, and score
  with DistMult's product.** With no layers at all this is the best model
  here (0.562), and it keeps most of the text's advantage on edges with
  nothing to copy (0.49). It is the baseline any GNN on this task now has to
  beat, and it trains in two and a half hours on 32 CPU cores.
- **Do not add GAT layers on top of it expecting a higher score.** They cost
  0.03 on ROBOKOP as run (0.015 at equal length), 0.06 to 0.08 on FB15k-237
  and 0.09 on Hetionet, and an epoch takes 32 times as long. The one place
  they help is edges with no stand-in (0.60 against 0.49), which are 2% of
  ROBOKOP's.
- **Swapping the MLP scorer for the product changes nothing in a GAT without
  free vectors.** ROBOKOP 0.390 against 0.386, FB15k-237 0.413 against
  0.388, Hetionet 0.172 against 0.200.
- **Start free vectors small.** At a rate of 0.001 it is worth 0.16 to
  DistMult, 0.13 to free vectors under the MLP and 0.05 to the
  free-vector-plus-text model on ROBOKOP, and 0.11 on FB15k-237. PyTorch's
  default for an embedding table is the large start.
- **Try the GAT at a second learning rate.** None was. The rate moved free
  vectors under the MLP from 0.360 to 0.484, so a GAT number at one rate is
  not known to be its best.
- **Look at fit before anything else.** The GAT ranks its own training edges
  at 0.40. Everything here that raised the fit raised the held-out score
  with it. A change to the GNN that does not move its training-edge MRR is
  unlikely to move the rest.
- **Do not expect width alone to do it.** DistMult at 32 numbers per node
  matches the GAT at 256.

Not suggested, because nothing here supports it: making the score
asymmetric. Symmetry cost DistMult 0.003 under our ranking.

## What is measured and what is conjecture

Measured:

- Every ROBOKOP number above is on all 369,519 validation edges against the
  shared candidates, except the training-edge MRRs (100,000 sampled training
  edges) and the bins by overlap and degree (30,000 sampled edges).
- The start, scorer, layers and size comparisons each change one thing, at a
  learning rate of 0.001, except that the ROBOKOP layer comparison also
  differs in length.

Conjecture or not checked:

- **Why a small start matters so much.** Not checked.
  A large start gives random scores of order 1 before training, where a small
  start gives zeros; that this is the cause is a guess.
- **Why layers over free vectors cost.** Not checked. The GAT's
  training samples neighbours and hides the edges being scored, either of
  which could be it.
- **Why the GAT does not fit its training edges.** Not isolated.
- **Which of the two differences in section 7** gives DistMult its 0.09 over
  a lookup by its own vectors.
- **Whether `subclass_of` is lost to symmetry or to missing text.**

Limits:

- One seed per run. Two GAT seeds differ by about 0.01.
- **Unequal lengths on ROBOKOP.** No-layer runs had 50 epochs and layered
  runs 20 (section 5 gives both comparisons).
- Three runs were cancelled after about an epoch when the cluster filled up
  and are not reported: the large-start three-layer cells on Hetionet, and a
  ROBOKOP GAT over large-start vectors with the product score.
- **Learning rate.** No GAT was tried at a second rate; free vectors alone
  had two. Where the page shows one number for free vectors under the MLP
  from a large start (the fit, likeness, lookup and symmetry sections) it is
  the 0.01 run, and RotatE's is also 0.01. DistMult's and the GAT's are
  0.001.
- The lookup by vectors is tuned on the validation split it is scored on.
- Nothing here ranks against every node, so no number is comparable with a
  published one.

## Where things are

| What | Where |
|---|---|
| Job list | `hatteras/distmult.sh`, `hatteras/distmult-lookalikes.sh` |
| Scorer and start options | `cleangat.model`, `cleangat.train`, `cleangat.kge` |
| Vectors, lookup by vectors, reverse rivals, direction | `cleangat.distmult_probe` |
| Run collection and figures | `cleangat.distmult_page` |
| Runs, ranks, vectors | Hatteras, `~/cleangat/distmult/{runs,probe,results}` |
| Small result files | `data/distmult/` in this worktree (not in git) |
