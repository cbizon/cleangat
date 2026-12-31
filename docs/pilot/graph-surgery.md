# Is it the look-alike structure? Changing two graphs to find out

> **Warning, 31 December 2026: the scores of trained models here are wrong.** Training leaked which edges were held out. See [the
> summary](../summary.md) for what is and is not affected. The models are being rerun.

*Written 28 December 2026. Follows [what we learned](../what-we-learned.md),
which defines every term used here (neighbourhood, overlap, stand-in, best
stand-in overlap, twin, fixed and free vectors). Figures and tables are drawn
by `python -m cleangat.graph_surgery_report write`; the sentences are written
by hand.*

## The question

On ROBOKOP the GAT scores no better than a similarity lookup that has no
model in it (0.386 against 0.374). On FB15k-237 it is well ahead (0.388
against 0.263). ROBOKOP is full of look-alikes: 45% of its held-out edges
have a twin. FB15k-237 has few: 7%.

The hypothesis: the look-alikes are the reason. Where a node sits among many
near-copies of itself, message passing mostly passes messages among the
copies, and the GAT learns nothing a lookup could not do.

The test: change each graph to look like the other and watch the GAT's lead
over the lookup, on the same edges.

- **1A.** Add near-copies of nodes to FB15k-237.
- **1B.** Take look-alikes out of ROBOKOP.
- **A direct look** at where the trained ROBOKOP GAT's attention goes.

## The answer

**Partly. The look-alike structure decides how well the lookup does, and so
most of the gap. It also hurts the GAT, by a smaller amount. Taking the
look-alikes away does not give the GAT a lead worth the name.**

- **Adding twins to FB15k-237 turns it into ROBOKOP, as far as this
  comparison goes.** With 25% of nodes cloned, 45% of validation edges have
  a twin, as in ROBOKOP, and the GAT's lead of 0.13 is gone: 0.387 against
  the lookup's 0.398.
- **That is nearly all the lookup rising.** The lookup goes from 0.26 to
  0.75 as twins are added. The GAT does not rise at all. It goes from 0.390
  to 0.354.
- **The GAT does not use the added twins.** On edges that a clone gave a
  stand-in, the GAT scores 0.35 to 0.49 and the lookup 0.59 to 0.75.
- **Copies hurt the GAT where they cannot help.** Clones that copy training
  edges only give no held-out edge a twin, and the lookup does not move
  (0.26). The GAT falls with every dose: 0.390, 0.365, 0.344, 0.328, 0.299.
  This is the "overwhelmed" part of the hypothesis, and it is there.
- **The reverse does not hold on ROBOKOP.** Thinned until it has fewer twins
  than FB15k-237, the GAT with text leads the lookup by 0.03, not 0.13, and
  most of that was already there on those edges before anything was
  removed. With fixed random vectors, which is what FB15k-237 has, the GAT
  is behind the lookup by 0.03.
- **Thinning does help the GAT a little.** On the same edges, the GAT
  trained on the thinned graph beats the one trained on the whole graph by
  0.004 to 0.009 with text and by 0.016 to 0.020 without. The direction is
  the hypothesis's; the size is a tenth of the FB15k-237 lead.
- **In the trained ROBOKOP GAT, a node with many twins does hear mostly from
  its twins.** For nodes with 1,000 or more twins, 58% of the weight two
  steps back lands on the node's own twins. The graph alone gives 50%;
  attention adds a little.

So: ROBOKOP's twins are why the lookup is as good as the GAT there. They are
not why the GAT is weak on the rest of ROBOKOP.

## The setup both experiments share

- **The GAT** is the residual + LayerNorm model of the earlier pages: 3
  layers, 256 channels, 4 heads, 4 false edges per true one, neighbours
  sampled 15, 10 and 5 deep, Adam at 0.001. Seed 0 unless said.
- **The lookup** is the similarity lookup with one untuned setting, as in
  section 6 of what we learned: a candidate is scored by the summed squared
  overlap of every look-alike that has the edge, with no threshold.
- **Scoring** is as before: each held-out edge ranked twice, against 999
  candidates drawn from the relation's own training nodes, true edges
  removed. The lookup replays the GAT's candidates draw for draw, so both
  rank the same edges against the same candidates. This was checked: the
  number of rivals left for each edge is identical in the two rank files.
- **The quantity watched is GAT minus lookup**, on the same edges.
- All of it ran on Hatteras CPUs. One seed per run, except the unchanged
  FB15k-237, which has two.

## 1A. Adding twins to FB15k-237

### What was done

- **Clones.** A share of FB15k-237's nodes was picked at random: 10%, 25%,
  50% and 100%. Each picked node got a clone, a new node carrying a random
  90% of its source's edges. Where two cloned nodes share an edge, their
  clones are linked too when both kept that edge, so a clone's
  neighbourhood stays inside its source's.
- **A clone's vector.** FB15k-237 nodes have fixed random vectors, not text.
  A clone gets its own, unrelated to its source's. Only the edges say the
  two are alike.
- **Two kinds of clone**, because what a clone copies is the choice that
  matters:
  - **Twins.** The clone copies its source's held-out edges as well, as
    training edges. If "S r O" is held out, the clone S′ has "S′ r O" in
    training about nine times in ten. This is what a twin is in ROBOKOP: a
    held-out edge has a twin exactly when a node much like S has that edge
    in training. S and O are still never linked in training, so it is not a
    leak of the kind the split forbids.
  - **Bystanders.** The clone copies training edges only. It is as much a
    copy of S, and sits in the same places in the graph, but it never has
    an edge that is held out for S. The graph gains the same number of
    near-identical nodes; no held-out edge gains a twin.
- **The same edges every time.** Every variant is scored on the original
  17,535 validation edges against the original graph's candidates. Clones
  are in the graph the model trains on and the lookup reads, and are left
  out of what is ranked. A clone of the right answer would otherwise be a
  rival that nothing could tell from it.
- **Training.** Each variant was trained like the original: validation every
  5 epochs, the best epoch kept. The unchanged graph and the 10% and 25%
  variants ran 150 epochs. The 50% and 100% variants, whose epochs are 3 to
  9 times longer, were stopped once validation had not risen for 30 epochs
  (at 90 to 98 and at 50 to 60 epochs). Every run's best epoch is well
  before its end.
- **Checked afterwards**: `cleangat.graph_lookalikes` on every variant, to
  see that the overlap distribution moved as intended (figure below), and a
  per-edge comparison (`cleangat.graph_surgery_report clones`) that records,
  for each validation edge in each variant, its best stand-in overlap and
  whether a clone gave it a stand-in.

### What came out

![GAT and lookup MRR against the share of nodes cloned](figures/graph-surgery-clone-gap.png)

Top: MRR over all 17,535 original validation edges. Bottom: over the edges
that have no twin in that variant. Left: twins. Right: bystanders. The
number above each pair is GAT minus lookup. The hollow dot is a second seed
on the unchanged graph. Under each dose is the share of validation edges
with a twin in that variant.

- **The lead shrinks with every dose of twins and is gone at ROBOKOP's
  level.** +0.127 unchanged, +0.075 at 10%, −0.011 at 25%, −0.138 at 50%,
  −0.396 at 100%. Two seeds on the unchanged graph differ by 0.006.
- **The lookup does all the rising.** 0.263, 0.322, 0.398, 0.514, 0.750.
- **The GAT gains nothing from the twins and loses a little**: 0.390, 0.397,
  0.387, 0.376, 0.354.
- **On edges that still have no twin, the GAT falls**: 0.363, 0.343, 0.312,
  0.274. (At 100% only 157 such edges are left.) The lookup on those edges
  stays at 0.22 to 0.24. Which edge keeps no twin is decided by which nodes
  were picked at random, so these are a random part of the original
  no-twin edges, not harder ones.
- **Bystanders: the lookup does not move and the GAT falls.** GAT 0.365,
  0.344, 0.328, 0.299; lookup 0.261 or 0.262 throughout. The lead goes from
  +0.127 to +0.038.

| Graph | Nodes cloned | Training edges | Nodes with a look-alike | Validation edges with a twin | Median best stand-in overlap | Best epoch of | GAT | Lookup | GAT minus lookup |
|---|---|---|---|---|---|---|---|---|---|
| Unchanged | 0% | 272,115 | 16% | 6.6% | 0.23 | 85 of 150 | 0.390 | 0.263 | +0.127 |
| Unchanged, second seed | 0% | 272,115 | 16% | 6.6% | 0.23 | 80 of 150 | 0.384 | 0.263 | +0.121 |
| Twins | 10% | 333,273 | 32% | 24.4% | 0.27 | 65 of 150 | 0.397 | 0.322 | +0.075 |
| Twins | 25% | 427,659 | 50% | 44.6% | 0.40 | 70 of 150 | 0.387 | 0.398 | −0.011 |
| Twins | 50% | 608,422 | 72% | 71.4% | 0.79 | 45 of 90 | 0.376 | 0.514 | −0.138 |
| Twins | 100% | 1,081,298 | 100% | 99.1% | 0.85 | 20 of 50 | 0.354 | 0.750 | −0.396 |
| Bystanders | 10% | 325,971 | 32% | 6.4% | 0.23 | 120 of 150 | 0.365 | 0.261 | +0.104 |
| Bystanders | 25% | 408,931 | 50% | 6.1% | 0.22 | 45 of 150 | 0.344 | 0.261 | +0.083 |
| Bystanders | 50% | 567,583 | 72% | 5.6% | 0.22 | 30 of 98 | 0.328 | 0.261 | +0.067 |
| Bystanders | 100% | 982,368 | 100% | 4.9% | 0.22 | 20 of 60 | 0.299 | 0.262 | +0.038 |

One row per trained model. Every MRR is over the same 17,535 validation
edges. "Nodes with a look-alike" counts clones as nodes. The standard error
of each difference over edges is 0.003; it does not include the seed.

![GAT, lookup and their difference by best stand-in overlap, one line per dose of twins](figures/graph-surgery-clone-curves-all.png)

The twin variants. Each edge is placed by its best stand-in overlap in that
variant, so an edge that gained a clone stand-in moves to the right. Bins
with fewer than 50 edges are left off.

- **The lookup's curve does not change.** An edge with a stand-in at 0.8
  scores about 0.6 for the lookup whether the stand-in is a natural
  look-alike or a clone. The lookup rises overall only because edges move
  to the right.
- **The GAT's curve bends down on the right.** In the unchanged graph the
  few edges above 0.6 overlap score 0.85 to 0.94. With clones, edges at the
  same overlap score 0.35 to 0.6. So a clone at 0.85 overlap is worth much
  less to the GAT than a natural look-alike at 0.85.
- We did not check why. Natural look-alikes in FB15k-237 are few (1,149
  edges) and may sit in relations that are easy for other reasons. And a
  clone has a random vector unrelated to its source's, so the GAT can only
  find the likeness through the neighbours the two share.

| Graph | Nodes cloned | Edges a clone gave a stand-in | GAT | Lookup | Edges no clone gave a stand-in | GAT | Lookup |
|---|---|---|---|---|---|---|---|
| Unchanged | 0% | 0 | | | 17,535 | 0.390 | 0.263 |
| Twins | 10% | 3,149 | 0.493 | 0.591 | 14,386 | 0.376 | 0.263 |
| Twins | 25% | 6,940 | 0.454 | 0.607 | 10,595 | 0.343 | 0.261 |
| Twins | 50% | 11,986 | 0.409 | 0.635 | 5,549 | 0.304 | 0.253 |
| Twins | 100% | 17,366 | 0.354 | 0.754 | 169 | 0.377 | 0.323 |

The same validation edges split by whether the clone of either end has the
edge in training.

![The GAT on edges no clone gave a stand-in, by their overlap in the original graph](figures/graph-surgery-clone-untouched.png)

The GAT only, on edges that gained nothing from the clones, placed by their
best stand-in overlap in the original graph. For bystanders that is every
edge. These are the same edges with the same things to copy from at every
dose; all that changes is how many copies are around them.

- **The GAT gets worse on them as copies are added, in both kinds.**
- **The loss is in the middle.** Edges under 0.2 overlap do not move (0.16
  and 0.25 to 0.28 at every dose). Edges between 0.3 and 0.6 lose the most:
  at 0.4 to 0.5, from 0.64 to 0.35 with every node cloned as a bystander.
- So the copies do not make the hardest edges harder. They cost the GAT its
  use of partial look-alikes, which is where it had its lead over the
  lookup on this graph.

**What we did not check: why bystanders hurt.** Three candidates, none
measured:

- A bystander clone of S is a near-copy of S that lacks S's held-out edges,
  and training can draw "S′ r O" as a false edge. That teaches the model
  that something just like S does not have the edge.
- Every original node's neighbourhood now holds clones with unrelated
  random vectors, which may make what a node hears noisier.
- Training time is spread over 1.2 to 3.6 times as many edges. Each run was
  trained past its best epoch, so this is not a matter of stopping early.

## 1B. Taking the look-alikes out of ROBOKOP

### What thinning is needed

The target was FB15k-237's distribution: 6.6% of validation edges with a
twin, median best stand-in overlap 0.23. Five ways of thinning were
measured before training anything, each by leaving nodes out and running
`cleangat.graph_lookalikes` on what was left (30,000 sampled validation
edges, every stand-in compared, overlaps measured in the thinned graph).

- **One node per family** (`cleangat.twins`, the earlier method): nodes are
  grouped into connected families of look-alikes at a threshold, among
  nodes with at least 5 neighbours, and the best-connected of each family
  is kept. At 0.8 and at 0.5. These are the two graphs the earlier
  [thinning page](no-twins.md) trained on.
- **No two nodes at X or more** (`cleangat.graph_surgery thin`, new): nodes
  are taken in order of degree, best-connected first, and a node is left
  out if it overlaps a node already kept by X or more. Every pair is
  compared exactly and there is no floor on neighbours. At 0.5, 0.3 and
  0.2.

![Best stand-in overlap of the validation edges of every variant](figures/graph-surgery-distributions.png)

Share of validation edges in each tenth of best stand-in overlap. Darker
bars are edges with a twin; the dashed line is the median. Top row:
FB15k-237 with twins added, ROBOKOP at the right for comparison. Middle:
FB15k-237 with bystanders. Bottom: ROBOKOP thinned, FB15k-237 at the right.

| Graph | Nodes left out | Training edges | Validation edges | With a twin | Median best stand-in overlap | With no stand-in |
|---|---|---|---|---|---|---|
| ROBOKOP, whole | | 6,653,118 | 369,519 | 45.2% | 0.41 | 2.1% |
| ROBOKOP, one node per family at 0.8 | 63,308 | 5,234,659 | 297,403 | 31.1% | 0.27 | 2.3% |
| ROBOKOP, one node per family at 0.5 | 96,694 | 3,813,423 | 214,584 | 4.7% | 0.17 | 3.7% |
| ROBOKOP, no two nodes at 0.5 or more | 147,585 | 3,907,408 | 216,980 | 1.3% | 0.17 | 3.0% |
| ROBOKOP, no two nodes at 0.3 or more | 181,321 | 2,897,362 | 161,322 | 0.1% | 0.12 | 3.3% |
| ROBOKOP, no two nodes at 0.2 or more | 219,104 | 1,931,916 | 107,672 | 0.0% | 0.09 | 3.8% |
| FB15k-237 | | 272,115 | 17,535 | 6.6% | 0.23 | 2.0% |

- **The earlier thinning at 0.5 was already draconian enough.** It leaves
  4.7% of validation edges with a twin, fewer than FB15k-237's 6.6%, and a
  median of 0.17 against 0.23.
- **The earlier thinning at 0.8 was not**: 31% still have a twin.
- **Cloning does to FB15k-237 what was intended.** A quarter of nodes
  cloned as twins gives 45% of edges a twin, ROBOKOP's share, in two humps
  like ROBOKOP's. Bystanders leave the distribution where it was.
- **No thinning makes ROBOKOP's shape FB15k-237's.** With the twins gone,
  ROBOKOP has more edges under 0.1 overlap (31% against 13%) and fewer
  between 0.2 and 0.5.

**Chosen:** one node per family at 0.5, because it is closest to FB15k-237
and its GAT was already trained; and no two nodes at 0.3 or more, as a
harder case with no twins left at all (0.1%).

### What was done

- **The lookup on the thinned graphs.** The earlier thinning runs never had
  it. Their GAT rank files were still in `data/runs/` (the whole-graph model
  and the thinned model at epoch 12, both ranked on the thinned graph's
  edges against its candidates), so only the lookup had to be run.
- **Four predictors per thinning, all on the same edges** (the validation
  edges that touch no left-out node) **against the same candidates** (drawn
  from training edges that touch none):
  - the GAT trained on the thinned graph;
  - the lookup reading look-alikes from the thinned graph;
  - the GAT trained on the whole graph;
  - the lookup reading look-alikes from the whole graph.

  The last two say what the gap on these edges was before thinning.
- **New training.** On "one node per family at 0.5": the GAT with fixed
  random vectors in place of text, 12 epochs, so that it can be set beside
  FB15k-237, which has no text. On "no two nodes at 0.3 or more": the GAT
  with text (20 epochs) and with random vectors (12 epochs). Best epoch by
  validation.

### What came out

![The lookup and the GAT on the whole graph and on each thinned graph](figures/graph-surgery-thinned-gap.png)

One line per comparison: the lookup's validation MRR (orange) and the GAT's
(blue), with GAT minus lookup beside it. The top line is the whole graph on
all its validation edges. Below it, each thinning twice per kind of GAT:
"both from the whole graph" is the model trained on, and the lookup reading
from, the whole graph, ranked on the thinned graph's edges; "both from the
thinned graph" is the model trained on and the lookup reading from the
thinned graph, on the same edges.

- **No gap like FB15k-237's opens.** With the twins gone the GAT with text
  leads the lookup by 0.028 (thinned at 0.5) and 0.033 (no two nodes at
  0.3). On FB15k-237 the lead is 0.127.
- **Most of that lead is the choice of edges, not the thinning.** The
  whole-graph GAT and whole-graph lookup, ranked on the same thinned-graph
  edges, already differ by 0.020 and 0.014. Thinning adds 0.008 and 0.019.
- **Without text the GAT is behind the lookup on the thinned graphs**: 0.146
  against 0.173, and 0.107 against 0.131. This is the comparison that
  matches FB15k-237, whose GAT has no text and is 0.127 ahead.
- **So the lead with text is the text.** It is about 0.055 to 0.06 of MRR on
  these edges (0.201 against 0.146; 0.164 against 0.107), more than the
  whole of the GAT's lead.
- **Thinning helps the GAT a little, and helps it more without text.**
  Trained on the thinned graph against trained on the whole graph, same
  edges: with text 0.201 against 0.197 and 0.164 against 0.155; with random
  vectors 0.146 against 0.126 and 0.107 against 0.091. Two ROBOKOP seeds
  differ by about 0.01, so the text differences are within noise and the
  random-vector ones are about twice it. One seed each.
- **Thinning at 0.8 changes nothing**: GAT 0.260, lookup 0.255.
- **The lookup barely needs the nodes that were removed.** Reading
  look-alikes from the whole graph in place of the thinned one gains it
  0.003 to 0.010 on these edges.

| Graph | Validation edges | Compared | GAT | Lookup | GAT minus lookup | GAT, edges with no twin | Lookup, edges with no twin |
|---|---|---|---|---|---|---|---|
| Whole graph | 369,519 | GAT with text | 0.386 | 0.374 | +0.011 | | |
| One node per family at 0.8 | 297,403 | GAT with text, both from the whole graph | 0.257 | 0.258 | −0.002 | 0.178 | 0.143 |
| One node per family at 0.8 | 297,403 | GAT with text, both from the thinned graph | 0.260 | 0.255 | +0.005 | 0.183 | 0.144 |
| One node per family at 0.5 | 214,584 | GAT with text, both from the whole graph | 0.197 | 0.177 | +0.020 | 0.181 | 0.164 |
| One node per family at 0.5 | 214,584 | GAT with text, both from the thinned graph | 0.201 | 0.173 | +0.028 | 0.186 | 0.159 |
| One node per family at 0.5 | 214,584 | GAT with random vectors, both from the whole graph | 0.126 | 0.177 | −0.051 | 0.110 | 0.164 |
| One node per family at 0.5 | 214,584 | GAT with random vectors, both from the thinned graph | 0.146 | 0.173 | −0.028 | 0.129 | 0.159 |
| No two nodes at 0.3 or more | 161,322 | GAT with text, both from the whole graph | 0.155 | 0.141 | +0.014 | 0.154 | 0.142 |
| No two nodes at 0.3 or more | 161,322 | GAT with text, both from the thinned graph | 0.164 | 0.131 | +0.033 | 0.162 | 0.131 |
| No two nodes at 0.3 or more | 161,322 | GAT with random vectors, both from the whole graph | 0.091 | 0.141 | −0.050 | 0.090 | 0.142 |
| No two nodes at 0.3 or more | 161,322 | GAT with random vectors, both from the thinned graph | 0.107 | 0.131 | −0.024 | 0.107 | 0.131 |

Within a thinning every row is the same edges against the same candidates.
"Edges with no twin" is by overlap in the thinned graph, on the 30,000
sampled edges. The whole-graph random-vector GAT scores 0.298 on all
validation edges, against the lookup's 0.374 ([other graphs](other-graphs.md)).
Best epochs: 7 of 12 and 11 of 12 for the two random-vector runs, 19 of 20
for the text run on the harder thinning, which had therefore not levelled
off and is if anything low. The two earlier text runs are at epoch 12, as
on the earlier page.

![Every predictor by best stand-in overlap in each thinned graph](figures/graph-surgery-thinned-curves.png)

MRR by best stand-in overlap measured in the thinned graph, 30,000 sampled
edges per thinning. Blue: GAT with text. Purple: GAT with random vectors.
Orange: lookup. Solid lines are trained on or read from the thinned graph,
dotted from the whole graph. Bins with fewer than 50 edges are left off.

- **The GAT with text is ahead only below 0.2 overlap**, where the lookup
  has almost nothing to count (0.17 against 0.04 under 0.1).
- **From 0.3 to 0.5 the lookup is ahead of both GATs**: by 0.07 to 0.10
  over the one with text, and by 0.07 to 0.15 over the one without from
  0.2 up. On FB15k-237 it is the other way round across that whole range:
  the GAT is 0.1 to 0.2 above the lookup (the dark line in the right-hand panel of the curves
  figure in 1A).
- **Solid and dotted lines nearly coincide.** What a model or the lookup
  does at a given overlap does not depend on whether the look-alikes were
  in the graph it learned from.

## A direct look: does a node with twins hear mostly from its twins?

### What was done

- Took the trained ROBOKOP GAT (residual + LayerNorm, with text, epoch 12)
  and ran it over the whole training graph, recording the attention weight
  on every message edge in every layer, averaged over the 4 heads.
- Two look-alike nodes are usually not neighbours. They are alike because
  they have the same neighbours. So a copy reaches a node in two steps,
  through a neighbour they share. For each node, the weights of two
  consecutive layers were multiplied to give where its input comes from two
  steps back: a set of shares adding to 1.
- For 20,000 nodes sampled at random, that share was split into the node
  itself, its twins (other nodes whose neighbourhoods overlap its own by at
  least half) and everything else.
- The same was done with every neighbour weighted equally, which is what
  the graph gives before attention chooses.
- The residual connection, which carries a node's own state past each
  layer, is not counted. This measures what attention weighs, not the whole
  of what reaches a node.

![Share of two-step weight on a node's own twins, by how many twins it has](figures/graph-surgery-attention.png)

Mean share of the weight two steps back that lands on the node's own twins.
Nodes are grouped by how many twins they have.

### What came out

- **Nodes with 1,000 or more twins take 58% of their two-step input from
  their own twins** in the last two layers, and another 9% from themselves.
  A third comes from anything that is not a copy.
- **Most of that is the graph, not a choice.** With every neighbour weighted
  equally it is already 50%.
- **Attention leans further towards twins in the upper layers and slightly
  away in the lower ones.** Nodes with 100 to 999 twins: 19% from the graph
  alone, 15% in layers 2 and 1, 35% in layers 3 and 2.
- **Nodes with fewer than 10 twins hear almost nothing from them**: 4%.
- **One step back there is nothing**: under 5% for every group, and 0.1%
  for the nodes with the most twins. Twins are not neighbours.

| Nodes | Sampled | Median degree | Graph alone, two steps | Attention, layers 2 and 1 | Attention, layers 3 and 2 | Attention, layer 3 alone |
|---|---|---|---|---|---|---|
| No twin | 8,930 | 8 | 0% | 0% | 0% | 0% |
| 1 to 9 twins | 2,958 | 6 | 3.2% | 2.5% | 3.9% | 4.8% |
| 10 to 99 twins | 1,952 | 5 | 6.3% | 5.1% | 9.7% | 3.8% |
| 100 to 999 twins | 2,865 | 4 | 19.1% | 14.6% | 34.9% | 0.7% |
| 1,000 or more twins | 3,295 | 17 | 49.6% | 43.1% | 57.9% | 0.1% |

Share of the weight that lands on the node's own twins.

So the message-passing part of the hypothesis is true as a description: for
the 16% of ROBOKOP nodes in the big families, most of what the upper layers
bring in is from copies. This does not show that it harms prediction. The
bystander clones of 1A are the evidence for harm, on a different graph.

## Is it the look-alike structure?

**For the lookup, yes.** How well a similarity lookup does on a graph is set
by how close each held-out edge's best stand-in is. Adding twins to
FB15k-237 moved edges along the lookup's curve without changing the curve,
and took the lookup from 0.26 to 0.75. Since the GAT did not move, the
GAT's lead over the lookup on a graph is mostly a statement about how many
twins the graph has. That part of the difference between ROBOKOP and
FB15k-237 is explained.

**For the GAT, a little.** Copies in the graph make the GAT worse at edges
the copies have nothing to do with. On FB15k-237 that cost is 0.02 to 0.09
of MRR depending on the dose, and it falls on edges with a partial
look-alike. On ROBOKOP, taking the copies out gains the random-vector GAT
about 0.02 on the remaining edges. And in the trained ROBOKOP GAT the nodes
in big families do take most of their two-step input from their own
copies. So "overwhelmed" names something real.

**But it is not why the GAT is weak on ROBOKOP.** With every twin gone and
the copies out of the graph, the ROBOKOP GAT without text is still behind
the lookup, and far below what the same model does on FB15k-237 at the same
overlap. At 0.3 to 0.4 overlap: FB15k-237 GAT 0.49, lookup 0.33; thinned
ROBOKOP GAT 0.17 without text and 0.23 with, lookup 0.30. Something else
makes a partial look-alike worth much more to the GAT on FB15k-237 than on
ROBOKOP, and thinning does not touch it.

This agrees with section 3 of what we learned (removing the look-alikes
does not help the rest) and sharpens it: the earlier test saw no change in
the GAT's own score; this one adds that the lookup comparison does not
change either, and that the one lead the thinned GAT has comes from its
text.

## What remains unknown

- **Why bystander clones hurt the GAT.** Three candidates are listed in 1A;
  none was measured. A run that keeps clones out of the false edges would
  separate the first from the others.
- **Why the GAT does not use a clone twin.** At 0.8 to 0.9 overlap it
  scores 0.4 on cloned FB15k-237 against 0.9 on the unchanged graph's few
  natural look-alikes. A clone with a copy of its source's vector, or a
  free vector per node, would say whether the unrelated random vector is
  the reason. Not run.
- **What makes a partial look-alike worth more on FB15k-237.** The GAT's
  lead there is largest between 0.2 and 0.6 overlap. The relations differ a
  great deal between the two graphs (many FB15k-237 relations have a
  handful of possible answers); we did not control for that.
- **Whether a model with free vectors behaves the same.** Only the GAT was
  run on the changed graphs. DistMult beats the lookup on all four
  unchanged graphs, so its lead may survive added twins where the GAT's
  does not.
- **Seeds.** One per run except the unchanged FB15k-237. The cloning
  effects are 4 to 60 times the 0.006 between its two seeds. The
  ROBOKOP thinning gains (0.004 to 0.020) are not clear of the 0.01 between
  two ROBOKOP seeds.
- **Tuning the lookup.** Its one setting is untuned throughout. With its
  threshold tuned on each graph it scores 0.206 on ROBOKOP thinned at 0.5
  and 0.169 on the harder thinning, level with the text GAT's 0.201 and
  0.164, and 0.903 on FB15k-237 with every node cloned. So even the 0.03
  lead of the thinned text GAT is over an untuned lookup.
- **Whether the attention finding is harm.** It shows where the input comes
  from, not that prediction suffers for it.
- **Removing edges instead of nodes.** Considered and not run: removing
  nodes reached the target, so there was no need.
- **Test split.** Everything here is validation, at the epoch with the best
  validation score, so each GAT number is slightly flattering in the same
  way.

## Where things are

- Code: `cleangat.graph_surgery` (cloning and thinning),
  `cleangat.twin_attention`, `cleangat.graph_surgery_report` and
  `cleangat.graph_surgery_page`. `cleangat.train` gained
  `--eval-exclude-nodes`; `cleangat.similarity` and
  `cleangat.graph_lookalikes` gained `--exclude-nodes`, and the lookup
  `--candidates-exclude-nodes`.
- Job lists: `slurm/hatteras/graph-surgery-clones.sh` and
  `slurm/hatteras/graph-surgery-thinned.sh`.
- On Hatteras, under `/home/bizon/cleangat/graph-surgery/`: `inputs/` (the
  cloned graphs), `excluded/` (the thinnings), `runs/`, `ranks/` and
  `results/`.
- The small result files are in `data/graph_surgery/` of this worktree.
