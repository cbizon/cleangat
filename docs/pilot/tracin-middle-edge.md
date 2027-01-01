# What do TracIn's top edges point to: hidden middle edges or look-alikes?

*Code: `cleangat.middle_edge` (held-out edges, our models),
`cleangat.middle_edge_saved` (the four saved results), `cleangat.middle_edge_page`
(figures and intervals). Numbers: `data/middle_edge/` in the main checkout.*

For a predicted edge S -r-> O, TracIn's top training edges touch S or touch
O, and rarely link up into a path from S to O. RotatE and DistMult score an
edge from the vectors of S, O and r alone, so only training edges that share
one of those can get credit. If the model predicts by likeness, there are two
ways this could show:

- **a hidden middle edge**: S gets the edge because some S' like S has
  "S' r O", and S' is like S through a shared neighbour x. In the chain
  S - x - S' - O, TracIn sees S - x and S' - O, but not the middle edge x - S'.
  If so, the far ends of the top edges at S and at O should be joined by one
  training edge more often than chance.
- **look-alikes directly**: a top edge S - Y at S should have Y like O, and a
  top edge S' - O at O should have S' like S.

## The answer

- **The far nodes of the top edges look like the other end of the
  prediction, in every model and graph tested.**
  - A top far node Y at S shares more neighbours with O than a far node of
    the same degree does. A top far node S' at O shares more with S.
  - The amounts are small: 0.6 to 6 points of relation-aware overlap above
    degree-matched far nodes.
  - For treats-like edges, the top far nodes have about twice the overlap of
    random far nodes. But that overlap is only 3 to 7%, and none is a
    near-copy.
- **Hidden middle edges add almost nothing.** The fair control is far nodes
  of the same degree, since well-connected nodes are joined to everything.
  - On 300 held-out ROBOKOP edges drawn at random, the top 5 far nodes at S
    and at O are joined by one training edge 1.8 points more often than
    same-degree far nodes with DistMult (+0.2 to +3.4), and 0.2 points more
    with RotatE (−1.9 to +2.2).
  - That matches the [DistMult TracIn page](distmult-tracin.md), which finds +3 points on 1,312
    validation edges with TracIn summed over training.
  - It is larger only for treats-like edges that the model ranks in its top
    10: +3 points with RotatE and +9 with DistMult. Those extra joins are
    mostly drug–disease edges (adverse events, causes, treats). They are the
    same kinds of edge the top edges themselves use, and far nodes matched on
    relation get most of them too.
  - On FB15k-237 the excess is 2 to 4 points.
  - Two-step paths, where the same node is a far node at both ends, are 0.3%
    of pairs or fewer.
- **FB15k-237 gives no better trails.** It has far fewer near-copies than
  ROBOKOP, yet its top far nodes are as disconnected as ROBOKOP's: joined by
  one edge 2 to 4 points more often than same-degree far nodes. They still
  look like the other end. With RotatE, S' shares twice the overlap with S
  that same-degree far nodes do.
- **The look-alike reading is partly built into TracIn.** For DistMult, a
  head-side edge (S, q, Y) gets a TracIn score proportional to
  Σ w_r·w_q·O·Y on the prediction (S, r, O). That is a dot product of the
  vectors of Y and O, weighted by the two relations. So TracIn ranks Y by
  vector likeness to O by construction. What the tests here measure is how
  far likeness of vectors is likeness in the graph: measurably, but weakly.
- **A TracIn that credits the middle edge is not worth building.** Showing,
  for each top far node, the neighbours it shares with the other end is the
  more direct explanation.

## What was run

**Models.** The clean RotatE and DistMult of ROBOKOP and FB15k-237, trained
with false edges checked against training edges only.
- For each model and graph, the learning rate (0.001 or 0.01) was chosen by
  validation MRR:
  - ROBOKOP RotatE: rate 0.01, validation MRR 0.399, best epoch 49 of 50.
  - ROBOKOP DistMult: rate 0.001, MRR 0.245, best epoch 6.
  - FB15k-237 DistMult: rate 0.001, MRR 0.263, best epoch 22.
  - FB15k-237 RotatE: rate 0.001, MRR 0.328, best epoch 579.
- Each run kept only its best checkpoint. So TracIn here uses one
  checkpoint: the dot product of the loss gradient of the prediction with
  that of a training edge, with the learning rate left out.
- The gradients are computed in closed form and checked against PyTorch
  Geometric's autograd in `tests/test_middle_edge.py`.
- Unless section 5 says otherwise, a training edge's loss counts the true
  edge alone.

**Predictions.** 120 held-out (test) edges per model, drawn at random from
those that meet two conditions:
- the model ranks the edge in its top 10 from both ends, against 1,000
  candidates;
- both ends have at least 20 training neighbours.

On ROBOKOP, 60 are treats-like (`treats`,
`treats_or_applied_or_studied_to_treat`, `applied_to_treat`,
`ameliorates_condition`) and 60 are of other relations. FB15k-237 has no
treats-like relation, so all 120 are of any relation.

**Terms.**
- The *far node* of a training edge at S is its end that is not S, and the
  same at O.
- The *top k* far nodes are the first k distinct far nodes, ranked by the
  best TracIn score of any edge to them.
- *Overlap* of two nodes is the Jaccard overlap of their sets of
  (relation, direction, neighbour), the project's look-alike measure.
  Overlap without relation and direction gives the same conclusions.
- A *stand-in* for O is a far node Y reached from S by the prediction's own
  relation, (S, r, Y), with an overlap with O of 0.5 or more.
- For each pair (x at S, S' at O), the first of these that holds is counted:
  - *same*: x = S'.
  - *joined by one edge*: one training edge links x and S', of any relation
    and in either direction.
  - *share a neighbour*: x and S' share a neighbour other than S and O.

**Controls.** Each is drawn 10 times from all far nodes on the same side, and
the results are averaged.
- *Random*: k distinct far nodes.
- *Same degree*: for each top far node, one in the same bin of log2 of
  degree.
- *Same relation*: for each top far node, one reached by the same relation
  and direction.

A k is used only when both sides have at least 2k far nodes. No matched draw
ran short.

**Uncertainty.** Intervals are 95% bootstrap intervals over predictions. Each
prediction's top list stays paired with its controls.

## 1. Are the top far nodes like the other end, and joined by one edge?

![Top far nodes minus controls: joins, and likeness to the other end](figures/middle-edge-graphs.png)

*For k = 10, the top TracIn far nodes minus random far nodes (grey) and minus
far nodes of the same degree (green). Left: share of (x, S') pairs joined by
one training edge. Middle: overlap of the top far nodes at S with O. Right:
overlap of the top far nodes at O with S. Bars are 95% intervals over
predictions.*

The table gives the levels behind the figure, for k = 10.

| run, edges | joined: top / random / same degree | Y with O: top / random / same degree | S' with S: top / random / same degree |
|---|---|---|---|
| ROBOKOP RotatE, treats-like | 0.231 / 0.121 / 0.200 | 0.041 / 0.018 / 0.020 | 0.068 / 0.033 / 0.045 |
| ROBOKOP RotatE, other | 0.387 / 0.341 / 0.390 | 0.239 / 0.198 / 0.190 | 0.246 / 0.194 / 0.188 |
| ROBOKOP DistMult, treats-like | 0.245 / 0.126 / 0.158 | 0.039 / 0.018 / 0.024 | 0.062 / 0.031 / 0.036 |
| ROBOKOP DistMult, other | 0.268 / 0.314 / 0.255 | 0.127 / 0.144 / 0.095 | 0.194 / 0.169 / 0.171 |
| FB15k-237 RotatE, all | 0.283 / 0.151 / 0.245 | 0.066 / 0.042 / 0.051 | 0.088 / 0.042 / 0.042 |
| FB15k-237 DistMult, all | 0.167 / 0.112 / 0.149 | 0.033 / 0.023 / 0.028 | 0.048 / 0.029 / 0.033 |

**Likeness.**
- Every run and group has its top far nodes above the same-degree control
  on both sides:
  - from +0.006 (FB15k-237 DistMult, head side) to +0.057 (ROBOKOP RotatE,
    other relations, tail side);
  - every interval excludes zero.
- The tail side (is S' like S?) is the stronger in every treats-like and
  FB15k-237 run.
- Against random far nodes, treats-like top far nodes have about twice the
  overlap.
- At k = 50 the same holds, smaller: +0.009 to +0.016 above same degree for
  treats-like edges.
- Leaving out hubs (1,000 or more neighbours) changes little.

**Near-copies and relations.**
- Among treats-like edges, stand-ins are absent: 0 to 0.2% of top far nodes,
  as in the controls. The drugs and diseases look alike only a little.
- For other ROBOKOP relations, about a quarter of RotatE's top far nodes are
  stand-ins, against a fifth of the controls. For DistMult, at S, it is fewer
  than random (9% against 14%).
- The top far nodes are reached by the prediction's own relation far more
  often than chance (treats-like, RotatE: 25% at S against 8%, 45% at O
  against 21%). Part of that is TracIn itself: an edge with the prediction's
  relation gets an extra term from the shared relation vector.

**Joins.**
- For treats-like ROBOKOP edges, the top far nodes are joined by one edge
  about twice as often as random far nodes. Most of that is degree: top far
  nodes are better connected.
- Above the same-degree control, the excess is:
  - +0.031 (+0.010 to +0.054) for RotatE;
  - +0.086 (+0.065 to +0.110) for DistMult, whose top far nodes join about
    as often as same-relation ones (0.233);
  - +0.038 (+0.023 to +0.054) for FB15k-237 RotatE and +0.018 (+0.003 to
    +0.033) for FB15k-237 DistMult;
  - none for other ROBOKOP relations (−0.002 for RotatE, +0.012 for
    DistMult).
- Pooling treats-like and other edges hides this. For ROBOKOP DistMult,
  pooled top far nodes are joined 26% of the time against 22% for random
  ones.
- Two-step paths (x = S') are 0.3% of top pairs or fewer, in every run.

## 2. A random sample of held-out edges, and which relations join

The predictions in section 1 are chosen in two ways that may matter: half are
treats-like, and all are ranked in the model's top 10 from both ends. To see
whether that drives the joins, the same test was run on 300 held-out ROBOKOP
edges drawn at random. The only conditions were 10 or more training
neighbours at each end, and no rank filter. The test used k = 5, clean RotatE
and DistMult, and TracIn on true edges only.

| model | joined: top | random | same degree | top minus same degree |
|---|---|---|---|---|
| RotatE | 0.350 | 0.251 | 0.348 | +0.002 (−0.019 to +0.022) |
| DistMult | 0.275 | 0.252 | 0.257 | +0.018 (+0.002 to +0.034) |

*Shares of the 25 (x, S') pairs per prediction joined by one training edge,
averaged over the 300 predictions; 95% bootstrap intervals.*

- Against same-degree far nodes the excess is under 2 points.
- This agrees with the [DistMult TracIn page](distmult-tracin.md) (section 5 there). That page used
  TracIn summed over every training step, k = 5, on 1,312 validation edges
  with no rank filter. Its top far nodes are joined 22% of the time, against
  19% for same-degree and 23% for random far nodes.
- The larger excess in section 1 comes from the treats-like, well-ranked
  predictions, not from TracIn in general.

**Which relations join the treats-like pairs.** For the 60 treats-like
predictions of section 1, at k = 10, each pair joined by one edge was counted
under the relation of that edge. A pair joined by two relations counts under
both. The controls' counts are their means over 10 draws.

| joining relation | DistMult: top / random / same relation / same degree | RotatE: top / random / same relation / same degree |
|---|---|---|
| has_adverse_event | 616 / 341 / 562 / 375 | 685 / 307 / 439 / 557 |
| causes | 461 / 261 / 420 / 312 | 473 / 267 / 388 / 463 |
| treats_or_applied_or_studied_to_treat | 334 / 48 / 239 / 66 | 165 / 32 / 132 / 62 |
| treats | 263 / 38 / 250 / 70 | 114 / 38 / 111 / 45 |
| contributes_to | 170 / 107 / 178 / 120 | 203 / 94 / 142 / 172 |
| contraindicated_in | 104 / 47 / 85 / 51 | 90 / 58 / 75 / 82 |
| all relations | 2,209 / 1,014 / 1,884 / 1,280 | 1,932 / 965 / 1,470 / 1,697 |

*Counts summed over the 60 predictions.*

- Almost all joining edges are drug–disease edges: adverse events, causes,
  treats-like and contributes_to. That is what the chain S - x - S' - O would
  look like for a drug S and a disease O: x a disease, S' a drug, and the
  middle edge "S' treats x" or "x is an adverse event of S'".
- With DistMult, the top far nodes' excess over same-degree far nodes is
  about 930 joined pairs. Half of it is treats-like edges, a quarter adverse
  events, and a sixth `causes`.
- Far nodes reached by the same relations as the top edges get 85% of the
  top's joins (1,884 of 2,209). With RotatE it is 76%.
- So most of the excess comes from which relations the top edges use.
  Treats-like and adverse-event edges at S lead to diseases, those at O lead
  to drugs, and drugs and diseases are densely linked. Whether the model
  uses those middle edges as paths cannot be told from this. It is at least
  as well explained by how the drug–disease part of the graph is laid out.

## 3. FB15k-237: a graph with fewer look-alikes

FB15k-237 is general knowledge. Only 7% of its held-out edges have a
near-copy to copy from, against 41 to 78% in the biomedical graphs
([summary](../summary.md)). Clean DistMult scores 0.263 there, the same as
the similarity lookup. Clean RotatE scores 0.328.

- **Likeness.** The top far nodes are like the other end there too:
  - RotatE: +0.014 at S and +0.046 at O above same degree. At O, the top far
    nodes' overlap with S is 0.088, twice the controls' 0.042.
  - DistMult: +0.006 and +0.015.
- **Joins.** The top far nodes are joined by one edge more often than
  same-degree far nodes by about as much as on ROBOKOP: +0.038 (+0.023 to
  +0.054) with RotatE and +0.018 with DistMult. Two-step paths are 0.3% of
  pairs or fewer.
- So the trails are not better where look-alikes are rarer. They are about
  as disconnected as on ROBOKOP, and they still point to look-alikes. With
  RotatE, the look-alike effect is at least as strong as on ROBOKOP.

## 4. Joins by k, ROBOKOP RotatE

![Joined by one edge: top far nodes against three controls, by k](figures/middle-edge-joins.png)

*ROBOKOP RotatE: share of (x, S') pairs joined by one training edge. Dark
blue: top k far nodes. Grey, orange and green: random, same relation and same
degree. The top row uses all far nodes, the bottom row leaves out hubs.
n is how many predictions had enough far nodes for that k.*

The excess over the same-degree control for treats-like edges is about 3
points at every k: +0.031 at k = 10 and +0.032 at k = 50. For other
relations it is about zero at every k.

## 5. Edges that share nothing with the prediction

![Scores of edges that share nothing with the prediction](figures/middle-edge-unrelated.png)

*Left: the largest positive TracIn score among edges that share no node and
no relation with the prediction, divided by the largest score at S or O. Blue
dots: 10 treats-like ROBOKOP predictions on clean RotatE, in three versions.
Orange: the four saved results. Right: in three saved results, the share of
these edges that could be a middle edge (one end a neighbour of S, the other
a neighbour of O), by score decile.*

**The TracIn terms.** RotatE scores f(h, r, t) = margin − |h·e^{iθ_r} − t|.
- The loss of a true edge is −log σ(f), so its slope is −σ(−f). For a false
  edge it is −log σ(−f), with slope σ(f).
- An example's score is ⟨∇L_prediction, ∇L_example⟩.
- Each gradient lives only on the rows of its triples' heads, tails and
  relations. So an example scores nonzero only when one of its triples shares
  a row with one of the prediction's triples.

**What was computed.** TracIn on ROBOKOP RotatE over all 6.65 million
training edges, for 10 treats-like predictions, in three versions:
- true edges only;
- with each training edge's 4 sampled false edges in its loss;
- with the prediction's 4 false edges in its loss as well.

| version | edges sharing nothing that score nonzero (of 6.64 M) | of them in the top 1,000 | middle edges against other such edges (AUC) |
|---|---|---|---|
| true edges only | 0 | 0 | 0.50 |
| false edges in the training loss | 522 to 3,279; almost all negative | 0 (10 in one prediction) | 0.50 |
| false edges in both losses | 2,739 to 16,287 | 23 to 868 | 0.50 |

*Ranges are over the 10 predictions.*

So in our RotatE, a middle edge never gets credit. False edges give scores to
edges that share nothing with the prediction, but at random, not to middle
edges.

**The saved results look different.**
- Of the roughly 95,000 distinct edges in each "treats" file, 91,000 to
  94,000 share nothing with the prediction. All of them score above zero, at
  about 3% of the largest score at O.
- Among those edges, possible middle edges score higher than the rest: AUC
  0.79, 0.57 and 0.62.
- The two files for the same disease share 59,837 edges, and their scores on
  them have a rank correlation of 0.51.
- The Miglustat file holds only edges on paths of length three, so it cannot
  be read this way.

False edges at the training rate reproduce neither the number of these edges
nor their preference for middle edges. What produced them is unknown (see
section 6).

## 6. The four saved results

![Joins in the four saved results, in the stand-in graph](figures/middle-edge-saved.png)

*As figure 4, one panel per saved result, without intervals: one prediction
each. Ublituximab has only 12 scored far nodes at S, so only k = 5 can be
tested.*

**What the files are.** Searched read-only: `trac`, `t2`,
`SimplePredictions`, `protoroborotor`, `TracIn`, other projects under
`~/Projects/experiments`, the vault and Hatteras.
- `trac` and `t2` hold only the outputs and their viewers. `TracIn` is a
  clone of the authors' image-classification repository.
- The three "treats" files number predicates one way (`treats` is
  `predicate:27`) and the Miglustat file another (`predicate:38`). So they
  come from at least two graphs.
- `protoroborotor` trains PyTorch Geometric RotatE on ROBOKOP slices. Its
  only slice on disk numbers predicates differently again.
- **The source code, model and training graph were not found, so whether
  they were affected by the false-edge leak is unknown.**

**Stand-in graph.** Our filtered ROBOKOP 1.0.5 (all three splits), matched by
CURIE, plus every edge listed in the file.

| file | distinct edges | nodes in our graph | edges in our graph | edges in the full ROBOKOP 1.0.5 dump |
|---|---|---|---|---|
| Ublituximab → RRMS | 96,370 | 62% | 60% | 86% |
| Norfloxacin → streptococcal pneumonia | 94,632 | 67% | 64% | 80% |
| Alemtuzumab → RRMS | 95,368 | 62% | 54% | 82% |
| Miglustat → Gaucher disease | 8,610 | 93% | 50% | 74% |

*An edge counts as present when its two nodes share any edge in that graph.*

**Likeness.** Head side, overlap of the top 10 far nodes at S with O, with
random and same-degree far nodes:

| file | top | random | same degree |
|---|---|---|---|
| Norfloxacin | 0.071 | 0.016 | 0.035 |
| Alemtuzumab | 0.077 | 0.016 | 0.020 |
| Ublituximab (k = 5) | 0.068 | 0.041 | 0.047 |
| Miglustat | 0.014 | 0.016 | 0.011 |

- So in three of the four files, the top far nodes at S are more like O than
  the controls are. In Miglustat they are not.
- On the tail side (S' like S), only Norfloxacin is clearly above (0.099
  against 0.040 and 0.052).
- The two antibodies have 3 and 232 edges in our graph, so their likeness to
  anything is poorly measured.

**Joins.**
- At k = 5, three files never join their top far nodes by one edge, against
  4 to 18% for the controls. In the two multiple sclerosis files those pairs
  share neighbours instead (92 to 96%).
- Alemtuzumab joins more than every control at k = 20 and 50 (0.30 and 0.26,
  against at most 0.20). Miglustat does at k = 50 (0.33 against at most
  0.19).
- Missing edges in the stand-in lower both the top and the controls.

**The best completed paths**, S - x - S' - O through the top 20 far nodes at
each end, ordered by the sum of the two ranks (shown). The middle edge comes
from the stand-in graph.
- Ublituximab → RRMS:
  - (1, 8) Ublituximab studied for primary progressive MS; Evobrutinib
    studied for it and for RRMS.
  - (2, 7) Ublituximab studied for MS; Ceralifimod studied for MS and RRMS.
  - (7, 1) Ublituximab studied for follicular lymphoma; IFNAR2 a target for
    it and for RRMS.
- Norfloxacin → streptococcal pneumonia:
  - (2, 4) Norfloxacin treats Klebsiella pneumonia; Linezolid studied for it
    and treats streptococcal pneumonia.
  - (1, 7) Norfloxacin treats Pseudomonas pneumonia; Trovafloxacin treats it
    and streptococcal pneumonia.
- Alemtuzumab → RRMS:
  - (1, 7) Alemtuzumab studied for secondary progressive MS; fingolimod
    studied for it and treats RRMS.
  - (3, 8) Alemtuzumab studied for neuromyelitis optica; Eculizumab treats it
    and is studied for RRMS.
- Miglustat → Gaucher disease:
  - (4, 7) Miglustat studied for "liver disorder"; Eliglustat studied for it
    and treats Gaucher disease.
  - (10, 1) Miglustat causes diarrheal disease; the gene SI has that
    phenotype and is a target for Gaucher disease.

**Do they read as explanations?**
- As analogies, mostly yes: another drug for a closely related disease
  treats this one too.
- They say why the edge is plausible, not how the drug works.
- Some run through generic or odd links:
  - Ublituximab via follicular lymphoma and IFNAR2;
  - Miglustat to the other Gaucher drugs via "liver disorder";
  - the SI path via Miglustat's gut side effects.

## Is a TracIn that credits the middle edge worth building?

No:
- On a random sample of held-out edges, top far nodes are joined by a middle
  edge under 2 points more often than far nodes of the same degree.
- Even where it is larger, for well-ranked treats-like edges, most of those
  joins also appear for far nodes reached by the same relations. Most middle
  edges such a method found would come from how the graph is laid out, not
  from the prediction.
- What the top far nodes do show, consistently, is likeness to the other end
  of the prediction.
- Listing, for each top far node, the neighbours it shares with the other end
  shows that likeness directly. It needs no new attribution method.

## What remains unknown

- **What produced the saved results**: their code, model, training graph and
  checkpoints.
- **Whether earlier checkpoints change it.** Only the best checkpoint of each
  model exists. TracIn over several checkpoints would weight early training,
  when vectors are less settled.
- **How it depends on how well an edge is predicted.** Every prediction here
  was ranked in the top 10 from both ends.
- **More or redrawn false edges**, as a possible source of the saved results'
  scores on edges that share nothing, were not tried.
