# Do the loose ends of TracIn join up through one hidden edge?

*Written 31 December 2026. Code: `cleangat.middle_edge` (our RotatE),
`cleangat.middle_edge_saved` (the four saved results), `cleangat.middle_edge_page`
(figures and intervals). Numbers: `data/middle_edge/` in the main checkout.*

> **Caution, 31 December 2026.** The RotatE behind sections 1 to 3 was
> trained with a leak: any false edge drawn in training that was a held-out
> edge got redrawn, so held-out edges were never called false
> (`kge.py`, false edges filtered by every split). On FB15k-237 fixing it
> takes DistMult from 0.591 to 0.263. The held-out numbers here will be
> redone on clean models. The source code of the four saved results was not
> found, so whether they were affected is unknown.

For a predicted edge S -r-> O, TracIn's top training edges all touch S or
touch O, and rarely link up into a path from S to O. The explanation tested:
RotatE's score depends only on the vectors of S, O and r, so only training
edges sharing one of those can get credit. If the model predicts by likeness,
S gets the edge because some S' that is like S has "S' r O", and S' is like S
because they share neighbours x. In the chain S - x - S' - O, TracIn can see
S - x and S' - O but not the middle edge x - S'.

So the question: are the far ends of the top edges at S (the x) and at O (the
S') joined by one training edge more often than chance?

## The answer

- **Barely more than chance, once hubs are allowed for.** For held-out
  treats-like edges on our RotatE, 22% of pairs of top far nodes are joined
  by one training edge, against 12% for random far nodes. But it is 20% for far
  nodes picked to have the same degree, and 19% for far nodes reached by the same
  relation. The excess over those controls is 2 to 3 points. For edges of
  other relations there is no excess over any control.
- **True two-step paths (x = S') almost never happen**: 0.03% of pairs.
- **The S' are somewhat like S, as claimed.** Among all the nodes linked to
  O, the top tail-side ones sit at about the 66th percentile of likeness to S
  (50th is chance). On the head side, the top far nodes are at about the 59th
  percentile of likeness to O.
- **So the loose ends do not join through one hidden edge much more than
  chance.** The likeness is there, but it shows up as many shared neighbours
  and hubs, not as one edge.
- **The four saved results agree only partly**, and they cannot be fully
  checked. Their training graph was not found, and our stand-in holds 50 to
  64% of the edges they list. Two of the four show more joins than the
  controls at k = 20 to 50. Three of the four show none at all at k = 5.
- **The saved scores are not what one-checkpoint RotatE TracIn gives.**
  There, edges sharing nothing with the prediction score exactly zero. With
  false edges in both losses they score in the thousands, not the 91,000 or
  more each saved file shows. Unlike in the saved files, those scores show no
  preference for edges near S and O. What produced the saved scores is not
  known.

## How it was done

**Terms.**
- The *head side* of a prediction is its training edges at S. Each has a
  *far node*, the end that is not S. The *tail side* is the same at O.
- The *top k* far nodes are the first k distinct far nodes, ranked by the
  best TracIn score of any edge to them.
- For each pair (x at S, S' at O), the first of these that holds is counted:
  - *same*: x = S', a two-step path S - x - O.
  - *joined by one edge*: one training edge links x and S', in either
    direction and of any relation.
  - *share a neighbour*: x and S' have a common neighbour other than S and O.
  - *none*.
- *Likeness* of two nodes is the share of their neighbours they have in
  common (Jaccard). This ignores relation and direction, unlike the
  project's twin definition, so that the saved files, whose predicates do
  not map onto ours, are read the same way.

**Controls.** Each control is drawn 10 times from all far nodes on the same
side, and the share is averaged.
- *Random*: k distinct far nodes.
- *Matched on relation*: for each top far node, one reached by an edge of the
  same relation and direction.
- *Matched on degree*: for each top far node, one in the same bin of log2 of
  degree.

A k is used only when both sides have at least 2k far nodes, so a control
can differ from the top. No matched draw ran short. A *hub* has 1,000 or
more distinct neighbours: 1,102 nodes of our training graph. The hub-free
version removes them from both sides.

**Uncertainty.** Intervals are 95% bootstrap intervals over predictions.
Each prediction's top list stays paired with its controls.

**Our RotatE.** This is the run of [other-models.md](other-models.md): 256
complex numbers per node, margin 9, rate 0.01, 50 epochs, validation MRR
0.46. Only its best checkpoint was kept, which is also its last (epoch 50),
so TracIn here is one checkpoint: the dot product of the two loss gradients,
with the learning rate left out. The gradients were checked against PyTorch
Geometric's autograd in `tests/test_middle_edge.py`.

The predictions are 120 held-out (test) edges: 60 treats-like (`treats`,
`treats_or_applied_or_studied_to_treat`, `applied_to_treat`,
`ameliorates_condition`) and 60 of other relations. All are chosen at random
among those the model ranks in its top 10 from both ends, among 1,000
candidates, and whose two nodes each have at least 20 training neighbours.
TracIn for the joins uses true edges only. The run took 3 minutes on 8
Hatteras cores.

## 1. Joins on held-out edges

![Joined by one edge: top far nodes against three controls](figures/middle-edge-joins.png)

*Share of (x, S') pairs joined by one training edge. Dark blue: top k far
nodes by TracIn. Grey, orange and green: the three controls. Bars are 95%
intervals over predictions. n is how many predictions had enough far nodes
for that k.*

| k | top | random | same relation | same degree | top minus same degree |
|---|---|---|---|---|---|
| 10, treats-like (n = 60) | 0.224 | 0.125 | 0.194 | 0.197 | +0.026 (+0.005 to +0.047) |
| 50, treats-like (n = 34) | 0.176 | 0.091 | 0.124 | 0.155 | +0.021 (+0.009 to +0.033) |
| 10, treats-like, no hubs (n = 56) | 0.181 | 0.098 | 0.155 | 0.162 | +0.019 (0.000 to +0.039) |
| 10, other relations (n = 60) | 0.357 | 0.357 | 0.364 | 0.379 | −0.022 (−0.062 to +0.020) |
| 10, other relations, no hubs (n = 34) | 0.123 | 0.059 | 0.106 | 0.091 | +0.032 (−0.016 to +0.087) |

What this shows:
- Against random far nodes, the top ones of treats-like predictions are
  joined almost twice as often. Most of that difference is degree: top far
  nodes are better connected. The same-degree control closes about three
  quarters of the gap.
- What is left, 2 to 3 points, is consistent across k. The top beats the
  same-degree control in 53% of predictions at k = 10 and 79% at k = 50.
- For other relations, the top far nodes are no more joined than any
  control while hubs are allowed. Without hubs, the top shows a small
  excess, but the intervals include zero.
- Pairs that share a neighbour are common at every setting: 64% for the top
  at k = 10 on treats-like edges, 53% random, 66% same degree. True two-step
  paths (x = S') are 0.03% of top pairs, the same as the controls.

## 2. Is it likeness?

![Likeness of the top far nodes to the other end](figures/middle-edge-likeness.png)

*Left: for the top k far nodes at O, the percentile of their likeness to S
among all far nodes at O. Right: the same for far nodes at S and likeness to
O. 0.5 is chance. Coloured: held-out edges, with 95% intervals. Grey: the four
saved results, read in the stand-in graph.*

- Tail side, k = 10: 0.66 (0.61 to 0.70) for treats-like edges and 0.62
  (0.57 to 0.67) for others. The drugs and genes TracIn ranks highest at O
  are more like S than most of what links to O.
- Head side, k = 10: 0.59 (0.56 to 0.63) for treats-like edges. For other
  relations it is 0.55, and the interval includes chance.
- So the similarity is there, as the explanation says, but it is moderate.
  It does not run through single edges between the two sides (section 1).
- The saved results are high on the head side (0.75 to 0.98 at k = 5). On
  the tail side they are mixed: 0.21 and 0.32 for the two multiple sclerosis
  antibodies at k = 5. In our graph those antibodies have 3 and 232 edges,
  so their likeness to anything there is poorly measured.

## 3. Edges that share nothing with the prediction

![Scores of edges that share nothing with the prediction](figures/middle-edge-unrelated.png)

*Left: the largest positive TracIn score among edges that share no node and
no relation with the prediction, divided by the largest score at S or O. Blue
dots: 10 treats-like held-out predictions on our RotatE, in three versions.
Orange: the four saved results. Right: in three of the saved results, the share
of these edges that could be a middle edge (one end a neighbour of S, the
other a neighbour of O), by score decile.*

RotatE's TracIn terms: f(h, r, t) = margin − |h·e^{iθ_r} − t|. The loss of a
true edge is −log σ(f), so dL/df = −σ(−f). For a false edge it is
−log σ(−f), so dL/df = σ(f). The TracIn score of a training example is
⟨∇L_prediction, ∇L_example⟩. Each gradient lives only on the rows of its
triples' heads, tails and relations. So an example scores nonzero only when
one of its triples shares a row with one of the prediction's triples.

- With true edges only, sharing S, O or r is required. A middle edge never
  scores.
- With a training edge's sampled false edges in its loss, a false edge that
  lands on S or O makes that edge score.
- With the prediction's own false edges in its loss, every training edge at
  one of those false edges' nodes scores, whatever it is.

This was computed over all 6.65 million training edges, with 4 false edges
per edge as in training and 4 for the prediction:

| version | edges sharing nothing that score nonzero (of 6.64 M) | in the top 1,000 | middle edges vs other such edges (AUC) |
|---|---|---|---|
| true edges only | 0 | 0 | 0.50 |
| false edges in the training loss | 70 to 7,288 (median 2,083); almost all negative | 0 | 0.50 |
| false edges in both losses | 1,437 to 11,863 (median 8,163) | 43 to 870 | 0.50 |

*Ranges are over the 10 predictions.*

The saved results look different:
- Of the roughly 95,000 distinct edges in each "treats" file, 91,000 to
  94,000 share nothing with the prediction, and every one scores above zero.
  Their largest score is about 3% of the largest at O.
- Two files with the same disease (Ublituximab and Alemtuzumab for
  relapsing-remitting multiple sclerosis) share 59,837 edges. Their scores on
  those edges have a rank correlation of 0.51. The Norfloxacin file against
  either has a rank correlation of 0.14.
- Among those edges, the ones that could be middle edges score higher than
  the rest: AUC 0.79, 0.57 and 0.62 for the three "treats" files. Edges with
  either end next to S or O also score higher, though less so (0.61, 0.51,
  0.56).
- The Miglustat file holds only 9,094 edges. Every edge in it that shares
  nothing with the prediction joins a neighbour of S to a neighbour of O. It
  seems to have been scored only on the paths of length three, so it cannot
  be compared this way.

So false edges, at the rate used in training, do not reproduce the saved
files:
- They give too few edges sharing nothing a nonzero score.
- They show no preference for middle edges.

Other possibilities fit what the files show, and none was tested:
- many more false edges, or false edges redrawn at each of many checkpoints;
- a regularisation term over the whole embedding table in the prediction's
  gradient, which would give every training edge a nonzero score;
- a model with parameters shared across nodes, or with message passing.

The cross-file correlation says the score of an edge sharing nothing depends
on the prediction, and more alike for two predictions with the same disease.
So a term that is the same for every prediction does not explain it alone.

## 4. The four saved results

![Joins in the four saved results, in the stand-in graph](figures/middle-edge-saved.png)

*As in figure 1, one panel per saved result, without intervals: one
prediction each. Ublituximab has only 12 scored far nodes at S, so only
k = 5 can be tested.*

**What the files are.** Searched read-only: `trac`, `t2`,
`SimplePredictions`, `protoroborotor`, `TracIn`, other projects under
`~/Projects/experiments`, the vault, and Hatteras.
- `trac` and `t2` hold only the outputs and viewers. `TracIn` is a clone of
  the authors' image-classification repository.
- `protoroborotor` trains PyTorch Geometric RotatE on ROBOKOP slices with
  50 numbers per node and one false edge per true one. Its only slice on disk
  is chemical–disease, which covers 21 to 45% of the files' edges.
- Its edge maps number predicates differently from the files, and
  differently between the "treats" files and the Miglustat file. So the
  three "treats" files and the Miglustat file come from at least two
  different graphs.
- The cleangat README says the TracIn graph was built with SimplePredictions'
  `multi_filter_1`. That is the filter our graph reimplements, applied to a
  later ROBOKOP build.
- **The code, model and training graph that produced the files were not
  found.**

**Stand-in.** Our graph (all three splits), matched by CURIE, plus every edge
listed in the file.

| file | distinct edges | nodes in our graph | edges in our graph | edges in the full ROBOKOP 1.0.5 dump |
|---|---|---|---|---|
| Ublituximab → RRMS | 96,370 | 62% | 60% | 86% |
| Norfloxacin → streptococcal pneumonia | 94,632 | 67% | 64% | 80% |
| Alemtuzumab → RRMS | 95,368 | 62% | 54% | 82% |
| Miglustat → Gaucher disease | 8,610 | 93% | 50% | 74% |

*An edge counts as present when its two nodes share any edge in that graph.*

**Joins.** These are mixed:
- At k = 5, the top far nodes are never joined by one edge in three of the
  files; the controls give 4 to 18%. In the two multiple sclerosis files those
  pairs instead share neighbours (92 to 96%). The Norfloxacin file has 16%,
  inside the range of its controls (4 to 21%).
- The Alemtuzumab file shows more joins than every control at k = 20 and 50
  (0.30 and 0.26, against at most 0.20). The Miglustat file does at k = 50
  (0.33 against at most 0.19), but not at k = 20.
- The Norfloxacin file is at the level of the random and same-relation
  controls.
- Edges missing from the stand-in can only lower the joined shares. They
  lower the controls too, so the comparison is less affected than the
  levels.

## 5. The best completed paths, read

The paths below go S - x - S' - O through the top 20 far nodes at each end,
ordered by the sum of the two ranks. The ranks (x, S') are shown. The middle
edge comes from the stand-in graph.

**Ublituximab → relapsing-remitting multiple sclerosis**
- (1, 8) Ublituximab studied for primary progressive MS; Evobrutinib
  studied for it; Evobrutinib studied for RRMS.
- (2, 7) Ublituximab studied for MS; Ceralifimod studied for MS and for RRMS.
- (1, 9) Ublituximab studied for primary progressive MS; fingolimod studied
  for it; fingolimod treats RRMS.
- (7, 1) Ublituximab studied for follicular lymphoma; IFNAR2 is a target for
  follicular lymphoma and for RRMS.

**Norfloxacin → streptococcal pneumonia**
- (2, 4) Norfloxacin treats Klebsiella pneumonia; Linezolid studied for it;
  Linezolid treats streptococcal pneumonia.
- (1, 7) Norfloxacin treats Pseudomonas pneumonia; Trovafloxacin treats it
  and streptococcal pneumonia.
- (3, 5) Norfloxacin treats osteomyelitis; erythromycin estolate treats it
  and streptococcal pneumonia.

**Alemtuzumab → relapsing-remitting multiple sclerosis**
- (1, 7) Alemtuzumab studied for secondary progressive MS; fingolimod
  studied for it; fingolimod treats RRMS.
- (1, 9) Same, through human interferon beta.
- (3, 8) Alemtuzumab studied for neuromyelitis optica; Eculizumab treats it
  and is studied for RRMS.

**Miglustat → Gaucher disease**
- (4, 7) Miglustat studied for "liver disorder"; Eliglustat studied for it;
  Eliglustat treats Gaucher disease.
- (4, 11) Same, through Imiglucerase.
- (10, 1) Miglustat causes diarrheal disease; the gene SI is linked to it by
  `has_phenotype`; SI is a target for Gaucher disease.
- (12, 3) Miglustat studied for splenomegaly; GAA has the phenotype; GAA is a
  target for Gaucher disease.

**Do they read as explanations?** As analogies, mostly yes:
- "Another drug for a closely related disease also treats this one" is a
  sensible reason to expect the edge, and the antibiotic and MS paths read
  that way.
- They explain why the edge is plausible from similar drugs. They do not say
  how the drug works.

Some go through generic or odd links:
- Ublituximab via follicular lymphoma and IFNAR2.
- Miglustat's best paths to the two other Gaucher drugs run through "liver
  disorder", not through glucosylceramide or the enzyme.
- The SI path rests on Miglustat's gut side effects, not on why it treats
  Gaucher disease.

## Is a TracIn that credits the middle edge worth building?

On this evidence, no:
- Top far nodes are joined by a middle edge only 2 to 3 points more often
  than far nodes of the same degree. So most middle edges such a method
  found would be there for random far nodes of the same degree too.
- The likeness that drives the prediction shows up mostly as shared
  neighbours and hubs, not single edges.
- A more direct explanation would show, for each top S', the neighbours it
  shares with S. That is the likeness itself, and it can be read off the
  graph without new attribution machinery.

## What remains unknown

- **What produced the saved results**: the model, code, training graph and
  checkpoints. With them, the nonzero scores of edges sharing nothing could
  be settled by recomputing a few predictions, which takes minutes with
  `cleangat.middle_edge`.
- **Whether more checkpoints change it.** Only the final checkpoint of our
  RotatE exists. TracIn over several checkpoints weights early training,
  when vectors are less settled.
- **Whether DistMult, or a model with message passing, behaves differently.**
  A model with message passing could credit middle edges directly. Another
  session is running TracIn on DistMult.
- **How joins depend on how well the edge is predicted.** All 120 held-out
  edges were ranked in the top 10.
- **Other false-edge settings**: more false edges, or ones redrawn per
  checkpoint, were not tried.
