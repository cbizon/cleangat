# What is different about ogbl-biokg

*MRR, similarity, near-copy, copying and hidden edge are defined in
[the findings](../findings.md).*

ogbl-biokg is the one graph where RotatE clearly beats copying on edges that have a near-copy
(0.65 against 0.56), and where scores fall steeply as nodes get better connected. We asked what in
the graph causes that, and what it says about predicting how a new graph will go.

**In short**

- Two unusual blocks of relations explain both. Nearly a third of its edges are the
  Gene Ontology, in which each term is linked to its parent terms and also to the parents' parents, and so
  on to the top. Most of these edges are redundant: about four in five follow from the others. About a
  quarter of the graph's edges are 37 drug-to-drug relations that largely repeat each other.
- RotatE's lead comes from the Gene Ontology edges alone. Copying can match it there without a model, if only
  near-copies vote and both ends of the edge are used.
- The fall with connectedness comes from the side-effect relations. Nothing we tried does
  much better on them than counting how many edges each drug has.
- The rest of the graph behaves like ROBOKOP.

Each hidden edge asks two questions, one for each end that is removed. We call the end that is
left the kept node. Unless a figure says otherwise, scores are for a random 30,000 of each graph's
tuning edges, with the same candidates for every method.

## 1. What the graph is made of

| | Nodes | Edges | Relations | Edges listed in both directions | Links whose pair has another relation too | Edges between nodes of one type |
|---|---|---|---|---|---|---|
| ROBOKOP | 316,952 | 7,392,256 | 207 | 5% | 9% | 24% |
| Hetionet | 45,158 | 2,250,197 | 24 | 0% | 13% | 21% |
| ogbl-biokg | 93,773 | 5,289,450 | 51 | 76% | 33% | 76% |
| PrimeKG | 129,375 | 4,050,064 | 30 | 0% | 0% | 44% |
| FB15k-237 | 14,541 | 310,116 | 237 | 12% | 27% | has only one type |

*Hidden edges included. A link is one relation between one pair of nodes, counted once whichever way
it is listed.*

Among the biomedical graphs, ogbl-biokg has by far the most edges between nodes of one type, and it
lists all of those in both directions. It also has the most links that share their pair with another
relation. These differences alone do not decide the scores: its protein-to-protein relations have
both, and copying scores 0.76 on them and RotatE 0.72.

Two blocks stand out.

**`function-function`, 30% of hidden edges.** This is the Gene Ontology, a hierarchy of biological
terms. "Lipid metabolic process" sits under "metabolic process", which sits under "biological process".
The graph links each term to its parents and also to every term above those. So it has an edge from
"lipid metabolic process" straight to "biological process", although the other two edges already imply it.

**Most of these edges are redundant, but not all.** We compared them with the copy of the ontology
in ROBOKOP. Of the links whose two terms are both in it, 88% join a term to one above it, against 10%
when the same terms are paired at random. Of those, 82% follow from other links in the graph, and
the rest do not. Only 41% of the links could be checked this way, because the others involve a term that
is missing from ROBOKOP's copy.

Every edge is listed in both directions under one name, so nothing says which term is the broader.

**Side effects, 24% of hidden edges.** 37 relations join two drugs that, taken together, cause a
kind of side effect, such as "cardiovascular system disease". There are 62,899 pairs among about 640
drugs, and a typical pair has 9 of the 37 relations.

## 2. Do its near-copies point to one answer?

For every question where a near-copy of the kept node has the right edge, we let only the
near-copies vote, each by its similarity squared. We then counted the wrong answers with at least as
many votes as the right one.

![How many wrong answers near-copies back as strongly as the right one](figures/biokg-singled-out.png)

*Blue: no wrong answer has as many votes, so the near-copies single out the right one.*

They single out the right answer for 74% of questions, close to ROBOKOP's 78% and more than on the
other three graphs. So near-copies are as good a guide here as elsewhere. What is different is what
copying makes of them in one relation.

## 3. Why copying does badly on `function-function`

96% of its hidden edges have a near-copy, yet copying scores 0.43 and RotatE 0.75. We changed one
thing about copying at a time. Of the two terms, we call the one with fewer edges the specific one.

![Ways of copying on function-function, and what cutting paths does](figures/biokg-functions.png)

**The crowd outvotes the near-copies.** Copying lets every node that shares an edge vote. Here
thousands of terms share the few at the top, and their small votes add up. When the specific term is
kept, letting only near-copies vote raises the score from 0.53 to 0.85.

**Copying looks from one end only.** When the general term is kept, few terms resemble it. The
answer, a specific term, often does have a near-copy with the same edge, but copying never uses it.
Asking instead which candidates resemble a node already linked to the general term raises the score
from 0.32 to 0.62.

With both changes copying scores 0.77, level with RotatE's 0.75. The two are not doing the same thing,
though: copying is ahead when the specific term is kept (0.87 against 0.70), and RotatE when the
general one is (0.79 against 0.66).

**RotatE does not need the paths through the hierarchy.** If A is under B and B is under C, then A is
under C, so a model could be following such steps. We took 2,000 hidden edges, cut every two-step
path between their ends, and trained RotatE again on the Gene Ontology edges alone, from two random starts. We
cut the steps at the better connected end, so that the other end kept all its edges. For
comparison we cut as many edges of the same nodes that were on no such path. RotatE scored 0.79 on
those edges with nothing cut, 0.77 with other edges cut and 0.78 with the paths cut, each good to
about 0.01. We did not test longer paths.

## 4. The same two changes on every graph

![Copying from near-copies at both ends, on five graphs](figures/biokg-ends.png)

*Edges with no near-copy get no votes here and are ranked at random, which is why this version does
badly overall on FB15k-237.*

On edges with a near-copy this version is ahead of RotatE on all five graphs, by between 0.02 on
PrimeKG and 0.19 on Hetionet. So ogbl-biokg is not an exception in which a model gets more out of
near-copies than can be copied from them. The comparison favours copying a little, because these
edges were picked for having a near-copy with the right edge.

## 5. Why the side effects are so hard

Copying scores 0.13 on them, RotatE 0.02 and DistMult 0.01. Guessing scores 0.02. We tested three
possible causes.

**Relations that repeat each other: yes, for the trained models.** Our split hides all the relations
of a pair together. So in training the right answer is never linked to the kept drug, while 47% of the
wrong answers are, by some other side effect.

![Wrong answers ranked above the right one](figures/biokg-linked.png)

RotatE ranks 69% of those linked wrong answers above the right one, and only 18% of the others. It
puts drugs that interact with the kept drug in any way near the top, and on these questions that
counts against it.

To see how much this matters we took the side-effect edges alone, changed one thing at a time and
trained again.

![The side-effect relations with one thing changed at a time](figures/biokg-side-effects.png)

*MRR on each graph's own hidden edges. Merging leaves fewer wrong answers, so guessing does better
there too. The models score higher on the first graph than in the full one, where they were kept at the
epoch that was best for all relations.*

Hiding each relation of a pair by itself raises RotatE from 0.07 to 0.13 and DistMult from 0.04 to
0.11. They then do about as well as copying, and no better.

**Too few near-copies: not in itself.** Only 13% of these edges have a near-copy. Merging the 37
relations into one gives 98% of them one, and copying rises to 0.31. But ranking drugs by nothing but
their number of edges scores 0.29. And when we exchanged the drugs' partners at random, so that only
each drug's number of partners was kept, 95% of edges still had a near-copy. Drugs with many partners
share many by chance, so these near-copies say little beyond that.

**Very well connected drugs: yes.** In all four versions copying does no better, or barely better,
than counting edges. How many partners a drug has is nearly all that copying finds here.

## 6. How much each block explains

We left out one group of hidden edges at a time and averaged again. Nothing was retrained.

![Scores with each group of relations left out](figures/biokg-blocks.png)

- **`function-function` is the whole of RotatE's lead.** Without it copying is ahead, 0.65 against
  0.57 on edges with a near-copy and 0.41 against 0.35 on all edges.
- **The side effects are the whole of the fall with connectedness.** Without them, the rank correlation
  between RotatE's score and the number of edges of the less connected node goes from −0.49 to
  −0.05.
- **The side effects also hold the overall score down.** Without them RotatE scores 0.61 and copying
  0.51.

## 7. What to measure on a new graph

The share of edges with a near-copy says how often copying has something to go on. It does not say
whether that is any good, and as the merged side effects show, a graph can be full of near-copies that
mean little. The second number to measure is **how often the near-copies single out the right
answer**. Like the first, it takes only a set of hidden edges and no model.

![RotatE's score against both measures, by relation](figures/biokg-property.png)

*Each dot is one of the 54 relations, over the five graphs, with at least 100 sampled edges that have
a near-copy.*

On edges with a near-copy, RotatE's score follows the second number (rank correlation 0.73) better
than the first (0.54). On the four other graphs alone it is 0.76 against 0.32. Within ogbl-biokg
it is the other way round (0.46 against 0.88), but that is only 13 relations.

| | Edges with a near-copy | Near-copies single out the answer | Copying, those edges | RotatE, those edges |
|---|---|---|---|---|
| ROBOKOP | 45% | 78% | 0.66 | 0.62 |
| ogbl-biokg | 67% | 74% | 0.56 | 0.65 |
| PrimeKG | 78% | 61% | 0.52 | 0.52 |
| FB15k-237 | 7% | 59% | 0.59 | 0.51 |
| Hetionet | 41% | 50% | 0.47 | 0.42 |

So to guess how a new graph will go:

1. Few near-copies: expect low scores from every method on most edges.
2. Near-copies that usually single out the answer: expect high scores on the edges that have them.
3. Then look for a large relation in which most nodes share a few very general neighbours, such as
   a hierarchy that links each term to everything above it. There plain copying will fall behind RotatE.
4. And look for many relations between the same pairs of nodes. If all the edges of a pair are hidden
   together, trained models can do worse than guessing on them.

The third and fourth each rest on one block of one graph.

## A trap with this benchmark

The files the benchmark calls "raw" hold only its training edges. The 325,756 edges of its
validation and test splits are in separate files. Built from the raw files alone, the graph lacks
about 10% of its true edges, and each of those counts as a wrong answer. Near-copies back exactly
those edges, so copying is hit hardest: it scores 0.20 that way and 0.42 on the whole graph.

Any graph that is known to be incomplete has the same problem to some degree, ROBOKOP included. Some
of the "wrong" answers that near-copies back will be true edges nobody has recorded, and we cannot tell how many.

## What we do not know

- **How the side effects would score under the benchmark's own split.** We used the same kind of split
  on every graph, which hides all edges of a pair together.
- **Whether the order of the five graphs would hold for others.** Five is a small number.


## Details

- `cleangat.external_graphs` builds the whole graph from the benchmark's raw and split files, and
  `slurm/hatteras/complete-biokg.sh` trains on it.
- `cleangat.candidate_support` scores every candidate of the sampled questions in each way. It checks
  its copying scores against the ranks saved earlier. Jobs: `slurm/hatteras/candidate-support.sh`.
- `cleangat.biokg_variants` writes the altered graphs, and `slurm/hatteras/biokg-variants.sh` trains
  on them.
- `cleangat.biokg` writes the results in `data/biokg/`. Its `hierarchy` command counts the redundant Gene
  Ontology links.
- `python -m cleangat.biokg_page` draws the figures.
