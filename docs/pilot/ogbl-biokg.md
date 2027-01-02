# Why ogbl-biokg looks different

> **Do not rely on this page yet.** Our copy of the graph lacks about 10% of its true edges, and
> they were scored as wrong answers. Everything here is being rerun on the complete graph.

*MRR, similarity, near-copy, copying and hidden edge are defined in
[the findings](../findings.md).*

ogbl-biokg has more near-copies than ROBOKOP (59% of hidden edges against 45%), yet copying
scores 0.28 on those edges, against 0.66 on ROBOKOP. It is also the one graph where RotatE
clearly beats copying on them (0.43 against 0.28), and one where how well connected a node is
matters as much as similarity.

**In short**

- Its near-copies are poor guides. They single out the right answer for 25% of the questions
  they could help with, against 50% to 78% on the other four graphs.
- RotatE's lead comes from one relation, `function-function`. Most of it can be had without a
  model, by copying only from near-copies and doing it at both ends of the edge.
- The 37 side-effect relations are a quarter of the hidden edges and produce most of the
  effect of connectedness. Nothing we tried got more out of them than counting how
  many edges each drug has, or only slightly more. RotatE and DistMult do worse than guessing.

Each hidden edge asks two questions, one for each end that is removed. We call the end that is
left the kept node. Unless a figure says otherwise, scores are for a random 30,000 of each
graph's tuning edges, with the same candidates as every score in the findings.

## 1. Near-copies that do not point to one answer

For every question where a node similar enough to be a near-copy of the kept node has the
right edge, we let only the near-copies vote, each by its similarity squared. We then counted
the wrong answers with at least as many votes as the right one.

![How many wrong answers near-copies back as strongly as the right one](figures/biokg-singled-out.png)

*Blue: no wrong answer has as many votes, so the near-copies single out the right one.*

On ROBOKOP the near-copies single out the right answer 78% of the time, and on ogbl-biokg 25%.
The same holds relation by relation. `function-function` and two protein relations have
near-copies for at least 90% of their edges, as some ROBOKOP and PrimeKG relations do, and
their near-copies single out the answer for 17% to 32% of questions, against 53% to 100%.

Two simpler explanations do not fit:

- **It is not that near-copies back more candidates.** On ogbl-biokg they give some support to
  18 wrong answers in a typical question. On ROBOKOP it is 20 and on PrimeKG 136. What differs
  is that a few wrong answers get as much support as the right one. Exact ties are rare.
- **It is not only that the near-copies are less close.** Where the closest has a similarity
  between 0.6 and 0.7, they single out the answer for 21% of ogbl-biokg's questions, and for
  51% to 69% on the other graphs.

## 2. What `function-function` is

Its nodes are Gene Ontology terms, such as "lipid metabolic process", and its edges join a term
to every broader term above it, however far up. We looked up 50 randomly drawn edges in
today's ontology, after setting aside some whose identifiers we knew to be retired. In 43 both terms
still exist, and 28 of those are linked there as broader and narrower terms, or as part of or
regulating one another. For the same terms paired at random it was 4 of 44.

Every edge is listed in both directions under one name, so nothing in the graph says which term
is the broader. The typical term has 15 edges. The term at the top, "biological process", has
26,663, and appears under three identifiers.

Copying does badly here for two reasons, which we measured by changing one thing at a time. Of
the two terms, we call the one with fewer edges the specific one.

![Ways of copying on function-function, and what cutting paths does](figures/biokg-functions.png)

**The crowd outvotes the near-copies.** Copying lets every node that shares an edge vote. Here
thousands of terms share the few at the top, and their small votes add up. When the specific
term is kept, letting only near-copies vote raises the score from 0.33 to 0.48.

**Copying looks from one end only.** When the general term is kept, few terms resemble it. The
answer, a specific term, often does have a near-copy, and that near-copy has the edge. Copying never uses
this. Asking instead which candidates resemble a node already linked to the general term raises
the score from 0.13 to 0.40.

With both changes, copying scores 0.46 on `function-function`, where plain copying scores 0.23
and RotatE 0.54.

## 3. What RotatE has that copying does not

The same two changes can be made on every graph.

![Copying from near-copies at both ends, on five graphs](figures/biokg-ends.png)

*Edges with no near-copy have no votes here and are ranked at random, which is why this version
does badly overall on FB15k-237.*

On ogbl-biokg's edges with a near-copy it scores 0.44 and RotatE 0.43. On every other graph it
is ahead of RotatE too. So ogbl-biokg is not an exception in which a model gets more from
near-copies than can be copied from them. It is a graph on which our version of copying wastes them.

This comparison favours copying a little, because these edges were picked for having a
near-copy with the right edge. Over all edges RotatE is still ahead on ogbl-biokg, 0.30 against
0.26.

**What is left is not two-step paths.** On `function-function` RotatE stays ahead, 0.54 against
0.46. An obvious candidate is the hierarchy itself: if A is under B and B is under C, then A is
under C. To test it we took 2,000 hidden edges and cut every two-step path between their ends,
then trained RotatE again on the hierarchy alone, from two random starts. We cut the steps at
the better connected end, so that the other end kept all its edges. For comparison we cut as many edges
of the same nodes that were on no such path.

RotatE scored 0.66 on those edges with nothing cut, 0.64 with other edges cut and 0.67 with the
paths cut (right panel of the figure in section 2; each is good to about 0.01). So it does not need
those paths. We did not test longer ones, and did not find what the rest of its lead comes from.

## 4. Why the side effects are so hard

These relations join two drugs that, taken together, cause a kind of side effect, such as
"cardiovascular system disease". There are 62,674 pairs of about 640 drugs, and a typical pair
has 8 of the 37 relations. Copying scores 0.05 on them, RotatE 0.010 and DistMult 0.005. Guessing
scores about 0.015. There were three possible causes.

**Relations that say nearly the same thing: yes, for the trained models.** Our split hides all
the relations of a pair together. So in training the right answer is never linked to the kept
drug, while 52% of the wrong answers are, by some other side effect.

![Wrong answers ranked above the right one](figures/biokg-linked.png)

RotatE ranks 76% of those linked wrong answers above the right one, and only 22% of the others.
It puts drugs that interact with the kept drug in any way near the top, and on these questions that
counts against it.

To see how much this matters we took the side-effect edges alone, changed one thing at a time
and trained again.

![The side-effect relations with one thing changed at a time](figures/biokg-side-effects.png)

*MRR on each graph's own hidden edges. Merging leaves fewer wrong answers, so guessing does better there
too. The models score higher on the first graph than in the full one, where they were kept at the epoch that
was best for all relations.*

Hiding each relation of a pair by itself raises RotatE from 0.03 to 0.06 and DistMult from 0.02 to
0.06. That puts them above counting edges for the first time, but still very low.

**No near-copies: not in itself.** Merging the 37 relations into one gives 98% of hidden edges a
near-copy, where before none had one. Copying rises to 0.31. But ranking drugs by nothing but
their number of edges scores 0.29. And when we exchanged the drugs' partners at random, so that
only each drug's number of partners was kept, 96% of edges still had a near-copy. Drugs with
many partners share many by chance. These near-copies say little beyond that.

**Very well connected drugs: yes.** In all four versions copying does no better, or barely better,
than counting edges. So how many partners a drug has is nearly all that copying finds here. The
trained models fall short even of that, except when each relation is hidden by itself.

## 5. How much each group of relations explains

We left out one group of hidden edges at a time and averaged again. Nothing was retrained.

![Scores with each group of relations left out](figures/biokg-blocks.png)

- **`function-function` is RotatE's lead.** With it, RotatE is ahead of copying by 0.15 on edges
  with a near-copy. Without it, by 0.02.
- **It is not the whole of copying's low score.** Without it copying scores 0.31 on edges with a
  near-copy, still less than half of ROBOKOP's 0.66. No single group brings it close, because
  the protein relations have the same kind of near-copies.
- **The side effects are most of the connectedness effect.** Their drugs have thousands of edges
  each. Without them, the rank correlation between RotatE's score and the number of edges of the
  less connected node goes from −0.57 to −0.20. Scores still fall among nodes with
  more than about 16 edges.
- **They also hold the overall score down.** Without them RotatE scores 0.39 and copying 0.25,
  and 77% of edges have a near-copy.

## 6. What to measure on a new graph

The share of edges with a near-copy says how often copying has something to go on. It does not say
whether that is any good, and as the merged side effects show, a graph can be full of near-copies that mean
little. The second number to measure is **how often the near-copies single out
the right answer**. Like the first, it takes only a set of hidden edges and no model.

![RotatE's score against both measures, by relation](figures/biokg-property.png)

*Each dot is one of the 52 relations, over the five graphs, with at least 100 sampled edges that
have a near-copy.*

On edges with a near-copy, RotatE's score follows the second number (rank correlation 0.71) and
hardly follows the first (0.26). For copying it is 0.79 against 0.28, though there the
link is partly built in, since copying uses the same votes.

It also orders the graphs:

| | Edges with a near-copy | Near-copies single out the answer | Copying, those edges | RotatE, those edges |
|---|---|---|---|---|
| ROBOKOP | 45% | 78% | 0.66 | 0.62 |
| PrimeKG | 78% | 61% | 0.52 | 0.52 |
| FB15k-237 | 7% | 59% | 0.59 | 0.51 |
| Hetionet | 41% | 50% | 0.47 | 0.42 |
| ogbl-biokg | 59% | 25% | 0.28 | 0.43 |

So to guess how a new graph will go:

1. Few near-copies: expect low scores from everything.
2. Many near-copies that single out the answer: copying and RotatE will both do well, and about equally.
3. Many near-copies that do not: both will do worse. RotatE will be ahead where the crowd
   outvotes the near-copies, or where they sit at the answer's end.

The fit is loose. ogbl-biokg and Hetionet are level for RotatE although their near-copies differ a
great deal, and among ogbl-biokg's own 11 relations the second number barely orders RotatE's
scores (0.25). `function-function` is the main reason: RotatE does better there than its near-copies suggest.

## What we do not know

- **Why ogbl-biokg's near-copies are poor guides.** We showed that it is not their closeness or
  how many candidates they back. We did not find what it is.
- **What the rest of RotatE's lead on `function-function` is.** It is not two-step paths.
- **How the side effects would score under the benchmark's own split.** We used the same kind of split on
  every graph, which hides all edges of a pair together.
- **Whether the order of the five graphs would hold for others.** Five is a small number.

## Details

- `cleangat.candidate_support` scores every candidate of the sampled questions in each way. It
  checks its copying scores against the ranks saved earlier. Jobs: `slurm/hatteras/candidate-support.sh`.
- `cleangat.biokg_variants` writes the altered graphs, and `slurm/hatteras/biokg-variants.sh`
  trains on them.
- `cleangat.biokg` writes the results in `data/biokg/`, and `python -m cleangat.biokg_page`
  draws the figures.
