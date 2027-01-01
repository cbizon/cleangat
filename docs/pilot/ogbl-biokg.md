# Why ogbl-biokg looks different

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
  effect of connectedness. Trained models do worse on them than guessing, because of how the
  edges were hidden.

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
to every broader term above it, however far up. In a random sample of 50 edges, 43 still had
both terms in today's ontology, and 28 of those were linked there as broader and narrower terms
or by one of two closely related links. For terms paired at random it was 4 of 44.

Every edge is listed in both directions under one name, so nothing in the graph says which term
is the broader. The typical term has 15 edges. The term at the top, "biological process", has
26,663, and appears under three identifiers.

Copying does badly here for two reasons, which we measured by changing one thing at a time.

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

CUTS

## 4. Why the side effects are so hard

SIDE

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
whether that is any good. The second number to measure is **how often the near-copies single out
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
- **Whether the order of the five graphs would hold for others.** Five is a small number.

## Details

- `cleangat.candidate_support` scores every candidate of the sampled questions in each way. It
  checks its copying scores against the ranks saved earlier. Jobs: `slurm/hatteras/candidate-support.sh`.
- `cleangat.biokg_variants` writes the altered graphs, and `slurm/hatteras/biokg-variants.sh`
  trains on them.
- `cleangat.biokg` writes the results in `data/biokg/`, and `python -m cleangat.biokg_page`
  draws the figures.
