# Copying as a predictor

*MRR, similarity, near-copy and hidden edge are defined in [the findings](../findings.md).*

The copying lookup predicts an edge by looking for similar nodes that already have it.
Nothing is trained. This page says exactly how it works and how much its settings matter.

## How it works

To answer "gene G is expressed in ?", take every other node that shares at least one edge
with G. Each one that is expressed in a tissue supports that tissue. A candidate's score
adds up the support it gets. "? is expressed in the spleen" is answered the same way from
nodes similar to the spleen. Only the relation being asked about counts. Ties are broken
at random, and a candidate with no support ranks behind every one that has some.

Similarity is the number of edges two nodes share divided by the number either has, where
an edge counts as shared if it has the same relation, direction and other node. Only
training edges are used.

We tried four ways of adding up support, each with a minimum similarity X below which a
node is ignored:

- whether any similar node supports the candidate;
- how many do;
- the sum of their similarities;
- the sum of their squared similarities.

## How much the settings matter

MRR on ROBOKOP's 369,519 tuning edges, against the same candidates as every model:

| Way of adding up | No minimum | Best minimum | At the best |
|---|---|---|---|
| Any | 0.024 | 0.6 | 0.126 |
| How many | 0.147 | 0.15 | 0.346 |
| Sum of similarities | 0.298 | 0.1 | 0.370 |
| Sum of squared similarities | 0.374 | 0.1 | **0.394** |

Close matches should count for more, and distant ones still help. Keeping only near-copies
(a minimum of 0.5) gives 0.289 at best.

Everywhere else in this project we use squared similarities with no minimum, which scores
0.374. Nothing about it is fitted to a graph, so it can be compared across graphs. Tuning
the minimum on ROBOKOP brings it to 0.394, close to RotatE's 0.399.

## Where it wins and where it loses

Among the 30 ROBOKOP relations with at least 1,000 hidden edges, RotatE is ahead of copying
by more than 0.02 on 16 and behind by as much on 7.

- **RotatE is ahead** on relations that form hierarchies or link genes to genes:
  `subclass_of` (0.57 against 0.39), `occurs_in` (0.38 against 0.24), `has_part` (0.45
  against 0.34) and `directly_physically_interacts_with` (0.16 against 0.09).
- **Copying is ahead** on `temporally_related_to` (0.76 against 0.56), two lipid relations,
  `affects:transport:increased` (0.98 against 0.84) and `has_participant` (0.72 against
  0.65), and slightly on large association relations such as `located_in` (0.45 against
  0.42).

Copying has nothing to say about the 2% of hidden edges that no other node could supply. It
ranks those at random.

## Details

- `cleangat.similarity` computes the ranks and `slurm/hatteras/similarity-shards.sbatch` runs
  it on the cluster.
- The sweep is in `data/similarity/robokop-valid/comparison.json` and the scores by relation
  in `data/clean_models/robokop.json`.
