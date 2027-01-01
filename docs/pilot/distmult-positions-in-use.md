# How DistMult uses its positions

*31 December 2026. A companion to [reading DistMult's vectors](distmult-vectors.md),
which describes the model and asks whether its positions can be described. This
page is about the model's arithmetic: whether it needs its particular positions,
how many it uses for a prediction, and whether another training run finds the
same ones. No labels are involved.*

DistMult scores an edge by multiplying the two nodes' numbers and the relation's
weight at each of 256 positions and adding up the products. "Rotated DistMult"
below means the same vectors described along 256 random directions at right
angles to each other, in place of the 256 positions.

## Does the model need its particular positions?

We mixed the positions of the node vectors with each other, left the relation
weights as they were, and scored the model again. If the positions were
interchangeable the score would not change. We mixed random pairs of positions,
then groups of four, and so on up to all 256, three times each.

![MRR as positions are mixed, and as only a few are kept](figures/distmult-vectors-basis.png)

Left: mixing all the positions took the MRR from 0.245 to 0.029; an untrained
DistMult scores 0.015. Mixing them only in random pairs took it to 0.117. So the
model needs the positions it was trained with.

Right: we then left the vectors alone and asked whether a query needs all 256. A
query is a node and a relation. We multiplied the node's 256 numbers by the
relation's 256 weights, kept the k largest products, ignored the rest, and
ranked the candidates. Keeping 32 gave 0.167 and keeping 128 gave 0.234, against
0.245 with all of them. Rotated DistMult gave 0.169 and 0.237. So no small set of
positions does most of the work for a query.

## How many positions does a prediction use?

For each of 40,000 queries we took the gap between the true answer's score and the
average wrong answer's score, and worked out how much of it came from each
position. We turned that into an effective number of positions: 1 if a single
position gives the whole gap, 256 if all give the same. We did the same along
the directions of rotated DistMult, and again for each of the 36 relations that have at least 60
queries, using the average gap over the relation's queries.

![Effective number of units per prediction and per relation](figures/distmult-vectors-concentration.png)

A typical prediction is spread over 72 positions, against 102 directions of rotated DistMult. A
typical relation is spread over 82, against 164. We also removed each position
from every node vector in turn and ranked again. The largest loss was 0.003,
and for 65 of the 256 the score went slightly up.

To see how relations use the positions we drew the weights of the 30 largest
relations. Each row is a relation and each column a position.

![How the 30 largest relations weight each position](figures/distmult-vectors-weights.png)

Nearly every relation has weight on nearly every position, and relations differ
mostly in which weights are positive and which negative. A positive weight
rewards two nodes for being on the same side of a position, and a negative one
for being on opposite sides. We checked how much the signs alone carry by
replacing every weight with its sign times the relation's average size. The MRR
was 0.220. With the sizes kept and every sign made positive it was 0.037.

## Does another training run find the same positions?

We took each pair of the three training runs and matched their positions one to
one, choosing the pairing that makes matched positions agree as closely as
possible over all 316,952 nodes. As a control we matched the first run's
positions with the second run rotated.

![Positions of two runs matched one to one](figures/distmult-vectors-seeds.png)

A typical position correlates 0.39 with its partner, against 0.29 after
rotation, and at most 2 of the 256 correlate above 0.7. The pairing was made
from node values only, so we could check it on the relation weights: those of
paired positions correlate 0.5, and of positions paired at random 0.02. All 256
positions of one run together predict 53% of the variation of a typical
position of another. So another training run finds about half of the same
content, and arranges it along different positions.

We did the same with autoencoder directions, training one autoencoder on each
run's vectors. About 280 of the 1,024 directions have a partner above 0.7 in
another run, against 1 for the untrained autoencoder. Training a second
autoencoder on the same vectors gives 439, so that is about as many as could be
expected.

## Does the model still score well with the autoencoder's vectors?

The other page describes a sparse autoencoder that rewrites each node's vector from
a few learned directions. We replaced every node's vector with that rewrite and ranked the
validation edges again. We compared this with keeping the same number of each
node's largest positions, or of its largest principal directions, and with the
untrained autoencoder. We trained each autoencoder twice: on every node, and on
one node from each near-duplicate family, because the large families would
otherwise dominate its training. We scored all edges, and separately the edges
with no lipid at either end.

![MRR with vectors rebuilt from a few units per node](figures/distmult-vectors-sae-scores.png)

On edges with no lipid, the original vectors score 0.226. Rewrites from 1,024
directions score 0.133 to 0.196 depending on how many are used per node, and
from 4,096 directions 0.198 to 0.211. The other ways of keeping as many numbers
per node do worse at every setting.

Over all edges the rewrites from 4,096 directions score slightly *above* the
original, 0.252 to 0.269 against 0.245. That holds on 20,000 test edges and in
the other two runs. Since they score lower away from the lipids, the gain is all
on lipid edges. We have not looked into why.

Training on one node per family gave about the same scores, and cut the
directions that are mostly about lipids from 127 to 55 of 1,024.

## An aside on a model with a higher score

An earlier DistMult was trained with a mistake that let it learn which edges were
held out, which nearly doubled its score after the same number of epochs (0.467
against 0.245). Its predictions were spread over as many positions, and about as
many of its autoencoder directions matched a group (428 against 410). So how
well a model scores says little about how much of it these measures pick up.

