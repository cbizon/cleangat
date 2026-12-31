# Reading DistMult's vectors

*31 December 2026. MRR, near-duplicate and the training setup are defined in
[what we learned](../what-we-learned.md).*

We gave blind labellers 40 units taken from a trained DistMult and asked them to say
what each one responds to. Ten were single positions of its vectors, ten were
random mixtures of positions, ten were directions found by a sparse autoencoder,
and ten were directions of the same autoencoder before training. We then scored
every description on nodes the labellers had not seen.

Descriptions of the autoencoder's directions explained more than those of the
untrained autoencoder: 8% of a typical unit's variation beyond what node type
explains, against 1%. Descriptions of single positions did no better than those
of random mixtures: 2% against 3%. So a person can say something true about
many of the autoencoder's directions, and DistMult's own positions are not
special in that way, even though the model depends on them completely.

## The model and the units

We trained DistMult on ROBOKOP three times from different random starts, with 256
numbers per node and per relation, for 50 epochs each, and kept the epoch with
the best validation score. That was epoch 6, 6 and 5, with validation MRRs of
0.245, 0.246 and 0.243 on 20,000 edges. After that the score falls steadily.
Everything below is measured on the first run, and the other two are used to
see what comes back.

To score an edge, DistMult multiplies the two nodes' numbers and the relation's
weights position by position and adds up the 256 products. Position 17 of one
node only ever meets position 17 of the relation and of the other node. A GAT
has no such rule, so we expected DistMult's positions to be better candidates
for meaning something one at a time than a GAT's channels had been.

We looked at four kinds of unit. A unit is anything that gives one number per
node.

- **DistMult positions**: the 256 positions themselves.
- **Rotated DistMult**: random mixtures of the positions, 256 of them at right
  angles to each other. They hold the same information as the positions and are
  the control for them: if the positions are special, they should be easier to
  describe than these.
- **Autoencoder directions**: directions learned by a sparse autoencoder,
  described in the next section.
- **Untrained autoencoder**: the same autoencoder left at its random start,
  applied to the same trained vectors. It is the control for the autoencoder's
  directions.

Two things about the vectors are arbitrary, and we fixed them first. Doubling a
position in every node and dividing it by four in every relation changes no
score, so we scaled every position to the same average size over nodes.
Flipping a position's sign in every node changes no score either, so we treat
its two ends alike.

## The autoencoder

A sparse autoencoder rewrites each node's vector as a constant plus a few
directions, each with a positive amount, taken from a larger set of directions
that it learns. We trained it on the 316,952 node vectors to make the rewritten
vectors as close to the originals as possible. We tried sets of 1,024 and 4,096
directions with at most k = 8, 16, 32 or 64 used per node, and trained each once
on every node and once on one node from each near-duplicate family.

Its loss is the part of the vectors' variation over nodes that the rewrite misses.
The figure shows the rest, the part it gets right. For comparison we kept each
node's k largest DistMult positions, or its k largest principal directions, and
measured the same thing.

![Share of the vectors' variation each autoencoder rebuilds](figures/distmult-vectors-sae-loss.png)

With 1,024 directions and 32 per node the autoencoder rebuilds 86% of the
variation. The 32 largest principal directions of each node rebuild 75%, and its
32 largest positions 37%. Training on one node per family rebuilds slightly less.
Everything below uses 1,024 directions, 32 per node, trained on every node.

## Labelling the units

We drew ten units of each of the four kinds at random. Autoencoder directions were
drawn from those used by at least 500 nodes. The 40 were shuffled, numbered and
split among five separate agent sessions (Opus 5.0), eight each. A labeller got
a dossier for each unit listing its 200 strongest nodes at each end with their
names, types and connections, and could test ideas against half of the nodes. It
wrote what the unit responds to in words, and the same claim as a rule that can
be computed for every node, or said that nothing explained it. Labellers knew
that some units were controls, but not which. This is the procedure we used for
GAT channels, in the [labelling guide](../labelling-guide.md).

We scored each rule on the other half of the nodes, in two ways. The first is how
much of the unit's variation the rule explains on top of node type, which every
label gets for free. The second takes the nodes the rule ranks highest and asks
what share are really among the unit's strongest 1%, at whichever end the rule
describes better; guessing would give 1%.

![Scores of the 40 blind labels](figures/distmult-vectors-labels.png)

Each dot is one unit and the line is the median. On the first measure the
autoencoder's directions scored 0.083 and the untrained autoencoder's 0.009. If
one unit of each kind is picked at random, the trained one scores higher 93% of
the time, and the difference in medians has a 95% interval of 0.05 to 0.18. On
the second measure they scored 27% and 14%, with an interval on the difference
of 1 to 28 points.

DistMult positions scored 0.020 and rotated DistMult 0.031 on the first measure, and 11%
and 13% on the second. Neither difference can be told from zero.
The one position near 100% on the second measure has a rule that names only the
proteasome genes, about 2% of that position's strongest nodes; a rule is judged
only on the nodes it names.

The labellers could not tell controls from the rest. Asked to guess, they called 18
of the 20 controls real.

[All 40 labels](distmult-vectors-labels.md) are listed in the labellers' own words,
including those of the ten positions. These are the ten autoencoder directions,
shortened.

| What the labeller wrote | Explained beyond node type | Top picks in the strongest 1% |
|---|---|---|
| Screening compounds that act on serotonin, dopamine, adrenergic, muscarinic or histamine receptors | 0.33 | 35% |
| Oxidoreductase activities, and the drug-metabolism pathways that run on them | 0.26 | 67% |
| Phenotypes and diseases that name the body part they affect | 0.15 | 32% |
| Reactome reactions assigned to a cell compartment | 0.12 | 42% |
| Compounds that act on dopamine receptors, less so on opioid and sigma receptors | 0.08 | 18% |
| A series of near-identical sulfonamide screening compounds | 0.08 | 21% |
| Multi-subunit protein complexes and chromosome structures | 0.08 | 41% |
| Fatty-acid metabolites and their derivatives | 0.08 | 18% |
| Patent and screening compounds known only for decreasing a gene's activity | 0.06 | 12% |
| Genes and diseases with many phenotype annotations | 0.01 | 10% |

The labels are true but partial. Even the best explains a third of its unit, and the
typical one 8%. The comparison rests on ten units of each kind from one
autoencoder, so it says that the difference is there and not how large it is
across all 1,024 directions.

## Screening the units against groups of nodes from the graph

*Labelling covers 40 units. To say something about all of them we also ran a rough
screen. We made its list of groups ourselves, and it can only find what we put on
it, so it does not test meaning.*

A script went through the training edges and wrote down 17,679 groups of at least
100 nodes. 17,389 of them are "every node joined to node X by relation R". The
others are 19 node types, 172 "every subject (or object) of relation R", 94
families of near-duplicate nodes and 5 lipid groups.

For each unit we took its strongest nodes, in lists of 50 up to 50,000, and measured
how well each list agrees with each group, on a scale where 0 is chance and 1
is the same set of nodes (Cohen's kappa). We kept the best agreement and
counted a unit as matching if it was above 0.5. Vectors were first scaled to
equal length, because otherwise the strongest nodes are mostly the best
connected ones. We used one node from each near-duplicate family. Besides the
four kinds of unit we ran it on an untrained DistMult, and on the positions with
nodes shuffled among others of the same type.

![Best-matching group for every unit](figures/distmult-vectors-concepts.png)

7 of 256 DistMult positions matched a group, 13 directions of rotated DistMult did,
and 7 positions did after shuffling. In an untrained DistMult none did.

![Autoencoder directions: best group, groups found, and agreement between runs](figures/distmult-vectors-sae-units.png)

410 of the 1,024 autoencoder directions matched a group, against 21 of the
untrained autoencoder's. They matched 317 different groups, and 332 of the 410
are not about lipids. Many are compounds that act on one target, such as DRD2 or
BCL2L1. With 4,096 directions 761 matched, against 75.

Nearly every match is a group of nodes that share one training edge, and DistMult
was trained to reproduce training edges. So a match may show only that the
model learned its training data.

We also used these lists to ask how much of the vectors is taken up by the large
lipid families. 121 of the 256 positions have an end where most of the 200
strongest nodes are lipids, against 80 in rotated DistMult. Among the 16
positions whose removal costs the most, 2 do.

![MRR lost without each position, and the lipid share of its strongest nodes](figures/distmult-vectors-positions.png)

[A separate page](distmult-vectors-positions.md) lists every position with the
relations that weight it most, its strongest nodes, its best group and the score
lost without it. [Another](distmult-positions-in-use.md) covers how the model uses
its positions: whether it needs them, how many a prediction rests on, and
whether another training run finds the same ones.

## What we do not know

- What the autoencoder directions that match no group are.
- How the units of a GAT compare. The same screen will be run on the final layer of
  the GATs when they finish training.
- Whether any of this holds for RotatE, for vectors of other sizes, or for the
  DistMult that also reads each node's text.

## Files

Results are in `data/distmult_vectors/clean/`, computed by the jobs in
`slurm/hatteras/distmult-vectors.sh`. Labels are in `data/labels/distmult_clean/`,
with their key and scores beside it in `distmult_clean-key/`. The code is
`cleangat.distmult_vectors`, `cleangat.sae` and `cleangat.node_concepts`, and
`python -m cleangat.distmult_vectors_page` draws the figures.
