# Reading DistMult's vectors

*MRR, hidden edges and near-copies are defined in [the findings](../findings.md). This page
calls near-copies near-duplicates.*

We gave blind labellers 400 units taken from a trained DistMult and asked them to
say what each one responds to: 100 single positions of its vectors, 100 random
mixtures of positions, 100 directions found by a sparse autoencoder, and 100
directions of the same autoencoder before training. We scored every description
on nodes the labellers had not seen.

Descriptions of the autoencoder's directions explained 7% of a typical unit's
variation beyond what node type explains, against 2% before training. The
typical figure hides a wide spread: 27 of the 100 passed 15%, and the best
reached 77%. Descriptions of DistMult's own positions did no better than those
of random mixtures, 3% against 4%, and the ones that did best were all about
lipids.

So a person can say what about a quarter of the autoencoder's directions are, and
cannot say what DistMult's positions are. The descriptions are still loose. When
we put them into the model in place of the directions they describe, it did worse
than with those directions removed.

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

We drew 100 units of each of the four kinds at random, taking autoencoder
directions from those used by at least 500 nodes. They were shuffled, numbered
and split among 50 separate agent sessions (Opus 5.0), eight each. A labeller
got a dossier for each unit listing its 200 strongest nodes at each end with
their names, types and connections, and could test ideas against half of the
nodes. It wrote what the unit responds to in words, and the same claim as a rule
that can be computed for every node, or said that nothing explained it.
Labellers knew that some units were controls, but not which. This is the
procedure we used for GAT channels, in the
[labelling guide](../labelling-guide.md).

We labelled 40 units first, then 360 more, and looked at the scores after 40 and
after 120. We checked the transcripts of all 50 sessions: none had been sent any
of our conversation, and none of the last 45 opened another labeller's files.

We scored each rule on the other half of the nodes, in two ways. The first is how
much of the unit's variation the rule explains on top of node type, which every
label gets for free. The second takes the nodes the rule ranks highest and asks
what share are really among the unit's strongest 1%, at whichever end the rule
describes better; guessing would give 1%.

![Scores of the 400 blind labels](figures/distmult-vectors-labels.png)

Each dot is one unit and the line is the median. Pink marks a lipid unit, one where
most of the 200 strongest nodes at an end are lipid pathways or lipid chemicals.

**Autoencoder directions against the untrained autoencoder.** On the first measure
they scored 0.074 and 0.019. The 95% interval on the difference is 0.03 to 0.07,
and if one unit of each kind is picked at random the trained one scores higher
81% of the time. On the second they scored 24% and 12%, with an interval of 7 to
14 points. 27 trained directions passed 0.15 on the first measure and 4
untrained ones did. Leaving out the lipid units changes none of this.

**DistMult positions against rotated DistMult.** On the first measure they scored
0.030 and 0.041, and on the second 13% and 15%. Neither difference can be told
from zero. Seven of each passed 0.15. About half the positions are lipid units,
and so are all of the ten best described. Without the lipid units no position
passes 0.15.

Asked to guess, labellers called 99 of the 100 rotated directions real, and 97 of
the 100 positions. They were a little better at spotting the untrained
autoencoder, and called 23 of its 100 directions controls.

These are the ten best-described autoencoder directions.
[All 400 labels](distmult-vectors-labels.md) are listed in the labellers' own
words.

| What the labeller wrote, shortened | Explained beyond node type | Top picks in the strongest 1% |
|---|---|---|
| Well-connected sphingolipids, gangliosides above all | 0.77 | 100% |
| Compounds that act on the inhibitor-of-apoptosis proteins BIRC2, BIRC3 or XIAP | 0.74 | 79% |
| Triacylglycerol biosynthesis pathways, highest where the first chain is 22:0 | 0.63 | 41% |
| Human pathways in Reactome | 0.57 | 71% |
| Named glycerophospholipids, phosphatidylserines strongest | 0.52 | 39% |
| Processes, reactions and pathways with a recorded location | 0.50 | 28% |
| Biological processes that larger processes are built from | 0.49 | 70% |
| Molecular functions, transporters and channels strongest | 0.48 | 64% |
| Cardiolipin biosynthesis pathways, graded by their chains | 0.47 | 30% |
| Triacylglycerol species | 0.46 | 24% |

## Putting the labels into the model

If a description captured a direction, the model should run about as well with the
description in its place. We rewrote every node's vector with the autoencoder,
then swapped the amounts of the 100 labelled directions, all at once, for what
their labels' rules predict, and ranked the validation edges. The other 924
directions were left alone.

A rule gives every node a little of a direction that is really zero at most nodes.
So we also used each rule only to choose nodes: the direction was given, at its
average strength, to as many nodes as it is really on at, taking those the rule
ranks highest. For comparison we did the same with node type alone, and with
each label's predictions shuffled among nodes of the same type.

| What the 100 directions were replaced with | MRR, predicted amounts | MRR, choice of nodes only |
|---|---|---|
| The label | 0.183 | 0.186 |
| Node type alone | 0.188 | 0.180 |
| The label, shuffled within node type | 0.185 | 0.180 |

With the real directions the model scores 0.215. With the 100 set to one constant
it scores 0.196, and with them removed 0.193.

Every replacement is worse than having nothing there. Used as a choice of nodes,
the labels do a little better than node type or shuffled labels, so they carry
some of what the model uses. But what they get wrong costs more than what they
get right.

## Screening the units against groups of nodes from the graph

*Labelling covers 400 units. To say something about all of them we also ran a rough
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

We ran the same screen on the 256 channels of the final layer of two GATs trained
on the same edges, each at its best epoch by validation. One reads each node's
text. The other also learns a vector for each node. Their controls are random
mixtures of the same channels, and the same GAT before training.

| Units matching a group, of 256 | The model's own units | Rotated | Before training |
|---|---|---|---|
| DistMult | 7 | 13 | 0 |
| GAT on text | 89 | 78 | 62 |
| GAT on text and learned vectors | 133 | 110 | 61 |

GAT channels match groups far more often than DistMult positions do, but random
mixtures of the channels do nearly as well, and about 60 match before any
training. In the second GAT 208 of the 256 channels are lipid units. So in all
three models a single channel or position is about as good as a random mixture.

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
- Whether an autoencoder on a GAT's layer would find as much as it does here.
- Whether any of this holds for RotatE, for vectors of other sizes, or for the
  DistMult that also reads each node's text.

## Files

Results are in `data/distmult_vectors/clean/`, computed by the jobs in
`slurm/hatteras/distmult-vectors.sh`. Labels are in `data/labels/distmult_clean/` and
`distmult_clean2/`, with their keys and scores beside them in the `-key` folders. The code is
`cleangat.distmult_vectors`, `cleangat.sae` and `cleangat.node_concepts`, and
`python -m cleangat.distmult_vectors_page` draws the figures.
