# Reading a GAT's last layer

*MRR, hidden edges and near-copies are defined in [the findings](../findings.md). This page
repeats [the study of DistMult's vectors](distmult-vectors.md) on a GAT, step for step.*

We gave blind labellers 400 units taken from the last layer of a trained GAT and asked
them to say what each one responds to: 100 single channels, 100 random mixtures of
channels, 100 directions found by a sparse autoencoder, and 100 directions of the same
autoencoder before training. We scored every description on nodes the labellers had not
seen.

Descriptions of the GAT's channels did no better than descriptions of random mixtures of
them: 7% of a typical unit's variation beyond what node type explains, against 6%.

Descriptions of the autoencoder's directions explained 9% of a typical one, against 6%
before training, and that difference cannot be told from zero. What training the
autoencoder adds is at the top. 13 of its 100 directions were explained beyond 45%, and
the best reached 94%. One of the untrained autoencoder's was.

So a GAT's channels are no easier to describe than random mixtures of them, as with
DistMult's positions. An autoencoder does find some directions that can be described
precisely, but the typical direction is described little better than a random one, and
the gap to its control is smaller here than it was for DistMult.

## The model and the units

The GAT is the one the findings report for ROBOKOP. It learns a vector of 256 numbers for
each node, rebuilds it from the node's neighbours three times, and scores an edge as
DistMult does, by multiplying the two nodes' final vectors and the relation's weights
position by position. It reads no node text. We used its best epoch by validation, the
second, which scores 0.27.

Each of the three layers adds its output to a running sum, and the sum after the third is
what the scorer reads. A unit here is taken from the third layer's output: 256 channels,
each with one number per node. Without that layer the model scores 0.20.

The four kinds of unit are the ones we used for DistMult.

- **GAT channels**: the 256 channels themselves.
- **Rotated GAT**: random mixtures of the channels. They are the control for the channels.
- **Autoencoder directions**: directions learned by a sparse autoencoder trained on the
  layer.
- **Untrained autoencoder**: the same autoencoder left at its random start, applied to the
  same layer. It is the control for the autoencoder's directions.

We scaled the layer as we scaled DistMult's vectors: every channel to the same average
size over nodes, then every node's 256 numbers to length 1.

## The autoencoder

The autoencoder has the settings we chose for DistMult: 1,024 directions, at most 32 used
per node, trained on every node. It rebuilds 96% of the layer's variation over nodes,
against 86% for DistMult's vectors. Keeping each node's 32 largest principal directions
rebuilds 93%. The untrained autoencoder rebuilds 22%.

The layer is easier to rebuild than DistMult's vectors because it varies in fewer
independent ways. That may also be why its controls do well below: a random direction
through a layer with few independent directions is not far from a real one.

## Labelling the units

We drew 100 units of each kind at random, taking autoencoder directions from those used
by at least 500 nodes. They were shuffled, numbered and split into 50 batches of eight.
Each batch went to an agent (Opus 5.0, the model that labelled DistMult) that had seen no
other batch. The labelling guide, the dossiers, the tools and the label files were the
ones used for DistMult. We labelled 120 units first, 30 of each kind, looked at the
scores, and then labelled the other 280.

Three things differed from the DistMult study.

- **The brief.** DistMult's labellers were told the model has no layers. These were told
  that it passes its vectors through three layers, so a unit can depend on nodes up to
  three steps away.
- **Sessions.** The first ten batches each had a new session. The app would not start
  more, so the other forty were labelled in those sessions again, each with its
  conversation cleared first. A cleared session keeps its model and nothing else.
- **Channel offsets.** A GAT channel's average over nodes is far from zero, which a
  DistMult position's is not. We scaled without centring, as before, and the
  autoencoder's constant takes up the offset.

We checked the transcripts of all 50 batches. Every one ran on Opus 5.0. None had been
sent any of our conversation, and none opened the key or another batch's files. No
labeller was stopped and no unit was left unlabelled.

![Scores of the 400 blind labels](figures/gat-units-labels.png)

Each dot is one unit and the line is the median. Pink marks a lipid unit, one where most
of the 200 strongest nodes at an end are lipid pathways or lipid chemicals. The two
panels are drawn to the same scale as [DistMult's](figures/distmult-vectors-labels.png).

The first measure is how much of the unit's variation the label's rule explains on top of
node type. The second takes the nodes the rule ranks highest and asks what share are
really among the unit's strongest 1%; guessing would give 1%.

**GAT channels against rotated GAT.** On the first measure they scored 0.066 and 0.062,
and on the second 20% and 18%. Neither difference can be told from zero: the 95%
intervals are −0.03 to 0.03 and −2 to 4 points. 15 channels passed 0.15 on the first
measure and 17 mixtures did. About 30 of each are lipid units, and leaving them out
changes nothing.

**Autoencoder directions against the untrained autoencoder.** On the first measure they
scored 0.086 and 0.058. The 95% interval on the difference is −0.02 to 0.07, and if one
unit of each kind is picked at random the trained one scores higher 59% of the time. On
the second they scored 24% and 18%, with an interval of 2 to 14 points. 30 trained
directions passed 0.15 on the first measure and 24 untrained ones did. Without the lipid
units it is 27 of 94 against 14 of 84.

The trained directions differ most at the top. 13 passed 0.45 and one untrained direction
did.

| Median over 100 units | DistMult: explained | DistMult: top picks | GAT: explained | GAT: top picks |
|---|---|---|---|---|
| Autoencoder directions | 0.074 | 24% | 0.086 | 24% |
| Untrained autoencoder | 0.019 | 12% | 0.058 | 18% |
| The model's own positions or channels | 0.030 | 13% | 0.066 | 20% |
| Random mixtures of them | 0.041 | 15% | 0.062 | 18% |

*Explained is the first measure and top picks the second. Each row is one kind of unit,
labelled by the same model with the same guide in both studies.*

The trained autoencoder's directions are described about as well in the GAT as in
DistMult. Everything else is described better in the GAT, the controls included, and
that is what closes the gap.

Asked to guess, labellers called 99 of the 100 channels real and 94 of the 100 mixtures.
They called 89 of the trained autoencoder's directions real and 81 of the untrained
one's.

These are the ten best-described autoencoder directions. [All 400 labels](gat-units-labels.md)
are listed in the labellers' own words.

| What the labeller wrote, shortened | Explained beyond node type | Top picks in the strongest 1% |
|---|---|---|
| Well-connected phosphatidylcholine and phosphatidylethanolamine species | 0.94 | 96% |
| Compounds that bind somatostatin receptors, graded by how many subtypes | 0.79 | 98% |
| Triacylglycerol and other glycerolipid species | 0.75 | 25% |
| The olfactory receptor gene family | 0.73 | 87% |
| Small molecules classified in ChEBI, topped by two compound libraries | 0.64 | 45% |
| Compounds linked to GABA-A receptor subunit genes | 0.64 | 69% |
| Phosphatidic acids, other per-species lipids and acyl-CoAs | 0.60 | 13% |
| Phosphatidylcholine species | 0.55 | 47% |
| ChEBI compounds, graded by their number of chemical-class parents | 0.51 | 2% |
| Triacylglycerol biosynthesis pathways and the molecules around them | 0.51 | 24% |

Five of the ten are series of lipid species. Only two of those count as lipid units by
the rule above, which is narrower than a reader would be. The other kind that recurs is
compounds that act on one family of targets, as in DistMult. The best-described channel
reached 0.34, and six of the ten best-described channels are lipid units.

## Putting the labels into the model

We rewrote the layer at every node with the autoencoder, then swapped the amounts of the
100 labelled directions, all at once, for what their labels' rules predict, and ranked
the validation edges. The other 924 directions were left alone. As for DistMult, we also
used each rule only to choose which nodes a direction is on at, and did the same with
node type alone and with each label's predictions shuffled among nodes of the same type.

| What the 100 directions were replaced with | MRR, predicted amounts | MRR, choice of nodes only |
|---|---|---|
| The label | 0.259 | 0.254 |
| Node type alone | 0.255 | 0.253 |
| The label, shuffled within node type | 0.253 | 0.252 |

With the real directions the model scores 0.267. With the 100 set to one constant it
scores 0.258, and with them removed 0.255.

The 100 directions are worth 0.012 between them, so this test has little room. Within
it, the labels' predicted amounts score the same as a constant and a little above
removing the directions, node type or shuffled labels. Used as a choice of nodes they do
no better than removal. For DistMult every replacement was worse than removal; here none
is clearly better or worse. Differences this small are within what one run can show.

## What we do not know

- Why the untrained autoencoder's directions are described so much better here than in
  DistMult. The layer's few independent directions are our guess; we did not test it.
- Whether a different labeller would separate the kinds more. Labels and scores are from
  one model.
- Whether this holds for the first two layers, for the GAT that reads node text, or for
  the final vectors the scorer reads in place of the third layer's output.
- Whether the autoencoder's settings, chosen for DistMult, are the best for this layer.

## Files

The layer and autoencoders are in `data/gat_units/`, made on Hatteras in
`~/cleangat/gat-labels`. Labels are in `data/labels/study2/`, and the key, scores, the
summary and each batch's labelling model are beside them in `data/labels/study2-key/`.
The pass has a neutral name because labellers can see it. The code is
`cleangat.gat_units`, with `cleangat.sae --layer` for the autoencoder, and
`python -m cleangat.gat_units figure` draws the figure and the page of labels.
