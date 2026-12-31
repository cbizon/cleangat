# Can DistMult's vectors be read?

*Written 31 December 2026. Follows [why does DistMult win?](distmult.md). Terms
(MRR, overlap, near-duplicate) are defined in
[what we learned](../what-we-learned.md).*

## What this page is about

DistMult gives every node a list of 256 numbers and every relation a list of
256 weights. To score an edge it multiplies the two nodes' numbers and the
relation's weights position by position and adds up the 256 products. So
position 17 of one node only ever meets position 17 of the relation and of the
other node.

A GAT has no such rule. When we tried to read the GAT's 256 channels one at a
time, they were no easier to describe than random mixtures of channels.
DistMult looked like a better candidate, because the model itself treats each
position separately. This page asks whether its positions mean anything, and if
not, whether a sparse autoencoder can pull something readable out of the
vectors.

**The model was retrained for this page.** Every model trained before 31
December 2026 had a leak: when made-up false edges were drawn for training,
any that happened to be a held-out edge was thrown away, so held-out edges were
the one kind of missing edge the model was never told was false. All results
here are from a DistMult trained without the leak, unless marked "leaky".
Section 6 says what the leak had changed. The clean model scores 0.245 on
validation, where the leaky one scored 0.540.

## What we did, and what it can and cannot say

This project decides whether a unit is interpretable in one way. Labellers who do
not know what they are looking at describe the unit in words and as a rule, the
rule is scored on nodes they never saw, and the scores are compared with those
of control units labelled in the same way.

**That has not been done for the clean model.** It was done for 40 units of the
leaky one: ten autoencoder features, ten features of an untrained autoencoder,
ten positions and ten random directions. The typical label explained almost
nothing beyond node type for any of the four kinds, and no kind was clearly
better than its control. Four of the ten autoencoder features were described
well. So by the project's own method, whether DistMult's positions or
autoencoder features are interpretable is **open**.

What we did on the clean model needs no labels, and is of two kinds.

*Measurements of how the model uses its positions.* We mixed the positions of the
node vectors together and scored the model again; MRR fell from 0.245 to 0.029.
We divided each prediction's score over the 256 positions and counted how many
it is spread over; it is about 72. We trained DistMult twice more and paired up
the positions of the different runs; at most 2 of 256 have a close partner.
These do not depend on any idea of what a position should mean.

*A screen against node sets that we made ourselves.* A script went through the
training graph and wrote down 17,679 groups of nodes. 17,389 of them, 98%, are
"every node joined to node X by relation R", for each X and R with at least 100
such nodes. The rest are 19 node types, 172 "every subject (or object) of
relation R", 94 families of near-duplicates and 5 lipid groups. We then took
the strongest nodes of each unit and looked for the group that overlaps them
most. 7 of 256 positions overlap a group well, and 13 random directions do. Of
1,024 autoencoder features 410 do, and 21 of an untrained autoencoder's.

**The screen is not a test of interpretability**, for three reasons.

- It can only find what we put on the list. A unit that means something else
  counts as a failure.
- The list is almost entirely training edges, and DistMult was trained to
  reproduce training edges. A feature that overlaps "compounds that decrease
  EGFR" may show no more than that the model learned its training data.
- Nobody read the units. "Overlaps a group" is not the same as "a person can say
  what this is and be right about new nodes".

What it does support is narrower: the autoencoder's directions line up with
single-edge groups far more than its random start does, and DistMult's positions
do not line up with them any more than random directions do. That makes the
autoencoder features worth labelling. It does not replace labelling them.

## Two choices that affect every measurement

- **The scale of a position is arbitrary.** Doubling position 17 in every node and
  dividing it by four in every relation changes no score. We removed that
  freedom by scaling every position to the same average size over nodes and
  moving the difference into the relation weights. Flipping the sign of a
  position in every node changes no score either, so we treat its two ends
  alike.
- **The control is a random set of axes.** The same score can be divided over any
  256 perpendicular directions in place of the 256 positions, without
  changing a single prediction. If the positions are special, they should
  look different from randomly chosen directions.

Scores are on 20,000 validation edges, ranked from both ends against the usual
999 candidates. The model is the best of 50 epochs by validation, epoch 6, at a
learning rate of 0.001, which was better than 0.01.

## 1. Does the model depend on its positions?

**What we did.** We mixed the positions of the node vectors together and left the
relation weights as they were. If the positions did not matter, this would do
nothing. We mixed them two at a time, four at a time, and so on up to all 256,
three times each with different random mixtures. This is the closest match to
the rotation test we ran on the GAT.

Separately, with nothing mixed, we ranked candidates using only part of each
query. A query is a node and a relation; we kept its largest 1, 2, 4 and so on
of the 256 products of node value and relation weight, and ignored the rest.

![MRR as positions are mixed, and as only a few are kept](figures/distmult-vectors-basis.png)

**What came out.** Mixing all the positions takes the score from 0.245 to 0.029,
close to the 0.015 of an untrained model. Mixing them only in random pairs
already halves it, to 0.117. The GAT lost 12 to 22% of a layer's worth in the
same kind of test. So DistMult depends on its positions almost completely.

It does not depend on a few of them. Keeping a query's 32 largest entries gives
0.167, and it takes 128 to get back to 0.234. Random directions do just as well
at every size, so the information is not concentrated in the positions.

## 2. How many positions does a prediction use?

**What we did.** For each query we took the gap between the true answer's score
and the average wrong answer's, and divided it over the 256 positions. We then
counted how many positions the gap is effectively spread over: 1 if one
position accounts for all of it, 256 if all contribute equally. We did the same
for each relation, averaging over its queries, for the 36 relations with at
least 60 queries.

![Effective number of units per prediction and per relation](figures/distmult-vectors-concentration.png)

**What came out.** A typical prediction is spread over 72 positions, against 102
random directions. A typical relation is spread over 82, against 164. So the
positions are used more selectively than random directions, but nowhere near
one at a time. Taking away any single position costs at most 0.003, and for
about a quarter of them the score goes slightly up.

**How relations use the positions.** We plotted the weights of the 30 largest
relations.

![How the 30 largest relations weight each position](figures/distmult-vectors-weights.png)

Each row is a relation and each column a position. Nearly every relation puts
weight on nearly every position, and relations differ mainly in which weights
are positive and which negative. A positive weight rewards two nodes for being
on the same side of that position, a negative one for being on opposite sides.

To test that reading we replaced every weight by its sign times the relation's
average size, and scored again. That gives 0.220 of the original 0.245. Keeping
the sizes and dropping the signs gives 0.037. So most of what a relation has
learned is a pattern of 256 pluses and minuses.

## 3. Do single positions overlap the groups on our list?

**What we did.** We used the list of 17,679 node groups described at the top. We
made it for this page; it is not part of the graph or of the project's earlier
method. "Matches a named set" below means "overlaps a group on our list".

For each position we took its strongest nodes at each end, in lists of 50 to
50,000, and measured how well each list agrees with each set. The measure is
Cohen's kappa, which is 0 when two sets overlap only as much as chance would
give and 1 when they are identical. We kept the best agreement and count a
position as matching if it is above 0.5. Vectors were first scaled to the same
length, because otherwise the strongest nodes are mostly highly connected ones.

Large families of near-identical nodes can make a unit look readable just by
being large, so we repeated everything with one node kept from each family.
Counts below are from that version.

We ran the same procedure on random directions, on an untrained DistMult, on
the positions with nodes shuffled among others of their type, and on the last
layer of both GATs. The GATs are the earlier, leaky ones; clean ones were still
training.

![Best-matching node set for every unit, DistMult and both GATs](figures/distmult-vectors-concepts.png)

**What came out.** Seven of 256 positions match a named set, and 13 random
directions do. Shuffling the nodes among others of their type also leaves 7, so
those few matches are no more than node type would give. The untrained model
has none, and section 5 shows that directions which do overlap our groups exist
in the trained vectors. They are not lined up with the positions.

The GAT's channels match named sets far more often: 213 of 256 in the plain
model and 80 in the residual one. But random mixtures of its channels do nearly
as well (190 and 59), and so do channels of an untrained GAT (141 and 62). In
both kinds of model, then, the model's own units overlap our groups about as
often as random mixtures of them do.

**How many of the important positions are just the lipid families?** We ranked
positions by the score lost when each is removed, and looked at the 200
strongest nodes at each end.

![MRR lost without each position, and the lipid share of its strongest nodes](figures/distmult-vectors-positions.png)

Of the 16 most important positions, 2 have an end made up mostly of lipids, and
none has an end that is mostly one near-duplicate family. Over all 256 the
numbers are 121 and 39. Random directions give 80 for lipids. So lipids are at
the extreme of nearly half the positions, but mostly the ones that matter least
to the score.

[A separate page](distmult-vectors-positions.md) lists all 256 positions with the
relations that weight them most, their strongest nodes, their best match and
the score lost without them.

## 4. Does training again give the same positions?

**What we did.** We trained DistMult twice more from different random starts, with
everything else the same (0.246 and 0.243 against 0.245). For each pair of
runs we matched positions one to one, so that matched positions have values
that agree as closely as possible over all nodes. As a control we did the same
matching against random directions of the second run.

![Positions of two runs matched one to one](figures/distmult-vectors-seeds.png)

**What came out.** The typical position correlates 0.39 with its partner, against
0.29 for random directions. At most 2 of 256 correlate above 0.7. So positions
come back faintly but not recognisably.

The faint match is real. Partners were chosen from node values alone, yet their
relation weights also agree, with a typical correlation of 0.5, where
positions paired at random give 0.02.

All 256 positions of one run together predict about half (0.53) of the variation
in a typical position of another. So two runs share about half of their
content, and the other half is particular to the run.

## 5. A sparse autoencoder

**What we did.** We trained an autoencoder to rewrite each node's vector as a
constant plus a few learned directions, each with a positive amount. We call the
directions features. We tried 1,024 and 4,096 features, using at most 8, 16, 32
or 64 per node. Because near-duplicate nodes would dominate the training, we
trained each version twice: on every node, and on one node per family.

As a control we ran the same autoencoder with its features left at their random
starting directions. We measured the features exactly as we measured the
positions.

### Does the model still work with the rewritten vectors?

![MRR with vectors rebuilt from a few units per node](figures/distmult-vectors-sae-scores.png)

Top row: every validation edge. Bottom row: only edges with no lipid at either end.

Mostly, yes. Over every edge, vectors rewritten with 1,024 features and 32 per
node score 0.215 against 0.245. With 4,096 features they score slightly *higher*
than the original vectors at every setting, 0.252 to 0.269.

Because a rewrite beating the original was a surprise, we checked it further. It
holds on 20,000 test edges, which were used for nothing else here: 0.252 to
0.272 against 0.246. It holds in the two other training runs. But it does not
hold away from the lipids. On validation edges with no lipid at either end, the
4,096-feature rewrites score 0.198 to 0.211 against 0.226, and the 1,024-feature ones
0.133 to 0.196. So the gain comes entirely from the lipid edges, and everywhere
else rewriting loses some of the score. We did not look into why lipid edges
gain. One guess is that the rewrite makes near-identical lipids more alike,
which is what predicting their edges needs.

Even away from the lipids, the autoencoder keeps far more of the score than
keeping the same number of each node's largest positions or largest principal
directions, as the figure shows.

### Do the features overlap the groups on our list, and do they come back?

![Autoencoder features: best node set, sets found, and agreement between runs](figures/distmult-vectors-sae-units.png)

With 1,024 features and 32 per node, 410 match a named set, against 21 for the
untrained autoencoder. They match 317 different sets, and 332 of the 410 are
not about lipids. The commonest kind is compounds that act on one target: DRD2,
BCL2L1, GABRA3. Others are a chemical class, such as organic amino compounds,
or the pathways that contain one particular fatty-acid chain.

With 4,096 features, 761 match, and the other 3,335 mostly do not. The typical
feature is then no better than in the untrained control. So a larger
autoencoder finds more features that overlap a group, among many more that do not.

Training on one node per family found slightly fewer matching features (379
against 410) and cut the features devoted to lipids from 127 to 55. The scores
are about the same.

We also matched features between DistMult runs, as in section 4. About 280 of the
1,024 have a partner above 0.7 in another run, against 1 for the untrained
autoencoder. Training the autoencoder again on the *same* vectors gives 439, so
that is about the most one could expect. Of the 410 features that match a named
set, 152 come back in both other runs.

### Forty labels written blind

*These labels describe the leaky model. They were under way when the leak was
found and were not repeated.*

**What we did.** The brief for this work asked for a small labelling sample if the
features looked clearly better than their control. We drew ten units of each of
four kinds: features of a 1,024-feature autoencoder, features of the untrained
one, positions, and random directions. Five separate agent sessions (Opus 5.0)
each described eight units in words and as a testable rule, without knowing
which were controls. We scored the rules on nodes the labellers had not seen.

| Kind of unit | Extra variation explained beyond node type, typical unit | Units where it is above 0.15 |
|---|---|---|
| Autoencoder feature | 0.02 | 4 of 10 |
| Untrained autoencoder | 0.01 | 0 of 10 |
| Position | 0.03 | 1 of 10 |
| Random direction | 0.03 | 0 of 10 |

**What came out.** Four of the ten features could be described well, for example
"Reactome reactions that take place in the Golgi apparatus" (0.50) and
"sulfonamide compounds" (0.40). The typical feature could not. That fits the
count above, where fewer than half match a named set. With ten of each kind, no
difference between kinds is statistically clear. Labellers could not tell
features from controls: they called 7 of 10 untrained features and all 10
random directions real. One labeller saw the verdicts, but not the text, for
five units in other batches.

## 6. What the leak had changed

**What we did.** We ran the main measurements on the leaky DistMult the earlier
pages used. It had trained for 48 epochs and the clean one for 6, so a
difference could come from the leak or from the longer training. To tell them
apart we also trained a leaky model for 6 epochs.

![The clean model, a leaky one trained as long, and the leaky one trained for 48 epochs](figures/distmult-vectors-leak.png)

**What came out.** At the same 6 epochs the leak nearly doubles the score, from
0.245 to 0.467. It hardly changes the vectors by the other measures: a
prediction is spread over 72 positions in both, and about as many autoencoder
features match a named set (410 and 428). In all three models the positions
overlap groups on our list no more than random directions do.

Two things did change.

- **How much score survives rewriting.** Over every edge, vectors rebuilt from 1,024 features, 32
  per node, keep 88% of the clean model's score, 74% of the 6-epoch leaky
  model's and 58% of the 48-epoch one's. So more of the leaky models' score sits
  in detail the autoencoder drops. From the leaky model we would have
  concluded that the features hold little more than half of what the model uses.
  For the clean one it is most of it.
- **How alike two training runs are.** One leaky run predicts 31% of a typical
  position of another; for clean runs it is 53%. We had no second 6-epoch leaky
  run, so this could be the leak or the longer training.

## What we still do not know

- Whether the clean model's autoencoder features are interpretable by the project's
  method. They have not been labelled.
- Whether the features say anything the graph does not already say directly.
  Almost every match is a set of nodes sharing one edge.
- What the unmatched features are. They could be combinations of sets we did not
  try, or nothing.
- Why rewriting the vectors helps on lipid edges and hurts elsewhere.
- Whether an autoencoder on a GAT layer would do as well. We compared with the
  GAT's channels only, and those GATs had the leak.
- Whether any of this holds for RotatE, for other vector sizes, or for the version
  of DistMult that also reads the node's text.

The cut-offs of 0.5 for a match and 0.7 for a partner are our choices. Each match
is the best of thousands of candidates, chosen and measured on the same nodes.
The controls went through the same selection.

## Where the numbers come from

- Results are in `data/distmult_vectors/`: `clean/`, `leaky/`, `leaky_short/` and
  `gat/`. They were computed on Hatteras by the jobs in
  `slurm/hatteras/distmult-vectors.sh`.
- Labels are in `data/labels/distmult/`, and their key and scores in
  `data/labels/distmult-key/`.
- The figures are drawn by `python -m cleangat.distmult_vectors_page`. The
  measurements are in `cleangat.distmult_vectors`, `cleangat.node_concepts` and
  `cleangat.sae`.
