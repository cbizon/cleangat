# Can DistMult's vectors be read?

*Written 31 December 2026. Follows [why does DistMult win?](distmult.md). Terms
(overlap, twin, near-duplicate, MRR) are defined in
[what we learned](../what-we-learned.md). Every measure here is label-free
unless it says otherwise. Figures are drawn by
`python -m cleangat.distmult_vectors_page` from the files that
`cleangat.distmult_vectors_run` wrote.*

## The answer

**Are DistMult's positions or autoencoder features more readable than the GAT's
channels were, once compared with their controls?**

- **Positions: no.** They match nameable sets of nodes no better than a random
  mixture of positions does (5 of 256 against 8 of 256). That is the GAT's
  result again.
- **Autoencoder features: yes, by the label-free measure.** 472 of 1,024
  features match a nameable set, against 20 of 1,024 for the same autoencoder
  left untrained. Most are plain: "compounds that decrease EGFR's activity".
- **But the readable part is not the whole model.** With the vectors rebuilt
  from those features, MRR falls from 0.540 to 0.313.

What sits behind the first answer is not what sat behind the GAT's:

- **DistMult depends on its positions completely.** Rotate the node vectors and
  it scores 0.02, which is chance. The same test cost the GAT 12 to 22% of a
  layer's worth.
- **It does not use them one at a time.** A prediction rests on about 84 of the
  256, and no single one is worth more than 0.005 MRR.
- **A relation is mostly a pattern of plus and minus signs over nearly all the
  positions.** Keep only the signs of the relation weights and MRR is SIGNS;
  keep only their sizes and it is SIZES.

So having to use its own axes did not make the axes mean anything singly.

SEEDSUMMARY

## What a position is, and what was held fixed

- A score is `sum over i of s[i] * r[i] * o[i]`. Position i of one node meets
  only position i of the relation and of the other node.
- **The scale of a position is arbitrary.** Double it in every node, divide it by
  four in every relation, and no score changes. So every position was scaled to
  a root mean square of 1 over nodes, and the rest moved into the relation
  weights. It hardly matters here: as trained, the sizes already lie between
  0.14 and 0.19.
- **The sign of a position is arbitrary too**, so its two ends are treated alike.
  The sign of a *relation's* weight is not arbitrary: plus rewards two nodes for
  being on the same side, minus for being on opposite sides.
- **A fair control for concentration.** The same score can be split exactly over
  any set of 256 perpendicular axes, by splitting the query node's vector over
  them. So "how many units does this prediction rest on" can be asked of the
  positions, of random axes and of principal directions *without changing one
  prediction*.
- The model is the run every page reports: 256 positions, best epoch 48.
  Scores are on 20,000 sampled validation edges, both ends, against the usual
  999 candidates: 0.540 as trained (0.543 on all of them).

## 1. The axes matter completely, but not singly

**What was done.**

- *Left:* node vectors were rotated and relation weights left alone. Positions
  were mixed only within groups of 2, 4, and so on up to all 256. Groups were
  drawn at random, or made of positions the relations weight alike. Three
  draws each.
- *Right:* nothing rotated. Each query kept only its k largest entries (its node
  vector times the relation's weights), and candidates were ranked on those.
  The same was done along random axes and principal directions.

![MRR as positions are mixed, and as only a few are kept](figures/distmult-vectors-basis.png)

**What came out.**

- **Mixing all positions leaves 0.02**; an untrained DistMult scores 0.015.
- **Mixing them two at a time already costs more than half**: 0.21.
- **Mixing positions that relations weight alike costs less**: 0.35 in pairs. So
  part of the basis is loosely fixed, but only part.
- **The scores do not come from a few positions.** It takes 64 of a query's
  largest to reach 0.43 and 128 to reach 0.51. Random axes need nearly as many
  (0.40 and 0.50), and with 16 or fewer the positions are no better than random
  axes. Principal directions do best at small k.
- Shuffling which node has which vector gives 0.015, and 0.016 if shuffled within
  node type. So the score is not just node type.

## 2. How many positions does a prediction, or a relation, use?

**What was done.** For each query, the margin (the true answer's score minus the
average wrong answer's) was split over positions. The *effective number* counts
how many equal contributions the split is worth: 1 if one position does it
all, 256 if all do the same. A relation's is the same for its average margin,
for relations with at least 60 queries.

![Effective number of units per prediction and per relation](figures/distmult-vectors-concentration.png)

**What came out.**

- **A prediction rests on about 84 positions.** Random axes need 101, untrained
  vectors 108. The model is a little more concentrated than chance, no more.
- **A relation rests on about 103**, against 175 for random axes. This is the one
  place where positions clearly differ from random axes. It is still two fifths
  of the vector.
- **The same test as on the GAT gives the same picture.** Taking units out one at
  a time and grouping the loss by relation, a relation's sensitivity is spread
  over 117 positions (random axes 128 to 140). On the GATs' last layers it was
  104 and 119 channels (random 135 and 142). A position matters to 14.5 of 28
  relations; a channel to 15 to 17.

![How the 30 largest relations weight each position](figures/distmult-vectors-weights.png)

Each row is a relation, each column a position, coloured by the sign and size
of the weight.

- **A relation is a code of signs.** Among relations with 1,000 or more training
  edges, the middle half of weights lie between 0.56 and 1.35 times the
  relation's average size. Few positions are switched off for any relation.
- **Tested directly:** every weight replaced by its sign times its relation's
  average size gives SIGNS of 0.540. The sizes with the signs dropped give SIZES.
- **Related relations have related codes.** The three interaction relations sit
  together in the figure, as do the drug-to-disease ones.

## 3. What do positions correspond to?

**What was done.**

- 17,679 sets of nodes that can be named were read off the training graph: each
  node type, each end of each relation, every node joined to one particular
  node by one relation ("has decreased activity on EGFR"), the lipid series, and
  the large near-duplicate families. Each has at least 100 nodes.
- For each position, its strongest nodes at either end (50 to 50,000 of them)
  were compared with every set. The score is Cohen's kappa: 0 for no more overlap
  than chance, 1 for the same set. Its best match is kept.
- The same was done for controls and for the last layer of both GATs.
- Vectors were first scaled to equal length, or the strongest nodes would mostly
  be hubs. Everything was repeated on one node per near-duplicate family (253,644
  of 316,952 nodes).

![Best-matching node set for every unit, DistMult and both GATs](figures/distmult-vectors-concepts.png)

**What came out.**

- **Positions match nothing better than random axes do.** With one node per
  family, 5 positions pass 0.5 and 8 random axes do. On every node it is 40
  against 44.
- **They are not meaningless.** Shuffling nodes within type lowers the median
  from 0.29 to 0.19, and untrained vectors are at 0.02. The vectors hold
  nameable structure. The positions are not the way in to it.
- **The GAT's channels match far more, and so do their controls.** 213 of the
  plain GAT's channels pass 0.5, but so do 190 random axes and 141 channels
  before training. On DistMult nothing is there before training.

**How many of the largest positions are just near-duplicate families?** Few.

![MRR lost without each position, and the lipid share of its strongest nodes](figures/distmult-vectors-positions.png)

- **Importance is spread evenly**: 0.005 for the largest position, 0.002 for the
  median.
- **Of the 16 most important positions, 2 have an end that is mostly lipids** (over
  half of its strongest 200 nodes), and 1 has an end that is mostly a single
  near-duplicate family. Of all 256 it is 44 and 14. Random axes give 38 mostly
  lipid. The lipid positions tend to be the *less* important ones.
- This is unlike the plain GAT, where 79% of channels have such a lipid end.

Every position, with its relations, its strongest nodes and its best match, is
in [a table of its own](distmult-vectors-positions.md).

## 4. Does a second seed find the same positions?

SEEDS

## 5. A sparse autoencoder

**What was done.**

- An autoencoder was trained to rewrite each node's vector as a constant plus at
  most k of a larger set of learned directions ("features"), each with a positive
  amount. Sizes 1,024 and 4,096; k of 8, 16, 32 and 64.
- Trained on every node, or on one node per near-duplicate family.
- **Control:** the same autoencoder left at its random start.
- Features were matched to the same 17,679 node sets.

![MRR with vectors rebuilt from a few units per node](figures/distmult-vectors-sae-scores.png)

- **Rebuilding costs a lot.** 1,024 features with 32 per node keep 77% of the
  vectors' variation but only 0.313 of 0.540 MRR. The best tried (4,096 features,
  64 per node) keeps 0.403.
- **It beats every other way of keeping k numbers per node.** At 32: 0.313 to
  0.366, against 0.228 for the node's largest principal directions and 0.164 for
  its largest positions. An autoencoder also chooses from more directions.

![Autoencoder features: best node set, sets found, and agreement between runs](figures/distmult-vectors-sae-units.png)

- **About 470 of 1,024 features match a nameable set** above 0.5 with one node per
  family. The untrained control has 20 and the positions 5 of 256.
- **They are different sets, and mostly not lipids.** The 472 features match 382
  different sets, and 384 of the features are not about lipids. Most are
  compounds that share a target: EGFR (0.89), JAK3 (0.83), PTGER2 (0.71). Others
  are a chemical class, a pathway series with one fatty-acid chain, or reactions
  that release ADP.
- **A larger autoencoder finds more, among much more that is not readable.** With
  4,096 features 870 match, and 3,226 do not. Its *median* feature is no better
  than the control's. The advantage is in a fifth of the features, so a median
  would have hidden it.
- **Training on one node per family did not help.** It finds slightly fewer sets
  at every setting (423 against 472 features at 1,024 and 32). It does halve the
  features given over to lipids (51 against 105) and keeps about the same score.
- **Predictions are spread over features too.** A node has 32 features on, and its
  prediction rests on about 16 of them (untrained control 21).

LABELS

## What remains unknown

- **Whether the features say anything the graph does not.** Nearly every matched
  set is one hop: the nodes joined to one node by one relation, which is exactly
  what DistMult was trained to score. It is a readable index of training edges,
  not evidence of new biology.
- **What carries the missing 0.14 to 0.23 of MRR.** It is in what the autoencoder
  leaves out. Whether that is structure or a poor fit was not separated.
- **Whether the same autoencoder on a GAT's layer would do as well.** Not run. The
  comparison with the GAT here is with its channels, not with features of it.
- **Other sizes and models.** DistMult at 256 numbers per node only. The model with
  text added (0.562) and RotatE were not looked at.
- **The unmatched features.** They may be sets we did not name, such as overlaps of
  two sets, or nothing.
- The threshold of 0.5 is a choice, though no conclusion rests on a near miss.
  Best matches are picked and scored on the same nodes; the controls go through
  the same picking.

## Where the numbers come from

- `data/distmult_vectors/*.json`, one per job, copied from
  `~/cleangat/distmult-vectors/results/` on Hatteras. The jobs are listed in
  `slurm/hatteras/distmult-vectors.sh`.
- Code: `cleangat.distmult_vectors` (splitting scores), `cleangat.node_concepts`
  (matching node sets), `cleangat.sae` (the autoencoder).
