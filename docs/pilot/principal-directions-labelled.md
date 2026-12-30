# Labelling principal directions

Back to [where we are](../where-we-are.md). The label-free look at the same
directions is in [directions](directions.md).

Every direction's label, by model, layer and rank:
[the labels of the principal directions](principal-labels.md).

## The question

The label-free analysis said a layer has far fewer independent directions
than channels, and that a channel looks like a random blend of them. So: if
we label the principal directions themselves, do they label better than
channels?

## What was done

- A third labelling pass, "run3": 168 blind units. 164 were labelled by
  Opus 5.6 and 4 by Opus 5.0.
- 96 are principal directions of the trained models: the 16 largest in each
  of the 3 layers of each of the 2 models.
- 24 are principal directions of the untrained models: the 4 largest in each
  layer of each model.
- 24 are real channels and 24 are random blends, as a reference labelled
  under the same conditions.
- Labellers could not tell the kinds apart. Their guess at real against
  control was at chance (balanced accuracy 0.50), and so was their guess at
  the model (47%).
- All 168 were labelled. Opus 5.6's safeguards stopped 12 of the 21 batches
  part-way; the 49 units left over were each relabelled by a fresh agent.
  Four of those were stopped again (one trained direction, two untrained
  directions, one channel) and were labelled on Opus 5.0 instead, each in
  its own session.
- Scores are on the half of the nodes the labeller never saw. There are no
  replacement scores for this pass.

## What it shows

![Principal directions by rank](figures/principal-by-rank.png)

### 1. Taken together, principal directions label no better than channels

What the label adds to node type, held-out R², median:

| Unit | Plain model | Residual + LayerNorm model |
|---|---|---|
| Principal direction, trained (n=48, 48) | 0.13 | 0.14 |
| Real channel (n=12, 12) | 0.20 | 0.16 |
| Random blend (n=12, 12) | 0.18 | 0.06 |

- Over both models, a principal direction beats a channel 43% of the time
  (rank test p=0.28). No difference.
- Precision against the strongest 1% of nodes is also the same: median 37%
  for directions, 34% for channels.
- A principal direction beats a random blend 61% of the time (p=0.10), and a
  channel beats a blend 67% of the time (p=0.05). Both come from the
  residual model; in the plain model all three are level. With 12 blends per
  model this is suggestive, not settled.

### 2. Rank matters a great deal

The first few directions of a layer label well. The rest do not.

What the label adds to node type, held-out R², median:

| Rank in the layer | Plain model | Residual + LayerNorm model |
|---|---|---|
| 1 to 4 | 0.30 | 0.26 |
| 5 to 8 | 0.23 | 0.17 |
| 9 to 16 | 0.08 | 0.10 |

- Rank against what the label adds: Spearman −0.73 in the plain model,
  −0.48 in the residual model.
- Node type alone also explains more of the top directions: median R² 0.43
  for ranks 1 to 4, against 0.11 for ranks 9 to 16.
- So the largest directions are the coarse ones: node type, and the big
  redundant families (the triacylglycerol and cardiolipin series, sets of
  inhibitors of one target). The labels say this in words: the five
  `block` verdicts in the plain model are all in ranks 1 to 4.
- For ranks 9 to 16 the label adds about as much as it does for a random
  blend in the residual model, and less than a channel in the plain model.

### 3. The text explains what the labels miss, more so at low rank

What the text embedding still adds after the label, R², median:

| Rank in the layer | Plain model | Residual + LayerNorm model |
|---|---|---|
| 1 to 4 | 0.12 | 0.12 |
| 5 to 8 | 0.27 | 0.26 |
| 9 to 16 | 0.39 | 0.34 |

- The small directions are not noise. A linear read of the text embedding
  explains a third or more of each one beyond the label.
- The labellers said the same thing in their own way: many low-rank units
  were marked `text` or `mixed`, with notes that the theme follows the
  wording of node names and no graph rule reaches it.

### 4. The top directions of an untrained model label just as well

Only ranks 1 to 4 of the untrained models were labelled, so compare like
with like.

Ranks 1 to 4 only, median:

| Measure | Trained, plain | Untrained, plain | Trained, residual | Untrained, residual |
|---|---|---|---|---|
| Node type alone (R²) | 0.43 | 0.41 | 0.44 | 0.49 |
| What the label adds (R²) | 0.30 | 0.24 | 0.26 | 0.20 |
| What the text still adds after the label (R²) | 0.12 | 0.09 | 0.12 | 0.10 |

- The largest directions of a model that has never been trained are about
  as well explained by type, by a label, and by text as those of the trained
  model.
- So the top directions are mostly a property of the inputs and the graph,
  not of training. This matches the label-free finding that an untrained
  layer already has few effective directions.
- The numbers are small (12 untrained directions per model), so "about the
  same" is the claim, not "exactly the same".

## What this means

- Switching the unit of analysis from channels to principal directions does
  not by itself make the units more interpretable.
- It does sort them. The top handful per layer are coarse and easy to name,
  and they are there before training. The rest are fine-grained, follow the
  text, and resist graph rules.
- If training puts anything interpretable into the layers beyond what the
  inputs give, it is not in the largest directions. The place to look is how
  trained and untrained directions differ, which this pass did not test
  directly.

## Weak points

- Only 12 channels and 12 blends per model as the reference.
- Four units were labelled by a different model (Opus 5.0) from the other
  164. All four have a pole that is inhibitors of named enzymes or
  receptors, which is what the Opus 5.6 safeguards stopped on.
- Units in a batch of eight were labelled in one context, and ideas carried
  between them (the same carbonic anhydrase term appears in several). 49
  units were labelled alone after a batch was stopped.
- For three units the labeller read only part of the dossier, and for one it
  saw an abandoned draft first.
- Lipid chain-length name patterns are common in the rules and were read off
  the top nodes. They fit, but they are not explanations.
- Channels in this pass scored higher than in the earlier passes (median
  0.20 and 0.16 against a pooled 0.075). The labeller model and the guide
  both changed, so passes should not be pooled without checking that.

## Where the numbers come from

- Scores: `data/labels/run3-key/scores_fit.json`
- Labelling conditions: `data/labels/run3-key/labellers.json`
- Figure and labels page: `uv run python -m cleangat.pilot_report --principal data/labels/run3-key/scores_fit.json --principal-labels data/labels/run3/labels`
