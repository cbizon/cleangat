# Does the loss care which way the channels point, and which directions do the predictions rest on?

> **Warning, 31 December 2026: the scores of trained models here are wrong.** Training leaked which edges were held out. See [the
> summary](../summary.md) for what is and is not affected. The models are being rerun.

Back to [where we are](../where-we-are.md). This follows from
[are channels a rotation of a few real directions](basis.md).

## The questions

The label-free tests said channels look like a near-random rotation of a
layer's principal directions: a random blend of channels is as well explained
by node type and text as a channel is. That is a statement about what
channels represent. Two things it does not say:

1. Does the model use the particular basis it ended up in?
2. Do the predictions rest on the few large directions, or on the many small
   ones?

Both can be asked of the trained models directly.

## Test 1: rotate where the nonlinearity acts

After a layer computes its units `z`, the only thing done to them one channel
at a time is the ELU. Everything that reads the result is a linear map: the
next layer's weights, and the decoder's input projections. A linear map
absorbs a rotation exactly. So if the ELU were linear, rotating the channels
would change nothing, and the basis would be an accident of the random
initialisation.

The test applies the ELU in a rotated basis and rotates back:

- as trained: `a = ELU(z)`
- rotated: `a' = ELU(z Rᵀ) R`, with `R` an orthogonal matrix whose rows are
  the new axes

With `R` the identity this is the model as trained. With any other `R` the
model is unchanged except that its nonlinearity acts on different
directions.

Rotations tried at each layer:

- **Random**: drawn uniformly at random, 3 draws.
- **Principal**: the layer's own principal directions as the axes.
- **Within the 16 largest**: a random rotation among the 16 largest
  principal directions only; everything else untouched. 3 draws.
- **Within the other 240**: a random rotation among all the rest only.
  3 draws.

## Test 2: remove a subspace

A rotation that costs nothing shows the basis inside a subspace does not
matter. It does not show the subspace is unused. So each layer is also run
with part of it flattened: every node gets the mean along the 16 largest
directions, then separately along the other 240. Flattening all 256 destroys
the layer and is the scale for both tests.

Everything is measured on the same validation edges as the replacement test.
Run with `python -m cleangat.rotate`; the jobs are `k8s/ashe/rotate-job.yml`
and `rotate-job-ablation.yml`. An identity rotation changes nothing (KL
about 10⁻⁸), so the test itself is sound.

## Results

Validation MRR as trained: plain model 0.338 (epoch 5), residual + LayerNorm
model 0.388 (epoch 12). Every cell below is the change in MRR, mean over
draws where there are several.

**Plain model.** The 16 largest directions hold 64%, 77% and 85% of the
variance of layers 1, 2 and 3.

| Intervention | Layer 1 | Layer 2 | Layer 3 |
|---|---|---|---|
| Rotate: random | −0.051 | −0.048 | −0.069 |
| Rotate: onto the principal directions | −0.081 | −0.111 | −0.128 |
| Rotate: within the 16 largest | −0.059 | −0.036 | −0.034 |
| Rotate: within the other 240 | −0.042 | −0.040 | −0.070 |
| Remove: the 16 largest | −0.202 | −0.219 | −0.239 |
| Remove: the other 240 | −0.125 | −0.098 | −0.085 |
| Remove: everything (destroy the layer) | −0.318 | −0.320 | −0.316 |

**Residual + LayerNorm model.** The 16 largest directions hold 57%, 62% and
60% of the variance.

| Intervention | Layer 1 | Layer 2 | Layer 3 |
|---|---|---|---|
| Rotate: random | −0.032 | −0.019 | −0.010 |
| Rotate: onto the principal directions | −0.052 | −0.037 | −0.022 |
| Rotate: within the 16 largest | −0.016 | −0.006 | −0.006 |
| Rotate: within the other 240 | −0.031 | −0.028 | −0.009 |
| Remove: the 16 largest | −0.080 | −0.019 | −0.021 |
| Remove: the other 240 | −0.053 | −0.054 | −0.036 |
| Remove: everything (destroy the layer) | −0.200 | −0.097 | −0.083 |

**Per relation: MRR lost when part of a layer is removed.** The three
commonest lipid relations first, then the four other commonest relations.
Each cell is layers 1 / 2 / 3.

Plain model:

| Relation | MRR as trained | Lost without the 16 largest | Lost without the other 240 |
|---|---|---|---|
| affects:transport:increased | 0.97 | 0.91 / 0.49 / 0.51 | 0.04 / 0.00 / −0.01 |
| affects:abundance | 0.93 | 0.85 / 0.78 / 0.80 | 0.07 / 0.05 / 0.00 |
| has_participant | 0.86 | 0.57 / 0.72 / 0.77 | 0.47 / 0.35 / 0.33 |
| related_to | 0.76 | 0.50 / 0.53 / 0.55 | 0.28 / 0.21 / 0.22 |
| subclass_of | 0.57 | 0.15 / 0.20 / 0.36 | 0.13 / 0.10 / 0.08 |
| physically_interacts_with | 0.27 | 0.05 / 0.11 / 0.11 | 0.10 / 0.02 / 0.05 |
| actively_involved_in | 0.26 | 0.14 / 0.16 / 0.17 | 0.14 / 0.12 / 0.09 |

Residual + LayerNorm model:

| Relation | MRR as trained | Lost without the 16 largest | Lost without the other 240 |
|---|---|---|---|
| affects:transport:increased | 0.98 | 0.21 / 0.00 / 0.01 | 0.00 / 0.06 / 0.00 |
| affects:abundance | 0.98 | 0.22 / 0.00 / 0.03 | 0.02 / 0.08 / 0.03 |
| has_participant | 0.92 | 0.53 / 0.07 / 0.09 | 0.16 / 0.13 / 0.10 |
| related_to | 0.81 | 0.09 / 0.05 / 0.05 | 0.06 / 0.13 / 0.05 |
| subclass_of | 0.66 | 0.04 / 0.02 / 0.01 | 0.06 / 0.05 / 0.08 |
| physically_interacts_with | 0.33 | 0.01 / 0.01 / 0.01 | 0.02 / 0.02 / 0.00 |
| actively_involved_in | 0.33 | 0.04 / 0.01 / 0.02 | 0.10 / 0.04 / 0.06 |

## What it shows

**The loss depends on the channel basis, in both models.**

- A random rotation costs 15 to 22% of what destroying the layer costs in
  the plain model, and 12 to 20% in the residual model.
- The principal directions are the worst basis tried, in every layer of both
  models. The models do worst when the nonlinearity acts along their own
  largest directions.

**Where that sensitivity sits differs between the models.**

- Residual model: almost all of it is in the small directions. Rotating
  among the 16 largest does little; rotating among the other 240 does about
  as much as rotating everything.
- Plain model: it is spread over both. Rotating among the 16 largest costs
  about as much as rotating among the rest, and more in layer 1.

**The large directions are not a trend to be subtracted. In the plain model
most of the prediction rests on them.**

- Removing the 16 largest directions costs 63 to 75% of what destroying the
  layer costs. Removing the other 240 costs 27 to 39%.
- The two best-predicted relations, both about lipids, rest on the large
  directions alone. Without the 16 largest they lose most of their MRR;
  without the other 240 they lose nothing.
- Every other relation needs both parts.

**In the residual model the picture depends on the layer.**

- Layer 1 looks like the plain model, more mildly: the large directions
  matter most, and the lipid relations depend on them.
- In layers 2 and 3, removing the 16 largest costs little (−0.02) and
  removing the other 240 costs two to three times as much.
- That is what the architecture would suggest. With a residual connection a
  layer adds to what is already there, so once layer 1 has put the large
  structure into the running state, later layers contribute detail. In the
  plain model every layer has to carry everything forward itself.

## How this fits with the earlier tests

- Channels and random blends look alike against node type and text
  ([basis](basis.md)). Those references are dominated by the large
  directions. The result here is about function, and it is not the same
  thing: the basis is used.
- The large directions are inherited, describable, and what the popular,
  well-predicted relations rest on. They are the reason the headline MRR is
  what it is.
- The small directions are where labels and references barely reach, and
  where most relations other than the lipid ones get a large part of their
  score.
- This lines up with link prediction being very uneven by relation: the
  easy relations and the big redundant lipid families are the same story.

## What it does not show

- **Why the principal directions are the worst basis**, or why the small
  directions are the sensitive ones in the residual model. One candidate is
  that each channel sits at its own offset on the ELU, so a rotation changes
  which values fall in its flat region. Not tested.
- **Anything about a model trained in a rotated basis.** Each model was
  trained with its basis and is being tested off it. A model trained from
  another seed will have found a different basis that it uses just as much;
  the second-seed runs will show how the two relate.
- **That 16 is the right cut.** It is one split of each layer; the share of
  variance it holds differs by layer and model (57% to 85%).
- Three draws per random rotation, one checkpoint and one training run per
  model. Relations with few validation edges are noisy and are left out of
  the per-relation tables; the full set is in the result files.

## Where the numbers come from

- `data/rotation/plain/checkpoint_epoch_0005.json`
- `data/rotation/residual_layernorm/checkpoint_epoch_0012.json`
