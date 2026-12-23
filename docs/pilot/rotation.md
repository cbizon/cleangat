# Does the loss care which way the channels point?

Back to [where we are](../where-we-are.md). This follows from
[are channels a rotation of a few real directions](basis.md).

**Status:** results for the residual + LayerNorm model only. The plain
model's run, and the subspace-removal test for both models, are queued on
ASHE and will be added here.

## The question

The label-free tests said channels look like a near-random rotation of a
layer's principal directions: a random blend of channels is as well explained
by node type and text as a channel is. That is a statement about what
channels represent. It does not say whether the model uses the particular
basis it ended up in.

There is a direct way to ask.

## The test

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
directions. How far the predictions move is how much the loss depends on the
channel basis.

Rotations tried at each layer:

- **Random**: drawn uniformly at random, 3 draws.
- **Principal**: the layer's own principal directions as the axes.
- **Within the 16 largest**: a random rotation among the 16 largest
  principal directions only; everything else untouched. 3 draws.
- **Within the other 240**: a random rotation among all the rest only.
  3 draws.
- **Destroy the layer**: not a rotation. Every unit replaced by its mean.
  This is the scale the others are read against.

Everything is measured on the same validation edges as the replacement test:
the change in MRR, and how far the predicted probabilities move (KL from the
trained model's predictions).

Run with `python -m cleangat.rotate`; the job is `k8s/ashe/rotate-job.yml`.

## Result: residual + LayerNorm model, epoch 12

The trained model's validation MRR is 0.388. An identity rotation changes
nothing (KL about 10⁻⁸), so the test itself is sound.

**Change in MRR.** Mean over draws where there are several.

| Rotation | Layer 1 | Layer 2 | Layer 3 |
|---|---|---|---|
| Random | −0.032 | −0.019 | −0.010 |
| Principal | −0.052 | −0.037 | −0.022 |
| Within the 16 largest | −0.016 | −0.006 | −0.006 |
| Within the other 240 | −0.031 | −0.028 | −0.009 |
| Destroy the layer | −0.200 | −0.097 | −0.083 |

**How far the predictions move, as a share of destroying the layer.** From
the KL.

| Rotation | Layer 1 | Layer 2 | Layer 3 |
|---|---|---|---|
| Random | 35% | 73% | 34% |
| Principal | 58% | 191% | 44% |
| Within the 16 largest | 8% | 12% | 11% |
| Within the other 240 | 38% | 123% | 49% |

For reference, the 16 largest directions hold 57%, 62% and 60% of each
layer's variance.

## What it shows

- **The loss does depend on the channel basis.** A random rotation costs 12
  to 20% of what destroying the layer costs in MRR, and moves the
  predictions a third to three quarters as far. The basis the model trained
  into is one it uses.
- **The principal directions are the worst basis tried.** The model does
  worst when its nonlinearity acts along its own largest directions. In
  layer 2 that moves the predictions further than destroying the layer does.
- **The sensitivity is in the small directions.** Rotating among the 16
  largest directions, which hold about 60% of the variance, does little.
  Rotating among the other 240 does about as much damage as rotating
  everything.

## How this fits with the earlier tests

- Channels and random blends look alike against node type and text
  ([basis](basis.md)). Those references are dominated by the large
  directions, which is where rotation is cheap. The two results are about
  different parts of the layer.
- The large directions carry the inherited content that labels and
  references can describe, and the model passes them through roughly
  linearly. The channel-specific, nonlinear work is in the small directions,
  which labels and references barely reach.
- So "channels are an arbitrary rotation" is wrong as a statement about
  function. It holds only for the large directions.

## What it does not show

- **That the large directions are unused.** Rotating a subspace and removing
  it are different. The largest directions are the lipid families, and the
  best-predicted relations are the lipid ones, so removing them may cost a
  great deal even though rotating them is free. The removal test is queued.
- **Why the small directions are the sensitive ones.** One candidate is that
  each channel sits at its own offset on the ELU, so a rotation changes
  which values fall in its flat region. That has not been tested.
- **Anything about a model trained in a rotated basis.** The model was
  trained with this basis and is being tested off it. A model trained from
  another seed will have found a different basis that it uses just as much;
  the second-seed runs will show how the two relate.
- **The plain model.** Not yet run.
- Three draws per random rotation, one checkpoint, one training run.
