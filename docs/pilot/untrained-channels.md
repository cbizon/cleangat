# What an untrained channel is

*Supplement to [where-we-are.md](../where-we-are.md), sections 7 and 9.2. It
answers the question: aren't untrained channels basically the text
embeddings?*

## Short answer

Yes, largely. An untrained channel is a random function of a node's text and
its neighbours' text, plus a random function of which kinds of edge the node
has. It is not a "nothing" baseline. It is "what the graph and the text give
you with no learning".

So the comparison of trained against untrained channels does not ask "is
there structure here?". Both have structure. It asks **"did training put
something there that the inputs did not already supply?"**

## What the network computes before training

Each node starts with its text embedding (768 numbers) and its Biolink
categories (50 yes-or-no flags). Then:

1. **Input step.** Those 818 numbers are multiplied by a matrix to give 256
   numbers. Before training the matrix is random. So each of the 256 numbers
   is a *random weighted sum of the node's text and categories*.
2. **Layer 1.** Each node's new value in a channel is a weighted average,
   over the node's neighbours and itself, of:
   - another random weighted sum of that neighbour's 256 numbers, plus
   - a random number that depends only on the *type of edge* connecting them.

   The weights of the average (the attention) are also random before
   training.
3. **Layers 2 and 3** repeat step 2 on the output of the layer before.

(In the model with LayerNorm, each node's 256 values are also rescaled
against each other after each layer. That changes the scale, not the
substance.)

So a layer-1 untrained channel is:

> a random mix of the text of the node and its neighbours
> + a random score for each kind of edge the node has, averaged over its
> edges

Nothing in it was learned. But both parts are real information about the
node.

## Why that matters for the rule about text

Rules are forbidden from using the text embedding. The reason given was that
a formula fitted to the embedding could "explain" any unit.

The untrained channel shows the other side of that. **The model's input is
the text embedding, so every unit, trained or not, starts out as a function
of text.** A rule language that cannot see text is being asked to explain
units that are, to first order, made of text.

The second part of the untrained channel is different. "A score for each
kind of edge the node has, averaged over its edges" is exactly the sort of
thing rules can express: counts of neighbours by edge type. That part is why
a labeller can write a rule for an untrained channel and have it score.

## What the pilot measured about untrained channels

All from the 12 untrained channels in the pilot.

| Measurement | Untrained channels | Real channels | Where |
|---|---|---|---|
| Share explained by a simple formula on the node's own text | 0.53 to 0.68 by layer | 0.58 to 0.64 | [text-reference.md](text-reference.md) |
| Text similarity among the strongest 200 nodes | 0.33 (random nodes of the same types: 0.34) | 0.41 | [strongest-against-random.md](strongest-against-random.md) |
| Spread of connectedness among the strongest 200 | 0.51 (random: 1.00) | 0.59 | same |
| What a label adds to node type (median) | 0.02 and 0.07 | 0.08 and 0.14 | [real-against-fake.md](real-against-fake.md) |
| Precision of the label against the strongest 1% | 38% and 36% | 44% and 41% | same |

Read together:

- **Text explains an untrained channel as well as a trained one.** Expected:
  it is a random mix of text.
- **Yet its strongest nodes share no theme.** Also expected. The top of a
  *random* mix of text features is not about anything. A trained channel's
  top is more often about something.
- **Its strongest nodes are alike in how connected they are.** That is the
  edge-type part showing through, and it is what rules latch on to.
- **Rules fit it less well overall but find its extremes just as well.**

## What was not measured

- **How much of an untrained channel is neighbours' text.** The text
  reference uses only the node's own text. For layer 1 this could be computed
  exactly, since the formula above is known.
- **How much is the edge-type part.** Same: computable, not yet computed.
- **Whether trained channels differ from untrained ones in *which* of these
  parts they use.** That would be a more direct test of what training adds
  than asking whether labels score.

## What this suggests

A cleaner way to ask what training adds: for every unit, split its variation
into (a) node type, (b) the node's own text, (c) neighbours' text, (d) edge
structure, (e) the rest. Do it for trained and untrained units. If training
matters, the split should move. That needs no labelling and could be run on
all 1,536 units.
