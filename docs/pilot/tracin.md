# What TracIn's top edges point to

*MRR, similarity, near-copy and hidden edge are defined in [the findings](../findings.md).*

TracIn explains a prediction by scoring how much each training edge pushed it up. For RotatE
and DistMult, the edges it ranks highest all touch one end of the predicted edge or the other,
and they seldom meet to form a path between the two. This page asks why.

In short: the top edges lead to nodes that resemble the other end of the prediction. They do
not form a path, even with a missing step filled in.

## Why a path might be hidden

Say we predict that drug S treats disease O. Both models score that edge from three vectors
only: S's, O's and the relation's. So TracIn can only credit training edges that share S, O or
the relation. Everything else scores exactly zero.

Now suppose the model is copying. A similar drug S′ is known to treat O, and S′ is similar to S
because both are linked to some node x. The full chain is S – x – S′ – O. TracIn can see the
first and last edges but never the middle one, between x and S′. If that is what is going on,
the loose ends should often be joined by one training edge.

There is a second possibility. The top edges at S might simply lead to nodes that resemble O,
and the top edges at O to nodes that resemble S.

## What was done

We ran TracIn on RotatE and DistMult, trained on ROBOKOP and on FB15k-237, for hidden edges
that each model predicts well: 120 per model, and on ROBOKOP half of them about treatment. For
each, we took the ten nodes at each end that TracIn's best edges lead to, and measured two
things: how many of the 100 pairs are joined by a training edge, and how similar each node is
to the opposite end of the prediction.

The fair comparison is with other nodes linked to the same end that have about as many edges.
Well-connected nodes are joined to almost everything.

![Joins and similarity of TracIn's top nodes, less two controls](figures/middle-edge-graphs.png)

*How far TracIn's top nodes are above random nodes at the same end (grey) and above equally
connected ones (green), with 95% intervals. Left: share of pairs joined by one edge. Middle:
similarity of the top nodes at S to O. Right: similarity of the top nodes at O to S. Y is a top
node at S. "Treats-like" edges are about treatment.*

## Do the loose ends join up?

Hardly more than chance. On 300 ROBOKOP edges drawn at random, without choosing ones the model
predicts well, and with the top five nodes at each end:

| | TracIn's top nodes | Equally connected nodes | Difference (95% interval) |
|---|---|---|---|
| RotatE | 35.0% | 34.8% | +0.2 points (−1.9 to +2.2) |
| DistMult | 27.5% | 25.7% | +1.8 points (+0.2 to +3.4) |

For well-predicted treatment edges the difference is larger, 3 points for RotatE and 9 for
DistMult. But nearly all of those joins are drug–disease edges, and nodes reached through the
same relations as the top edges get most of them too. So they mostly reflect how densely drugs
and diseases are linked in ROBOKOP.

FB15k-237 has far fewer near-copies, and its paths are no better: 4 points above equally
connected nodes for RotatE and 2 for DistMult.

## Do they resemble the other end?

Yes, in every model and graph, though the amounts are small. The top nodes' similarity to the
opposite end is 0.006 to 0.057 higher than that of equally connected nodes, and every interval
excludes zero. It is clearest for RotatE on FB15k-237, where the top nodes at O are twice as
similar to S as the comparison nodes are (0.088 against 0.042).

Part of this is built into the method. For DistMult, the score TracIn gives an edge from S to Y
is a weighted product of Y's and O's vectors, so it ranks Y by how alike the two vectors are.
What the test adds is that alike vectors also means alike in the graph, if only weakly.

## What this means

The edges form no path because the model never looks for one. It asks whether each end
resembles what it has already seen at the other.

We considered extending TracIn to credit the hidden middle edge, and do not think it is worth
building. Listing the neighbours that each top node shares with the other end shows the
likeness directly.

## What we do not know

- Whether TracIn summed over training, and not taken from one saved model, would differ for
  RotatE. For DistMult it gives much the same answer: 22% joined, against 19% for equally
  connected nodes, on 1,312 edges.
- Whether any of this holds for models that do look at paths.

## Details

- `cleangat.middle_edge` computes the scores in closed form, checked against automatic
  differentiation in its tests. `cleangat.middle_edge_page` draws the figure.
- Results are in `data/middle_edge/clean/`.
