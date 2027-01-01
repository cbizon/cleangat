# What link prediction on biomedical graphs is really doing

ROBOKOP is a graph of biomedical facts: genes, chemicals, diseases and
processes, joined by typed edges such as "gene G is expressed in the spleen".
Models trained on such a graph are used to propose edges that are missing from
it. We asked what those models are doing when they succeed, whether they do more
than a simple lookup could, and whether a person can read them.

**In short**

Most of what these models get right, they get right because a very similar node
already has the same edge. A lookup that does nothing except copy from similar
nodes, with no training at all, comes close to the best model we trained on
ROBOKOP, and beats it on one of the four other graphs we tried.

The best model is RotatE. It is usually no better than copying where there is a
close match to copy from, and better where there is not. Those harder edges are
also where a useful prediction would come from, and every method is weak on them.

A model's individual numbers do not mean anything a person can name. About a quarter
of the directions that a second, simple model finds in them do.

## How we tested

**The graphs.** ROBOKOP here means a filtered version with 316,952 nodes,
7,392,256 edges and 207 relations. We repeated the main comparisons on three
other biomedical graphs (Hetionet, ogbl-biokg and PrimeKG) and on FB15k-237, a
graph of general knowledge.

**The test.** About 5% of each graph's edges were hidden for tuning and another 5%
for final scores, and models learned from the rest. For each hidden edge we
remove one end and ask the model to rank the right answer against 999 others
that fit the same relation, then do the same for the other end. Any of the 999
that is also a true answer is taken out.

**The score** is MRR. The right answer scores 1 if it is ranked first, 1/2 if
second, 1/3 if third, and so on, averaged over every question. Guessing scores
about 0.008 on ROBOKOP. Scores here are on the tuning edges unless they say
otherwise. On the final edges the same models score within 0.006 of them.

**Similarity.** Two nodes are similar to the extent that they have the same edges:
the number of edges they share, divided by the number either has. It runs from 0
to 1.

**Copying.** Suppose the hidden edge is "gene G is expressed in the spleen". If a
similar gene is known to be expressed in the spleen, we can copy the edge from
that gene to G. We can also copy from the other end, if G is known to be
expressed in a tissue similar to the spleen. For every hidden edge we found the
most similar node that could be copied from, at either end. If its similarity
is at least 0.5, we say the edge has a **near-copy**.

The **copying lookup** turns this into a predictor. It scores each candidate by
adding up the squared similarity of every node that supports it. Nothing is
trained or tuned.

## 1. What makes an edge easy to predict?

![How close the closest node to copy from is, for the hidden edges of five graphs](figures/findings-graphs.png)

*Share of hidden edges by the similarity of the closest node to copy from. Dark bars
are edges with a near-copy.*

Biomedical graphs are full of near-copies. In the four we tried, between 41% and
78% of hidden edges have one. In FB15k-237 it is 7%.

ROBOKOP's largest groups of near-copies are lipids. One of its sources lists a
separate pathway for every combination of fatty acids, and gives every lipid of a
class the same list of genes. The result is thousands of nodes that each have
thousands of near-copies.

![Score against the similarity of the closest node to copy from](figures/findings-curves.png)

*MRR by the similarity of the closest node to copy from. Groups of fewer than 50
edges are left out.*

The closer that node is, the better every model does. On ROBOKOP, RotatE scores
about 0.16 on edges with almost nothing to copy from and 0.95 on those with a
nearly identical node. The same holds for whole relations. How well RotatE
predicts a ROBOKOP relation follows the share of its edges that have a near-copy
(rank correlation 0.83) much more than the amount of training data it has (0.42).

So one average score mostly tells you how repetitive a graph is.

## 2. Do trained models do more than copy?

We trained three kinds of model on every graph. None was given anything except the
graph's edges.

- **DistMult** learns a list of 256 numbers, a vector, for each node and each
  relation. It scores an edge by multiplying the three vectors together,
  number by number, and adding up.
- **RotatE** also learns a vector for each node. It treats a relation as a
  rotation that should carry the first node's vector onto the second's.
- **A graph attention network (GAT)** passes messages. It rebuilds each node's
  vector from its neighbours' vectors three times before scoring. We tried it
  over learned vectors and over fixed random ones, and show the better of the
  two.

![Copying and three models on five graphs](figures/findings-models.png)

*MRR on all hidden edges, on those with a near-copy, and on those without. The
black square is copying. A model level with it shows as a ring around it.*

RotatE is the best trained model on all five graphs. It beats copying clearly on
ogbl-biokg and FB15k-237, slightly on ROBOKOP (0.40 against 0.37) and PrimeKG
(0.44 against 0.43), and loses to it on Hetionet (0.27 against 0.28). Copying is
untuned here. Tuning its one setting on ROBOKOP brings it to 0.39.

Where there is a near-copy, RotatE does no better than copying on any graph except
ogbl-biokg. The model has seen everything the lookup uses, and makes no
better use of it. Where there is no near-copy, RotatE is ahead on every graph: 0.21
against 0.14 on ROBOKOP. So it does learn something beyond copying. The gain is
real, and the scores are still low.

DistMult falls well below copying on ROBOKOP, Hetionet and PrimeKG. This does not
look like a matter of settings. On FB15k-237, the best of 18 combinations raised
it only from 0.263 to 0.267.

## 3. What helps a model?

**Message passing helps a little.** We trained the same learned vectors with and
without the GAT's three layers.

![The same model with and without message passing](figures/findings-layers.png)

*MRR on all hidden edges.*

The layers add between 0.002 and 0.016 on four graphs and 0.050 on PrimeKG. That is
not enough to catch RotatE on any of them.

**Choosing false edges with care helps on a repetitive graph.** Models learn from
false edges as well as true ones, and false edges are made by swapping one end of
a true edge for another node. When the new node is a near-copy of the old one, the
model is taught that a near-copy's edge is wrong, which is the opposite of what
predicts hidden edges. Forbidding those swaps raises DistMult on ROBOKOP from
0.245 to 0.296. The whole gain is on edges with a near-copy. We have not tried
this with RotatE.

**Text helps, but may not count.** ROBOKOP's nodes have names and descriptions, and
adding a language model's reading of them raises the GAT from 0.27 to 0.37. We
left it out of every comparison above because we cannot tell how much of it is
leakage. A name can give the answer away: "Gaucher disease type III" is plainly a
kind of Gaucher disease. So can a description: one chemical's reads "It is a potent
HIV-1 protease inhibitor". The language model was also built from PubMed, where
many of ROBOKOP's facts come from, so it may have read about a hidden edge. Text
helps most on the 2% of edges with nothing at all to copy from, which is where
outside knowledge would show.

## 4. What about edges with no near-copy?

They make up 55% of ROBOKOP's hidden edges, and they are the ones worth predicting. A
new edge that repeats a near-copy's is rarely news.

Rules are one way to reach them. A rule is a two-step path that suggests a direct
edge: if a gene is linked to a disease, and the disease has a symptom, then the
gene is linked to the symptom. We found rules by counting how often each kind of
path comes with a direct edge in the training data, and used the best 100 for
each relation as a predictor.

![Copying, DistMult and rules on ROBOKOP](figures/findings-rules.png)

*MRR on ROBOKOP's final test edges.*

Without a near-copy, DistMult scores 0.14, rules 0.16 and the two together 0.24,
well ahead of copying's 0.15. They evidently pick up different things. Over all
edges, copying is still ahead of them.

There are two reasons for caution. Nearly all of the gain comes from rules that pass
an edge along to a neighbouring node: a gene involved in a process is also involved
in the broader process that contains it. Little comes from rules that combine
different kinds of fact. And nearly half of it is on one relation,
`has_phenotype`, where the gene edges look as if they were generated from the
disease edges in the first place. A rule that rediscovers how the data was built is
not new biology.

We have not yet combined rules with copying or with RotatE, which is the obvious
next step.

## 5. Can a person read the models?

**Single numbers, no. Directions found by a second model, sometimes.** We tested this on
DistMult, where it had the best chance: each position in its vectors is multiplied
only by the same position in the others, so position 17 could mean something by
itself.

Agents were shown the nodes on which a unit is strongest and asked to describe it, in
words and as a rule that can be checked. They knew some units were controls, but not
which. Each rule was scored on nodes they had not seen, by how much of the unit it
explains beyond what the node's type already does. They did this for 400 units of four
kinds.

![Scores of 400 blind descriptions](pilot/figures/distmult-vectors-labels.png)

*Each dot is one unit and the line is the median. Pink marks units that are mostly
lipids.*

Descriptions of DistMult's own positions explain no more than descriptions of random
mixtures of them: 3% of a typical unit against 4%. The few that do well are all about
lipids.

We then trained a sparse autoencoder, a simple model that rewrites each vector as a few
directions chosen from a large learned set. Descriptions of its directions explain 7%
of a typical one, against 2% for the same autoencoder before training. The spread is
wide. About a quarter can be described reasonably well, and the best are precise, such as
compounds that act on the cell-death inhibitors BIRC2, BIRC3 and XIAP. The rest cannot.

Even good descriptions are loose. When we put 100 of them into the model in place of the
directions they describe, it did worse than with those directions taken out. And nearly
every direction that matches a known group gathers nodes that share an edge. They show how
the model has organised what it was given, not anything new about biology.

A GAT's channels are not special either. In a check without descriptions, we counted how
many of 256 channels match a group of nodes defined by the graph, such as everything
linked to one gene. In the GAT that reads text, 89 do, but so do 78 random mixtures of its
channels, and 62 channels match before any training.

**Why did the model predict this edge?** TracIn answers that by scoring how much each
training edge pushed a prediction up. Its top edges all touch one end of the
predicted edge or the other, and seldom meet to form a path between them. We
checked whether they join through a single further edge. They hardly do so more
than chance: 35.0% of the time for RotatE on ROBOKOP, against 34.8% for nodes that
are simply as well connected.

What the top edges show is similarity. Those at the first node lead to nodes that
resemble the second, and the other way round. There is no path because the model
never looked for one. It asks whether each end resembles what it has already seen
at the other. An honest explanation of a prediction is a list of the similar nodes
behind it.

## 6. How should you judge a link predictor on a graph like this?

- **Report the copying lookup beside it.** It needs no training, and a model is only
  interesting where it does better.
- **Split the score by whether the edge has a near-copy.** One average hides which
  kind of edge a model is good at.
- **If you want new biology, look only at the edges without one.**
- **Keep text separate**, unless you can show that it does not contain the answers.

> **A trap worth knowing.** When making false edges for training, it is natural to
> throw away any that turn out to be true. Check them only against the training
> edges. If you also check against the hidden ones, those become the only missing
> edges the model is never told are false, and it learns which they are. Doing this
> raised DistMult on ROBOKOP from 0.25 to 0.54, and nothing in the training curves
> gives it away. When we protected only one of FB15k-237's two hidden sets, the
> same model scored 0.57 on that set and 0.25 on the other.

## What we do not know

- **Whether edges without a near-copy can be predicted well at all**, or whether the
  graph does not hold the information.
- **How any of this works for new nodes.** Every node we tested was seen in training.
  A learned vector cannot exist for a node that was not.
- **Whether other models do better.** We did not try methods that look at the paths
  between two nodes, such as NBFNet, and did little tuning of RotatE or the GAT.

## Notes on the numbers

- Most models were trained once. Repeat runs of DistMult differed by less than 0.005,
  so a difference of about 0.01 means little.
- We rank against up to 999 candidates, not every node in the graph, so these scores
  cannot be compared with published ones.
- PrimeKG's edges have no direction but are stored in one. Its scores here leave out
  candidates that are true answers stored the other way round. Without that,
  RotatE scores 0.40 and copying 0.43.
- RotatE and DistMult were tried at two learning rates and are shown at the better
  one. The GATs were tried at one.

## Where the detail is

- [Copying as a predictor](pilot/similarity-baseline.md)
- [Why the lipids stand out](pilot/lipids.md)
- [Rules, and reading them off DistMult](pilot/distmult-rules.md)
- [How false edges shape a model](pilot/false-edges.md)
- [Reading DistMult's vectors](pilot/distmult-vectors.md)
- [What TracIn's top edges point to](pilot/tracin-middle-edge.md)

Figures are drawn by `python -m cleangat.findings`.
