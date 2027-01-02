# What link prediction on biomedical graphs is really doing

ROBOKOP is a graph of biomedical facts: genes, chemicals, diseases and
processes, joined by typed edges such as "gene G is expressed in the spleen".
Models trained on such a graph are used to propose edges that are missing from
it. We asked what those models are doing when they succeed, whether they do more
than a simple lookup could, and whether a person can read them.

**In short**

Most of what these models get right, they get right because a very similar node
already has the same edge. Simply copying from similar nodes, with no model and no
training, comes close to the best model we trained on
ROBOKOP, and beats it on one of the four other graphs we tried.

The best model is RotatE. It is usually no better than copying where there is a
close match to copy from, and usually better where there is not. Those harder edges are
also where a useful prediction would come from, and every method is weak on them.

A model's individual numbers do not mean anything a person can name. About a quarter
of the directions that a second, simple model finds in them do. That holds for DistMult
and for a graph attention network.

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

**Copying** is our yardstick: a predictor with no model and no training. Suppose the
hidden edge is "gene G is expressed in the spleen". Copying looks at every gene that
shares at least one edge with G. Each one that is expressed in some tissue adds
support for that tissue, and a more similar gene adds more: its similarity to G,
squared. The tissue with the most support is ranked first. It works the same way from
the other end, using tissues similar to the spleen.

There is no cutoff. A gene that is only slightly similar to G still counts, just not by
much, so copying can make a prediction for almost any edge.
[More on how it works](pilot/similarity-baseline.md).

**Near-copies.** To describe a hidden edge, we find the most similar node that it could be
copied from, at either end. If that node's similarity is at least 0.5, we say the edge
has a near-copy. The 0.5 is only a label for sorting edges into two groups. Copying does
not use it.

## 1. What makes an edge easy to predict?

![How close the closest node to copy from is, for the hidden edges of five graphs](figures/findings-graphs.png)

*Share of hidden edges by the similarity of the closest node to copy from. Dark bars
are edges with a near-copy.*

Biomedical graphs are full of near-copies. In the four we tried, between 41% and
78% of hidden edges have one. In FB15k-237 it is 7%.

ROBOKOP's largest groups of near-copies are lipids. One of its sources lists a
separate pathway for every combination of fatty acids, and gives every lipid of a
class the same list of genes. The result is thousands of nodes that each have
thousands of near-copies ([why the lipids stand out](pilot/lipids.md)).

![Score against the similarity of the closest node to copy from](figures/findings-curves.png)

*MRR by the similarity of the closest node to copy from. Groups of fewer than 50
edges are left out.*

Edges with a close node to copy from are much easier for every model. On ROBOKOP, RotatE scores
about 0.16 on edges with almost nothing to copy from and 0.95 on those with a
nearly identical node. The same holds for whole relations. How well RotatE
predicts a ROBOKOP relation follows the share of its edges that have a near-copy
(rank correlation 0.83) much more than the amount of training data it has (0.42).

**Having a near-copy is not enough. It also has to point to the right answer.** Suppose the
question is which tissue gene G is expressed in, and the hidden answer is the spleen. If G's
near-copies are all expressed in the spleen, and share no other tissue that is new for G, they
give the answer away. If they are all expressed in the spleen and in ten other tissues not
recorded for G, they only narrow it down to eleven.

To see how often near-copies give the answer away, we ran copying again using near-copies only,
and counted how often the right answer came first, with no ties. We did this for every question
where a near-copy has the right edge. It came first 78% of the time on ROBOKOP, but only 50% on
Hetionet.

This matters for the trained models too. The relations where near-copies usually put the right
answer first are the ones where RotatE does best on edges with a near-copy (rank correlation
0.73, over 54 relations from all five graphs). How many of a relation's edges have a near-copy
says less about that (0.54)
([details](pilot/ogbl-biokg.md#7-what-to-measure-on-a-new-graph)).

**An overall score mixes two things**: how well a method does at each level of similarity
(the curves above), and how many of the graph's edges sit at each level (the bars).
Multiplying the two and adding up gives the overall score exactly. Here it is for every
method:

| | Edges with a near-copy | Near-copies put the right answer first* | Copying, MRR | RotatE, MRR | DistMult, MRR | GAT, MRR |
|---|---|---|---|---|---|---|
| ROBOKOP | 45% | 78% | 0.37 | 0.40 | 0.24 | 0.27 |
| Hetionet | 41% | 50% | 0.28 | 0.27 | 0.19 | 0.20 |
| ogbl-biokg | 67% | 74% | 0.42 | 0.47 | 0.41 | 0.38 |
| PrimeKG | 78% | 61% | 0.43 | 0.44 | 0.23 | 0.29 |
| FB15k-237 | 7% | 59% | 0.26 | 0.33 | 0.26 | 0.28 |

*\*How often copying from near-copies alone ranks the right answer first, when a near-copy has
the right edge. The MRRs are over all hidden edges.*

(The models are described in the next section.) So a difference between two graphs may say
nothing about the model. If RotatE kept its ROBOKOP curve but met FB15k-237's mix of edges,
its score would drop from 0.40 to 0.24. With PrimeKG's mix it would rise to 0.47.

**Is it really similarity, and not how well connected a node is?** Nodes with many edges
might be easier or harder to predict for their own reasons.

![Score against how well connected the less connected node is](figures/findings-degree.png)

*MRR by the number of training edges of the hidden edge's less connected node. Groups of
fewer than 50 edges are left out.*

Connectedness matters too, but not in one consistent way. Scores fall as nodes get more
connected on ROBOKOP, rise on PrimeKG, and show no clear trend on Hetionet and FB15k-237.
On ogbl-biokg they collapse above about 2,000 edges. That comes from one group of relations,
side effects of pairs of drugs, which every method predicts badly
([why](pilot/ogbl-biokg.md#5-why-the-side-effects-are-so-hard)).

Similarity points the same way on every graph, and ranking edges by it tracks RotatE's score
better than ranking them by this count:

| Rank correlation with RotatE's score | Similarity | Edges of the less connected node |
|---|---|---|
| ROBOKOP | 0.60 | −0.41 |
| Hetionet | 0.52 | −0.15 |
| ogbl-biokg | 0.64 | −0.49 |
| PrimeKG | 0.55 | 0.39 |
| FB15k-237 | 0.25 | −0.04 |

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
black square is copying. A model level with it shows as a ring around it.
On ogbl-biokg, without a near-copy, RotatE is hidden behind the GAT.*

RotatE is the best trained model on all five graphs. It beats copying clearly on
FB15k-237 (0.33 against 0.26) and ogbl-biokg (0.47 against 0.42), slightly on ROBOKOP (0.40 against 0.37) and PrimeKG
(0.44 against 0.43), and loses to it on Hetionet (0.27 against 0.28). None of this
involves tuning copying. If it is made to ignore nodes below a similarity of 0.1, a value
chosen on ROBOKOP, it reaches 0.39 there
([how much its settings matter](pilot/similarity-baseline.md#how-much-the-settings-matter)).

Where there is a near-copy, RotatE does no better than copying on any graph except
ogbl-biokg. The model has seen everything that copying uses, and makes no
better use of it. Where there is no near-copy, RotatE is ahead on four of the five graphs: 0.21
against 0.14 on ROBOKOP. On ogbl-biokg copying is slightly ahead (0.12 against 0.10). So
RotatE usually learns something beyond copying. The gain is real, and the scores are still low.

**The exception says more about copying than about the model.** RotatE's lead on
ogbl-biokg comes from one relation, the Gene Ontology. The graph links each of its terms to its
parents and also to every term above those, so most of these edges are redundant: about four in
five follow from the others
([how we checked](pilot/ogbl-biokg.md#1-what-the-graph-is-made-of)). Thousands of slightly similar terms outvote the near-copies there, and copying
works from only one end of the edge at a time. If only near-copies vote, and they may sit at
either end, copying is ahead of RotatE on edges with a near-copy on all five graphs:

| MRR, edges with a near-copy | Copying | Copying from near-copies at both ends | RotatE |
|---|---|---|---|
| ROBOKOP | 0.66 | 0.75 | 0.62 |
| Hetionet | 0.47 | 0.61 | 0.42 |
| ogbl-biokg | 0.56 | 0.72 | 0.65 |
| PrimeKG | 0.52 | 0.53 | 0.52 |
| FB15k-237 | 0.59 | 0.65 | 0.51 |

This favours copying a little, because these edges were picked for having a near-copy with
the right edge. Nor is it a better predictor overall on every graph, since it has nothing to say about
the other edges: on ROBOKOP it scores 0.34 over all edges, against 0.37 for plain copying
([details](pilot/ogbl-biokg.md)).

DistMult falls well below copying on ROBOKOP, Hetionet and PrimeKG, and is level with it on
the other two. This does not
look like a matter of settings. On FB15k-237, the best of 18 combinations raised
it only from 0.263 to 0.267 ([details](pilot/false-edges.md)).

## 3. What helps a model?

**Message passing helps a little, and not always.** We trained the same learned vectors with and
without the GAT's three layers.

![The same model with and without message passing](figures/findings-layers.png)

*MRR on all hidden edges.*

The layers add between 0.011 and 0.016 on three graphs and 0.050 on PrimeKG. On ogbl-biokg
they cost 0.028. With or without them, the model does not catch RotatE on any graph.

**Choosing false edges with care helps on a repetitive graph.** Models learn from
false edges as well as true ones, and false edges are made by swapping one end of
a true edge for another node. When the new node is a near-copy of the old one, the
model is taught that a near-copy's edge is wrong, which is the opposite of what
predicts hidden edges. Forbidding those swaps raises DistMult on ROBOKOP from
0.245 to 0.296. The whole gain is on edges with a near-copy
([details](pilot/false-edges.md)). We have not tried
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
not new biology ([more on the rules](pilot/distmult-rules.md)).

We have not yet combined rules with copying or with RotatE, which is the obvious
next step.

## 5. Can a person read the models?

**Single numbers, no. Directions found by a second model, sometimes.** We tested this first on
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
the model has organised what it was given, not anything new about biology
([all the details](pilot/distmult-vectors.md)).

**A GAT is no more readable.** We took 400 units from its last layer and had them described by
the same labelling model, with the same guide and scoring.

![Scores of 400 blind descriptions of a GAT's units](pilot/figures/gat-units-labels.png)

*As in the figure above, on the same scale.*

| Explained beyond node type, typical unit | DistMult | GAT |
|---|---|---|
| Autoencoder's directions | 7% | 9% |
| The same autoencoder before training | 2% | 6% |
| The model's own positions or channels | 3% | 7% |
| Random mixtures of them | 4% | 6% |

The GAT's own channels are described no better than random mixtures of them. The autoencoder
again finds some directions that can be described precisely: descriptions of 13 in 100 explain more
than 45%, against 1 in 100 before training. They include compounds that bind somatostatin
receptors, and the olfactory receptor genes. But the typical direction is not clearly
better than one from the untrained autoencoder, as it was for DistMult
([all the details](pilot/gat-units.md)).

## 6. Why don't explanations form paths?

TracIn is a way to ask why a model made a prediction. It scores each training edge by how
much it pushed the prediction up. People hope for a story: a path of edges leading from one
node to the other. What usually comes back is a set of edges touching the first node and a set
touching the second, which do not meet.

That is what to expect from a model that works by similarity. If RotatE predicts that drug S
treats disease O because S resembles another drug that treats O, there is no path to find.
The evidence is the resemblance, and half of that comes from the other drug's edges, which
usually touch neither S nor O. TracIn cannot credit those: for these models, an edge that shares no node and no relation
with the prediction always scores zero.

The results fit. TracIn's top edges at S lead to nodes that resemble O, and those at O to
nodes that resemble S. We also checked whether the two sets are joined by a single edge that
TracIn cannot see. For RotatE on ROBOKOP 35.0% of pairs are, against 34.8% for nodes that are
just as well connected ([details](pilot/tracin.md)).

Paths do matter where there is nothing to copy. We took hidden ROBOKOP edges that RotatE
gets right, asked TracIn for two-step paths, and then trained RotatE again without the best
of them. For comparison we trained it without as many other top edges.

| Closest node to copy from | TracIn returns a path | Change in MRR without the paths | Without as many other top edges |
|---|---|---|---|
| None | 36% | −0.21 | −0.04 |
| Similarity under 0.1 | 23% | −0.13 | −0.08 |
| 0.3 to 0.7 | 8% | −0.12 | −0.14 |
| Over 0.9 | 0.4% | −0.03 | −0.03 |

With a nearly identical node to copy from, TracIn almost never returns a path, and the paths
matter no more than other edges. With nothing to copy, it returns them more often than
chance, and RotatE depends on them. Even there, most of the paths only say what the two ends
have in common, such as both occurring in the cytosol. They do not lead from one to the other
([details](pilot/tracin-paths.md)).

So for most predictions, a more useful explanation is a list of the similar nodes behind it,
and what they share. A path is worth looking for only when there is no similar node.

## 7. How should you judge a link predictor on a graph like this?

- **Report copying beside it.** It needs no training, and a model is only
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
> same model scored 0.57 on that set and 0.25 on the other
> ([how we know](pilot/false-edges.md#2-hidden-edges-must-not-be-protected)).

## What we do not know

- **Why random directions are easier to describe in a GAT** than in DistMult.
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
- ogbl-biokg's raw files hold only the benchmark's training edges. We added back those of its own
  tuning and final sets, then split the whole graph as we did the others. Without them, about 10%
  of the true edges count as wrong answers, and copying scores 0.20 and not 0.42.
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
- [Reading a GAT's last layer](pilot/gat-units.md)
- [What is different about ogbl-biokg](pilot/ogbl-biokg.md)
- [What TracIn's top edges point to](pilot/tracin.md)
- [When TracIn returns paths](pilot/tracin-paths.md)

Figures are drawn by `python -m cleangat.findings`.
