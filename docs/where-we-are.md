# Where we are, from the ground up

> **Warning, 31 December 2026: the scores of trained models here are wrong.** Training leaked which edges were held out. See [the
> summary](summary.md) for what is and is not affected. The models are being rerun.

*For what it all adds up to, read [the summary](summary.md) first, then
[what-we-learned.md](what-we-learned.md).*

*Written 21 December 2026 for a cold read. It assumes nothing from the last
two days. Every term is defined where it first appears and again in the
glossary at the end. The detailed documents it summarises are linked in
section 12.*

---

## 1. The short version

- We trained a graph neural network on ROBOKOP and want to know whether its
  individual internal numbers ("channels") each compute something a person
  can state.
- To find out, AI agents write an explanation for each channel, and we test
  each explanation.
- An earlier attempt at this produced 1,032 explanations that had to be
  thrown away, mostly because the instructions changed while it ran.
- On 20 December we redesigned the process, added controls, and ran a small
  **pilot** of 98 units. On 21 December we ran a **second pass** of 192
  units, most of them fake units of three kinds, to settle what the pilot
  could only hint at.
- **The method works as a measuring instrument.** A fake unit with nothing in
  it beyond node type got no explanation, 48 times out of 48.
- **But a trained channel is no better explained than a random blend of
  channels, or a channel of an untrained network.** On how much of the unit
  the explanation accounts for, the three are indistinguishable.
- **The reason shows up without any labelling.** A layer's 256 channels move
  together so much that they amount to a dozen to a few dozen independent
  directions. A channel is one mix of those, no different in kind from a
  random mix, and much of that structure is there before training.
- So the hypothesis as stated, that individual channels are the
  interpretable thing, is not supported. Section 10 lists what that leaves
  open and what needs your decision.

## 2. The project

**The question.** In language models, people ask what each internal unit
computes. We are asking the same of a graph neural network. The hypothesis is
that the individual channels of a graph attention network (GAT) are
interpretable, one at a time.

**The graph.** ROBOKOP, filtered: 316,952 nodes (genes, chemicals, diseases,
pathways, anatomy and so on), 7.4 million edges of 207 types.

**The model.** A GAT trained to predict missing edges. It has three layers.
Each layer gives every node a new list of 256 numbers, computed from the
node's neighbours.

- A **channel** is one of those 256 positions. "Layer 2, channel 47" is one
  number at every node in the graph.
- A **unit** is one channel at one layer. Three layers of 256 channels is
  **768 units per model**.
- A unit can be strongly positive at some nodes and strongly negative at
  others, and the two ends can mean different things. Each end is called a
  **pole**. We try to explain both.

**What each node starts with.** Two things, both given, not learned: a
SapBERT embedding of the node's name and description (768 numbers summarising
its text), and its Biolink categories. This matters later: the model can read
a node's text.

## 3. Why there are two models

We trained the same network twice, differing in exactly two standard
components:

- **Residual connections.** Each layer *adds* its output to what was there
  before, instead of replacing it.
- **LayerNorm.** After each layer, each node's 256 numbers are rescaled
  against each other.

| Name in the code | What it is | Edge-prediction quality (MRR) |
|---|---|---|
| `residual_layernorm` | has both components | 0.39 |
| `plain` | has neither | 0.33 |

That is all "the residual model" and "the plain model" mean. They are the
same architecture and data with those two switches on or off.

**Why bother.** A recent essay ("Neural Networks Are Already Clean", referred
to in the repo as Paper 18) claims that networks without residual connections
and LayerNorm have messier, less interpretable units. Nobody has tested the
two components in isolation. Ours is small enough to train both ways in a
day. So the project has two goals: explain the units, and see whether the two
models differ in how explainable their units are.

Two models times 768 units is the **1,536 units** the full job would cover.

**One caution that comes up again.** There is one training run of each
model. Any difference between them describes these two runs, not
architectures in general.

## 4. What "labelling a unit" means

A **labeller** is an AI agent. For each unit it is given a **dossier**: a
long document listing the 200 nodes where the unit is highest and the 200
where it is lowest, with names and descriptions, plus statistics.

The labeller writes a **label**, which has two parts for each pole:

- **Text**: one or two sentences. Example from the pilot: "nuclear
  transcription and chromatin machinery, and compounds that inhibit nuclear
  genes".
- **Rule**: the same claim written so a computer can evaluate it at every
  node. Example: "count of neighbours that sit under the GO term
  *nucleoplasm*".

**A rule gives a number at every node, not just yes or no.** A rule is made
of up to three *terms* per pole. A term can be yes-or-no ("is a small
molecule": 1 or 0) or graded ("how many genes affect this node's transport":
0, 1, 2, ...). To turn the rule into a prediction of the unit, each term gets
a weight, fitted to the data, and the weighted terms are added to the average
for the node's type. So the prediction is a continuous number. Six worked
examples, with the real values beside the predicted ones, are in
[pilot/examples.md](pilot/examples.md).

The rule is what gets tested. Rules may only refer to facts about the graph:
a node's type, its source vocabulary, counts of neighbours by edge type, its
degree, its place in the ontology hierarchy, patterns in its name.

**Rules may not use the text embedding.** If they could, any unit could be
"explained" by fitting a formula to the embedding, and every unit would pass.
The cost is that a unit which responds to what a node's text says cannot be
captured by a rule.

## 5. How a label is judged

**Node type is free.** A lot of any unit is just "genes are high, diseases
are low". Every label gets that for nothing. A label is judged only on what
it adds beyond node type.

Three measurements:

1. **Fit ("added R²").** How much of the unit's variation the rule explains,
   beyond what node type explains. 0 means the rule adds nothing; 0.14 means
   it explains another 14% of the variation.
2. **Precision.** Take the 1% of nodes where the unit is strongest. Take the
   nodes the rule ranks highest. What share of the rule's picks are really in
   that top 1%? Picking at random gives 1%.
3. **Replacement.** Put the rule's numbers into the model in place of the
   real unit and see how much the model's behaviour changes. If the model
   behaves the same, the rule captured what the unit does. This is the test
   the whole design exists for.

**Held-out nodes.** The labeller only ever sees half the nodes. Labels are
scored on the other half, so a labeller cannot tune a rule to the answers.

**Verdict.** Each label also carries a one-word summary:

- `feature`: a real graph pattern beyond node type.
- `block`: the pole is one big family of near-identical nodes (for example
  thousands of lipid pathways that differ only in a fatty-acid chain).
- `type`: essentially just node type.
- `text`: a theme in the nodes' own text that no rule can express.
- `mixed`: several unrelated things.
- `unclear`: nothing explains it.

## 6. How we got here

**18 December: the first pass.** Agents labelled 1,032 units. All were
discarded. The instructions were edited 15 times while the pass ran, and on
the same layers the share called `feature` moved by 35 points depending on
which version of the instructions an agent had. Two tool faults also meant
labellers were shown a small, unrepresentative sample of each pole.

**After that, a nine-unit trial** on fixed tooling changed four of eight
verdicts. A new pass was paused before it started.

**20 December: the strategy document.** You wrote down the plan and asked me
to critique it. Two rounds of critique followed: mine, then six further
problems you raised with my revision. The plan was revised each time.

**The main changes from the critique**, each explained in section 7:

- Add fake units as controls.
- Hide from the labeller which model a unit came from.
- Have some units labelled twice.
- Measure how much a unit's text explains.
- Stop trusting a number that the labeller could see while writing the rule.
- Run a small pilot before committing to all 1,536 units.

**20 December, later: built and ran the pilot.** That is everything in
sections 8 and 9.

## 7. The controls, and what each is for

### Null units

A **null unit** is a fake unit mixed in among the real ones. The labeller
does not know it is fake. If fake units get explanations as good as real
ones, the explanations are not telling us about the model. There are two
kinds, and they test different things.

- **Rotated direction.** A random blend of all 256 channels of one layer of a
  trained model. *Tests whether a single channel is special.* If a random
  blend is as explainable as a channel, then perhaps the layer as a whole is
  describable, but individual channels are not the meaningful thing, and the
  hypothesis as stated fails.
- **Random-initialisation channel.** A channel from the same network before
  any training, run over the same graph. *Tests whether training matters.* An
  untrained network still passes numbers along the graph's edges, so its
  channels still reflect node type and neighbour counts. If those are as
  explainable as trained channels, the explanations describe the graph, not
  anything the model learned.

  An untrained channel is not empty. The network's input is the text
  embedding, so before training each channel is a random mix of the text of a
  node and its neighbours, plus a random score for each kind of edge the node
  has. Yes, that means it is largely the text embeddings. What that implies
  for the rule against using text is in
  [pilot/untrained-channels.md](pilot/untrained-channels.md).

- **Type-shuffled channel** (added for the second pass). A real channel with
  its values dealt out again at random among nodes of the same type. It keeps
  the channel's average for each node type and nothing else, so its strongest
  nodes are a random draw with that channel's type bias. *Tests whether
  labellers invent patterns, and whether the scoring rewards nothing.* It
  should get no explanation and score zero.

### Duplicates

Some real units are labelled a second time by a different agent, to see how
much two labellers agree. Half of the second labellers see the same half of
the nodes as the first; half see the other half.

### Blinding

Labellers are not told which model a unit came from or whether it is real.
Units are handed out under shuffled row numbers. Every value is shown
rescaled, because the plain model's channels are about twice as wide and the
raw scale would give it away. At the end of each label the labeller guesses
the model and whether the unit is real, so we can check the blinding worked.

It turned out the blinding was only partial: for most of both passes the
labellers had also been shown, by the app and without anyone intending it,
the messages in which the design was discussed. Section 9.1 and
[pilot/blinding.md](pilot/blinding.md) say what that did and did not affect.

### The text reference

For every unit we also fit a simple formula from the text embedding to the
unit. It is not an explanation. It is a yardstick: it says how much of the
unit is in the nodes' text, which rules are not allowed to use.

### Other scoring changes

- Precision is reported on the held-out half, not the half the labeller saw.
- Precision is also computed inside a node type, so a rule gets no credit for
  merely naming the type.
- Precision is reported at three sizes of "strongest": 0.1%, 1% and 5%.
- A label is also tested with its numbers shuffled onto the wrong nodes. A
  real label has to beat its own shuffle.

## 8. The pilot: what was run

**98 units**, handed out in 13 batches of up to 8:

| What | How many |
|---|---|
| Real channels (11 per layer, per model) | 66 |
| Rotated directions (2 per layer, per model) | 12 |
| Random-initialisation channels (2 per layer, per model) | 12 |
| Duplicates of real channels | 8 |

All labelled by Claude Opus 5.5 agents, four running at a time. Then scored
on the ASHE cluster.

**What went wrong along the way:**

- The first four batches were initially labelled by a different model (Fable
  5.2). Those 32 labels were set aside when two tool faults turned up and
  you decided to use Opus 5.5 throughout. The whole pilot was then relabelled.
- **Tool fault 1.** For the negative pole, the tool that tells a labeller how
  good each part of a rule is always said 0%. This fault was older than the
  pilot. Fixed.
- **Tool fault 2.** A duplicate shown the other half of the nodes printed
  slightly different counts from its neighbours, so a labeller could see it
  was odd. Fixed.
- Opus 5.5's safety filter stopped three batches partway on a biology flag.
  The seven units they had not finished were labelled one agent per unit.
- Your usage limit interrupted the run twice. Agents were resumed where they
  stopped.

## 8a. The second pass: what was run

**192 units**, 21 December, in 24 batches of 8, four agents at a time:

| What | Per model | Total |
|---|---|---|
| Real channels (8 per layer) | 24 | 48 |
| Random blends | 24 | 48 |
| Untrained channels | 24 | 48 |
| Type-shuffled channels | 24 | 48 |

Same guide and same tools as the pilot, so the two can be pooled. Scored so
far on fit and precision; the replacement test has not been run on it.

**What went wrong along the way:**

- **The blinding leak was found during this pass** (section 9.1). Batches 1
  to 21 were labelled with it in place.
- **Batches 22 to 24 were labelled blind, and on a newer model.** Opus 5.6
  was released during the run, and you chose to use it for the last three
  batches. So those 24 units differ from the rest in two ways at once.
- The usage limit interrupted the run once, and the app restarted once. The
  three batches running at the restart were redone from scratch.
- No batch was stopped by the safety filter.

## 9. Results

Sections 9.1 and 9.2 pool the pilot and the second pass. Sections 9.3 to 9.6
are from the pilot alone.

Each result below ends with a link to a page that says exactly what was run,
how the number was calculated, and shows the data behind it.

### 9.1 Did the machinery work? Mostly.

- All 290 labels across the two passes are valid and were scored.
- **Labellers did not overfit.** In the pilot, precision on the nodes they
  never saw (24.9%) matched precision on the nodes they did (24.8%).
- **Labellers could not tell real channels from random blends or untrained
  channels.** In the second pass they guessed "control" for 4 of those 96
  fake units, and for 1 of 48 real channels. Guesses of which model a unit
  came from were at chance in both passes.
- **Blinding was only partial.** For 266 of the 290 labels, the labeller had
  been shown your recent messages to me, word for word, alongside its
  instructions. That is something the app does when a session is in "auto"
  permission mode. So those labellers knew what *kinds* of fake unit existed.
  They did not know which unit was which, and their guesses show they could
  not work it out. The last 24 units were labelled with that switched off.

Detail: [pilot/blinding.md](pilot/blinding.md).

### 9.2 Are real channels more explainable than fake ones? No.

Medians over units, both passes pooled. Rows are kinds of unit, columns are
models.

**How much the label explains beyond node type (added R²; higher is
better):**

| Kind of unit | Model with residual + LayerNorm | Plain model | Both |
|---|---|---|---|
| Real channels (114) | 0.07 | 0.08 | 0.08 |
| Random blends of channels (60) | 0.07 | 0.11 | 0.09 |
| Untrained channels (60) | 0.05 | 0.07 | 0.06 |
| Type-shuffled channels (48) | 0.00 | 0.00 | 0.00 |

**How often the label is right about the strongest 1% (precision; chance is
1%):**

| Kind of unit | Model with residual + LayerNorm | Plain model | Both |
|---|---|---|---|
| Real channels (114) | 41% | 42% | 41% |
| Random blends of channels (60) | 26% | 37% | 32% |
| Untrained channels (60) | 34% | 28% | 31% |
| Type-shuffled channels (48) | 0% | 0% | 0% |

What this says:

- **The method can tell something from nothing.** Type-shuffled units got no
  explanation 48 times out of 48 and score zero. Labellers do not invent
  patterns, and the scoring does not reward nothing.
- **On the first measure, real channels are not distinguishable from random
  blends or from untrained channels.** Pick a real channel and a fake one at
  random, and the real one scores higher 47% of the time against blends and
  56% against untrained channels. Neither is distinguishable from 50%.
- **The pilot's hint about untrained channels did not hold.** With 12
  untrained units it looked as if they were explained worse (71%, p = 0.02).
  With 60 that has faded (56%, p = 0.16).
- **On the second measure, real channels have a small edge**, about 10
  points. It goes away when precision is measured inside node types, and
  precision has a known flaw (it depends on how a rule happens to be
  written), so this is weak evidence.
- **It is not a few lucky units.** The distributions overlap across their
  whole range; the plot of every unit is on the linked page.
- Labellers called 47 of the 96 blends and untrained channels in the second
  pass `feature`, against 18 of the 48 real channels.

Detail, with every unit plotted: [pilot/real-against-fake.md](pilot/real-against-fake.md).

### 9.2a Are a unit's strongest nodes different from random nodes?

A new check, run after the pilot, needing no labels. For each unit, compare
the 200 nodes where it is strongest with 200 nodes picked at random, and
with 200 picked at random but matching the same node types.

- **Real channels:** for about a third of poles the strongest 200 are clearly
  more alike than random nodes of the same types. For the other two thirds
  they are not, on text, source or near-duplicate families.
- **Random blends:** the same picture as real channels.
- **Untrained channels:** indistinguishable from random nodes of the same
  types in what they are about.
- **All three kinds** pick nodes that are alike in how *connected* they are,
  untrained channels most of all. That is something a rule can always
  describe, for a real unit or a fake one.

Detail: [pilot/strongest-against-random.md](pilot/strongest-against-random.md).

### 9.2b How many things is a layer doing, and is a channel a special view of them?

Also run after the pilot, and also needing no labels. It reads the model's
activations directly.

- **A layer's 256 channels amount to far fewer independent directions.**
  At layer 3: 12 in the trained plain model, 35 in the trained residual
  model. Untrained, both have 17 to 19.
- **Message passing loses most of them before any training.** The untrained
  models fall from about 62 directions at the input to under 20 by layer 3.
- **Training moves the two models in opposite directions.** The plain model
  collapses further; the residual model recovers.
- **A single channel looks like a random blend of channels.** On how
  selective it is, on whether its strongest nodes have anything in common,
  and on how far it lines up with the layer's main directions, channels and
  random blends give the same numbers, in every layer of every model.
- **The layer's main directions are more coherent than its channels.** Their
  strongest nodes are more alike than a channel's.
- **In the plain model the main directions are lipid families.** The largest
  direction of layer 3 is triglyceride species at one end; the next two are
  cardiolipin pathways.

This is the strongest evidence so far against the hypothesis as stated: it
does not depend on labellers, rules or precision, and it says a channel is
not a privileged way to look at a layer in either model.

Detail, per layer and model: [pilot/directions.md](pilot/directions.md).

### 9.2c Do principal directions label better than channels? No, but rank sorts them.

A third pass ("run3") labelled 168 blind units on Opus 5.6: 96 principal
directions of the trained models (the 16 largest per layer), 24 of the
untrained models (the 4 largest per layer), 24 channels and 24 random
blends. All 168 were labelled, four of them on Opus 5.0 after Opus 5.6's
safeguards stopped them twice.

- Taken together, principal directions label no better than channels: the
  label adds a median 0.14 R² to node type for directions and 0.20 / 0.16
  for channels (plain / residual model). Precision is the same.
- Rank matters a great deal. For the 4 largest directions of a layer the
  label adds a median 0.30 / 0.26; for ranks 9 to 16 it adds 0.08 / 0.10.
  The largest directions are node type and the big redundant families.
- The small directions are not noise: the text embedding explains a further
  0.39 / 0.34 of them after the label.
- The largest directions of an untrained model label as well as those of
  the trained model, rank for rank. They come from the inputs and the
  graph, not from training.

Detail and a plot: [pilot/principal-directions-labelled.md](pilot/principal-directions-labelled.md).
Every direction's label in words: [pilot/principal-labels.md](pilot/principal-labels.md).

### 9.2d Are channels just a rotation of a few real directions? Nearly.

Two label-free tests of that idea, over all nodes.

**How explainability is spread over a basis.** For a fixed linear reference
(node type, or type plus text), the variance-weighted average R² over a
complete orthogonal basis is the same in every basis. So for such a
reference, "do channels explain better than blends on average" has no
content. A basis can only change how unevenly the R² is spread.

- Principal directions spread it very unevenly (standard deviation 0.16 to
  0.30 across a layer).
- In the untrained models, channels spread it exactly as a random orthogonal
  basis does. Their channels are a generic rotation.
- In the trained models, channels are a little more uneven than any of 50
  random bases, in every layer: typically 15 to 20% more, and 65% more in the
  plain model's layer 1 against type and text. They are still far closer to a
  random basis than to the principal directions.
- A channel's R² is largely, not wholly, what its mix of principal
  directions predicts (correlation 0.72 to 0.87 in trained layers, 0.50 in
  the plain model's layer 1).

So for what channels represent, the rotation picture is right to a first
approximation, and training adds a small amount of structure to the channel
basis that an untrained model does not have. Whether the model uses that
basis is a separate question, and the answer is yes (9.2e).

**Do layers share a subspace?** Predicting the 4 largest directions of one
layer from another layer, median R²:

| Comparison | Best single direction | The 4 largest together | 4 random blends | All 256 channels |
|---|---|---|---|---|
| A trained layer from the layer before | 0.36 to 0.46 | 0.68 to 0.86 | 0.14 to 0.29 | 0.91 to 0.99 |
| A trained layer from the same layer untrained | 0.31 to 0.41 | 0.41 to 0.64 | 0.12 to 0.21 | 0.83 to 0.91 |
| The plain model from the residual model | 0.30 to 0.33 | 0.50 to 0.60 | 0.14 to 0.17 | 0.92 to 0.94 |

- Between adjacent layers the individual directions match poorly but the
  subspace mostly carries over. That is why the labels seem to shift from
  layer to layer while the kind of thing labelled stays the same: the axes
  rotate inside a space that largely persists.
- Nearly everything in a layer's largest directions is linearly present
  somewhere in the layer before (0.91 to 0.99).
- Most of what is in a trained layer's largest 4 directions is already
  linearly present in the untrained layer (0.83 to 0.91), but not in its
  largest 4 (0.41 to 0.64). Training mostly re-ranks what is there. For the
  largest 16 the ceiling is about 0.75, so roughly a quarter of that is new.
- The two trained models hold nearly the same things (0.92 to 0.94) and rank
  them differently.

Detail, per layer: [pilot/basis.md](pilot/basis.md).

### 9.2e Does the model use its channel basis, and which directions do predictions rest on?

9.2d is about what channels represent. These two tests are about function.

**Rotation.** After a layer's units are computed, only the ELU acts per
channel; everything downstream is linear and would absorb a rotation. The
test applies the ELU in a rotated basis and rotates back, leaving the model
otherwise unchanged.

**Removal.** Flatten part of a layer to its mean: the 16 largest principal
directions, then separately the other 240.

Change in validation MRR, layers 1 / 2 / 3:

| Intervention | Plain model (0.338 as trained) | Residual + LayerNorm model (0.388) |
|---|---|---|
| Rotate: random | −0.051 / −0.048 / −0.069 | −0.032 / −0.019 / −0.010 |
| Rotate: onto the principal directions | −0.081 / −0.111 / −0.128 | −0.052 / −0.037 / −0.022 |
| Rotate: within the 16 largest | −0.059 / −0.036 / −0.034 | −0.016 / −0.006 / −0.006 |
| Rotate: within the other 240 | −0.042 / −0.040 / −0.070 | −0.031 / −0.028 / −0.009 |
| Remove: the 16 largest | −0.202 / −0.219 / −0.239 | −0.080 / −0.019 / −0.021 |
| Remove: the other 240 | −0.125 / −0.098 / −0.085 | −0.053 / −0.054 / −0.036 |
| Destroy the layer | −0.318 / −0.320 / −0.316 | −0.200 / −0.097 / −0.083 |

- **The basis is used.** A random rotation costs 12 to 22% of what
  destroying the layer costs, in both models. The principal directions are
  the worst basis tried, everywhere.
- **The large directions are not a trend to subtract.** In the plain model,
  removing the 16 largest costs 63 to 75% of the layer's worth. The two
  best-predicted relations, both about lipids, rest on them alone: they lose
  most of their MRR without the 16 largest and nothing without the other
  240. Every other relation needs both parts.
- **The residual model differs by layer.** Layer 1 behaves like the plain
  model. In layers 2 and 3 the small directions matter two to three times as
  much as the large ones, and rotation sensitivity is almost all in the
  small ones. With a residual connection, later layers add detail to what
  layer 1 already put in the running state.

This revises 9.2d. "Channels are an arbitrary rotation" holds for what they
represent, which the large directions dominate, and not for what the model
does. The large directions are inherited, describable, and what the easy,
popular relations rest on. The small ones are where labels and references
barely reach, and where the other relations get much of their score.

Detail and caveats: [pilot/rotation.md](pilot/rotation.md).

### 9.2f What a second seed and a no-text run show

Four more training runs, each identical to one of the first two except for
one thing: a different random seed, or node features with no text in them.
For the no-text runs each node's SapBERT embedding is replaced by a fixed
random vector. Category flags and edges are kept. The vector still tells
nodes apart, so a model can memorise a node; it loses what the text says
about which nodes are alike.

Best validation MRR:

| Model | First seed | Second seed | No text |
|---|---|---|---|
| Plain | 0.338 (epoch 5) | 0.306 (epoch 5) | 0.267 (epoch 3) |
| Residual + LayerNorm | 0.388 (epoch 12) | 0.399 (epoch 18, flat from 8) | 0.297 (epoch 2) |

**A second seed gives the same kind of layer, a largely shared space, and a
different basis.**

- Layer statistics repeat almost exactly: 28 / 17 / 12 effective directions
  in the plain model against 30 / 17 / 11, and 36 / 31 / 35 in the residual
  model against 33 / 31 / 35. The difference between the two architectures
  is not a seed effect.
- One run's 16 largest directions, taken together, predict the other's at
  0.61 to 0.70. The best single direction manages 0.24 to 0.33.
- A whole layer predicts a channel of the other run at 0.72 to 0.90.
- Channels do not pair up. For a channel of one run, the best-matching
  channel of the other run does no better than the best of a random set of
  axes in the other run's layer (0.16 to 0.40 against 0.15 to 0.37).

Put with 9.2e: each run uses its channel basis, and each run has a different
one. What training finds reproducibly is the space, not the axes. A channel
has no counterpart in another run, which is a second reason a per-channel
label is not a finding about the model.

**Without text the score drops by about a quarter and the large structure
stays.**

- The largest directions of the no-text models are the same things as
  before: the cardiolipin and triacylglycerol pathway series, triacylglycerol
  and phospholipid species, anatomy. That structure comes from the graph,
  not from the text.
- The layers are, if anything, lower-dimensional: the plain model's layer 3
  has 7 effective directions, with 92% of its variation in the 16 largest.
- The real text embedding still explains much of these layers although the
  model never saw it: type and text together explain 0.36 / 0.58 / 0.66 of
  the plain no-text layers (0.69 / 0.70 / 0.67 with text). The graph carries
  much of what the text says.
- The with-text and no-text models differ most at layer 1 and converge with
  depth in the plain model. By layer 3 the no-text model predicts a channel
  of the with-text model at 0.82, where a second seed manages 0.90. In the
  residual model they stay further apart (0.54 against 0.74), as expected
  when the input is carried forward by the residual connection.

So the text is not where the big structure comes from. It contributes about
a quarter of the score and most of layer 1; deeper in, the graph's own
neighbourhoods produce nearly the same layer.

Detail, per layer: [pilot/runs.md](pilot/runs.md).

Every rule the labellers wrote, with its scores and whether it uses
connectedness, named biology or both, is tabulated by kind of unit in
[pilot/rule-kinds.md](pilot/rule-kinds.md).

### 9.2g What can "already clean" mean here? Two label-free tests

In an image network the inputs and the neurons are different things. Here
the instances are nodes, and a unit's value at a node is built from the
node's neighbours. A unit's strongest nodes are a region of the graph, a
label describes the region, and regions can be described before training.
Two readings of "clean" get round that, and both were tested without labels.

**Edges as instances: does a unit serve few relations?** Relation type is a
label from outside the model.

- Which directions a relation needs follows how easy it is. In the plain
  model's layer 3 the two lipid relations rest on the 4 largest directions
  and nothing else. Relations between genes, processes and classes rest
  mostly on directions 5 to 64. `expressed_in` needs the smallest most.
- The channel basis is not clean in this sense. Removing layer 3's units one
  at a time, a relation's sensitivity is spread over 104 (plain) and 119
  (residual) of 256 channels, against 135 and 142 for a random basis. The
  small difference is no more than channels' uneven sizes account for.
- A unit matters to 15 to 17 of 28 relations in every basis tried: channels,
  random, and principal directions.
- A finer label gives the same answer. With each relation split by the node
  types at its ends (39 groups), a channel matters to 21 to 22 of them and a
  random direction to 23 to 24.
- In the residual model layer 3 hardly matters to any relation. Its relation
  structure is set in layer 1, which needs the cluster to test.

**What training adds that a second seed also finds.** Each trained layer
split into three parts that add up to it:

| Model | Layer | There before training | New, shared with the second seed | New, this seed's own |
|---|---|---|---|---|
| Plain | 1 | 70% | 16% | 14% |
| Plain | 2 | 75% | 12% | 13% |
| Plain | 3 | 74% | 18% | 8% |
| Residual | 1 | 67% | 15% | 18% |
| Residual | 2 | 63% | 15% | 22% |
| Residual | 3 | 63% | 16% | 21% |

- "There before" is what the same untrained layer predicts linearly. Against
  a stricter reference (node type, text and all untrained layers) the shared
  part falls to 3 to 7%.
- The shared part has almost no directions of any size. Counting those that
  hold more than 1% of a layer: 1, 2 and 3 in the plain model's three layers;
  0, 0 and 1 in the residual model's. Seven in all. The rest is spread thin
  over 8 to 47 directions.
- The large ones are splits inside the lipid families: cardiolipin pathways
  against triacylglycerol pathways, or cardiolipin pathways against each
  other by chain name. Training's reproducible, visible addition is finer
  separation inside the families that already dominated the untrained layer.
- The part specific to one seed does real work. In the plain model's layer 3
  it is 7 to 8% of the variation and removing it costs 0.083 of the 0.338
  MRR. Each run relies on structure another run does not reproduce.

**So:** neither reading yields a set of units worth a labelling pass. What is
reproducible is a subspace, small in every direction but a handful, and the
handful re-describes the lipid families. The clearest structure found is by
relation: easy, redundant relations rest on the largest few directions, the
harder ones on the middle and the tail.

Limits: one untrained model per architecture defines "before"; "present"
means linearly present; two seeds; the outside labels tried are relation and
endpoint type; only layer 3 was tested one unit at a time.

Reading of both tests: [pilot/clean.md](pilot/clean.md). Tables:
[pilot/relations.md](pilot/relations.md), [pilot/stable.md](pilot/stable.md).

### 9.2h Merging identical nodes and retraining

One set of 11,527 lipid chemicals has exactly the same edges, and there are
7,204 smaller sets like it. Each was merged into one node (316,952 nodes to
240,402; [pilot/merged-graph.md](pilot/merged-graph.md)) and both
architectures were retrained with the first runs' settings.

Validation MRR. "Untouched edges" are those whose two ends merging left
alone, which is the same kind of edge in both graphs.

| Model | Graph | All validation edges | Untouched edges | Edges with a merged end | Share of edges untouched |
|---|---|---|---|---|---|
| Plain | Original | 0.338 | 0.249 | 0.846 | 85% |
| Plain | Merged | 0.233 | 0.231 | 0.421 | 99% |
| Residual + LayerNorm | Original | 0.388 | 0.298 | 0.900 | 85% |
| Residual + LayerNorm | Merged | 0.308 | 0.305 | 0.576 | 99% |

- **The headline score was inflated by the copies.** In the original graph
  15% of validation edges had a merged end, and the models scored 0.85 to
  0.90 on them. Take those away and the original models score 0.25 and 0.30,
  about what the merged-graph models score on everything.
- **Merging did not make the models better or worse at the rest.** On
  untouched edges the plain model goes from 0.249 to 0.231 and the residual
  model from 0.298 to 0.305.
- **The layers hardly change.** Effective directions at layer 3 go from 12 to
  16 in the plain model and 35 to 38 in the residual model. Node type and
  text explain slightly more of every layer. The copies were not what made
  the layers low-dimensional.
- **The lipid pathway series still lead.** They are near-copies, not exact
  ones, so merging left them (pathways fell 8%). Cardiolipin and
  triacylglycerol pathways are still one end of the largest direction in
  most layers of both models. What is gone is the lipid chemicals.
- **The lipid relations lean less on the largest directions.** Removing the 4
  largest from the plain model's layer 3 cost 0.136 of MRR before and costs
  0.063 now; the other bands cost the same as before.
- **Channels are no more relation-selective.** A relation is still spread
  over about 100 to 125 channels and a channel still matters to more than
  half the relations.

Limits: one seed per model on the merged graph, so there is no seed-stable
split for it; untouched edges are the same kind of edge in both graphs but
not the same sample, and their candidates differ; the plain run was trained
on the training session's version of the code, which differs only in what it
reports.

Detail: [pilot/merged-runs.md](pilot/merged-runs.md).

### 9.3 Do two labellers agree? Moderately.

A rule can be run at every node to give a column of numbers. Two labellers'
rules for the same unit give two columns, and the correlation between them
says whether they pick out the same nodes.

On the 8 duplicated units that correlation is about 0.7 to 0.75 on average,
ranging from 0.41 to 0.97. In words, the two labellers described the same
thing in all eight cases; where the number is low, they turned the same idea
into different rules. Eight pairs is too few to say more.

Detail, with a scatter plot for each pair and what each labeller wrote:
[pilot/duplicates.md](pilot/duplicates.md).

### 9.4 How much is in the text? A lot.

The text yardstick explains about 60% of a typical unit. The labels explain
about 30%. This holds for every one of the 98 units, fake ones included.

So roughly half of what these units do, that we can account for at all, is
in the nodes' text and out of reach of any rule.

Detail: [pilot/text-reference.md](pilot/text-reference.md).

### 9.5 Do the labels describe what the model uses? Partly.

Replacement test, real channels only:

- A single unit barely affects the model. Switching one off changes its
  predictions very slightly. This was already known.
- **57 of 66 labels beat their own shuffle.** A shuffle takes the label's
  predicted values and reassigns them at random among nodes of the same
  type: same values, wrong nodes. If the real label is no better than that,
  its rule was not picking out nodes the model cares about. Most labels are
  better, **but only by about 10%.**
- **A label recovers about a quarter** of what its unit contributes. Node
  type alone recovers a sixth to a tenth.

Detail: [pilot/replacement.md](pilot/replacement.md).

### 9.6 Other things that showed up

- **Rules describe broad groups, not the extremes.** Precision is 4% against
  the strongest 0.1% of nodes, 25% against 1% and 50% against 5%.
- **A few lipid families dominate.** The same large families of near-identical
  lipid pathways and lipid species turn up as a pole in a large share of
  units. Labellers mostly had to pick them out by patterns in their names.
- **Some units are flat at the top.** In three units about 7,000 nodes sit at
  nearly the same value, so "the strongest 1%" is an arbitrary 1,589 of them
  and no rule can score well. Precision is the wrong measure there.

### 9.7 Does a plain similarity lookup do as well as the GAT? In aggregate, yes.

Per-relation MRR follows whether a held-out edge has a look-alike in training
([relation-scores](pilot/relation-scores.md), [no-twins](pilot/no-twins.md)).
If that is what the GAT does, a method that only looks up look-alikes should
score about the same. It does. Full page:
[pilot/similarity-baseline.md](pilot/similarity-baseline.md).

**The method.** No model, no training. To answer `(h, r, ?)`, find the nodes
whose training neighbourhood overlaps `h`'s by at least X (the Jaccard
overlap used for twins) and score each candidate by the look-alikes that have
that edge. Ranked on the same 369,519 validation edges against the same
candidates as the GAT, ties broken at random.

| Method | Edge-averaged MRR | Edge-averaged, lipid set aside | Relation-averaged MRR | Hits at 1 | Hits at 10 |
|---|---|---|---|---|---|
| GAT, residual + LayerNorm, epoch 12 | 0.386 | 0.292 | 0.239 | 0.328 | 0.498 |
| Similarity, summed squared overlap, X = 0.1 | 0.394 | 0.318 | 0.221 | 0.361 | 0.455 |
| Similarity, summed squared overlap, X = 0.05 | 0.391 | 0.315 | 0.239 | 0.357 | 0.454 |

- **Aggregate: level, the baseline a little ahead.** The gap is within the
  0.01 that separates two seeds of the GAT. On the test split, at the setting
  chosen on validation: 0.393 against the GAT's 0.385.
- **The yes-or-no rule does not rank.** "Give the node all its look-alikes'
  edges" scores at most 0.126 as a ranking, and as a rule for adding edges its
  best precision is under 8%. The support has to be graded: how many
  look-alikes, weighted by how alike.
- **By relation they differ.** The baseline is ahead by more than 0.02 in
  38 of 76 relations (49% of edges), the GAT in 20 (26%). The baseline
  leads on the large association relations (`actively_involved_in`,
  `expressed_in`, `located_in`, `has_phenotype`). The GAT leads on hierarchy
  and process relations (`subclass_of`, `precedes`, `has_input`, `has_output`,
  `has_part`, `disease_has_basis_in`).
- **What likeness cannot explain is 4.5% of queries.** For these, no node
  that shares anything with the query's node has the edge, so no lookup of
  this kind can find it. The GAT scores 0.562 on them (chance 0.008); they are
  6.5% of its total score, and mostly `subclass_of`, `related_to`, `has_part`
  and `precedes`. On the other 95.5% the baseline is ahead, 0.412 to 0.377.
- **Each catches what the other misses.** 11% of queries are in the baseline's
  first ten and not the GAT's; 15% the reverse. A combination should beat
  either. Not tested.

What it means: most of the GAT's score is likeness, and a lookup gets that
part slightly better than the GAT does. The GAT's own contribution is a few
percent of queries on ontology-like relations. What it uses there is not
tested; node text is the obvious candidate. Limits: one GAT run and seed,
sampled candidates, one definition of likeness.
### 9.8 Is it a ROBOKOP problem? The mechanism is general; the size of it is not.

The look-alike analysis was repeated on four graphs built by other people,
each converted to this project's input format with random node vectors and
trained with the same GAT: Hetionet, ogbl-biokg and PrimeKG (biomedical) and
FB15k-237 (Freebase). PrimeKG was added on 30 December 2026 from a local copy.
Its successor OptimusKG was planned and is waiting: it is published only on
Harvard Dataverse, which was down (it expects to be back by 4 January 2027).

- **Every graph shows the mechanism.** A held-out edge is predicted better the
  closer its best look-alike in training.
- **A relation's MRR follows its share of held-out edges with a look-alike in
  every graph but PrimeKG** (rank correlation 0.81 ROBOKOP, 0.79 Hetionet, 0.66
  ogbl-biokg, 0.53 FB15k-237), not its size (0.34, 0.18 and -0.12; in
  ogbl-biokg size and look-alike share cannot be told apart). In PrimeKG it is
  -0.05: the GAT scores 0.57 and 0.40 on the two relations that hold 71% of the
  edges and 0.04 on the rest.
- **How much of the score it accounts for depends on the graph.** Held-out
  edges with a look-alike: 45% in ROBOKOP, 41% in Hetionet, 59% in ogbl-biokg,
  78% in PrimeKG, 7% in FB15k-237. MRR on the edges without one is 48%, 60%,
  40%, 11% and 93% of the headline.
- **ROBOKOP has the most extreme redundancy, but it is not alone.** 16% of its
  nodes have 1,000 or more look-alikes, against 4% in PrimeKG and almost none elsewhere, and a
  fifth of its held-out edges have a look-alike that is 80% the same, where
  MRR is above 0.8. ogbl-biokg comes close in another way: its largest family
  is 21,941 Gene Ontology terms (ROBOKOP 28,810, PrimeKG 9,885, Hetionet 295, FB15k-237
  673). FB15k-237, the one graph that is not biomedical, has far fewer edges
  with a look-alike than the other four.
- **Hetionet looks like ROBOKOP without the lipid block.** There the plain
  similarity baseline beats the GAT, 0.28 against 0.20. It does on PrimeKG
  too, 0.43 against 0.36.
- **Without text, ROBOKOP looks like Hetionet.** The ROBOKOP model trained on
  random vectors scores 0.30 against 0.39, and 0.11 against 0.19 on edges
  without a look-alike (Hetionet: 0.12). Proportionally, text helps most where there
  is no look-alike to copy. Without it the similarity baseline (0.37) is ahead of
  the GAT on ROBOKOP too.
- **FB15k-237 is the other end**: built so that held-out edges cannot be read
  off a near-copy, and the GAT is well ahead of the similarity baseline, 0.39
  against 0.26.
- **This project's MRRs are not comparable with published ones.** Trained as
  for ROBOKOP, the model scores 0.03 on FB15k-237 against every entity and
  0.38 against the relation's own nodes, because training only uses negatives
  of the relation's own kind. With negatives from all entities it scores 0.26,
  beside R-GCN's published 0.25, so the encoder itself is sound.

Detail: [pilot/other-graphs.md](pilot/other-graphs.md).
### 9.9 Is the dependence on look-alikes the GAT's? No, but the GAT uses them poorly.

Background, from [what the validation MRR averages over](pilot/relation-scores.md)
and [training without twins](pilot/no-twins.md): how well the GAT predicts a
held-out edge follows whether some other node already has that edge in
training and has a similar training neighbourhood (a **twin** when the two
neighbourhoods overlap by half or more). A relation's score follows its share
of such edges and not its size.

To see whether that is the GAT's doing, six other models were trained on the
same edges with the same negatives and ranked on the same test edges against
the same candidates. Test MRR, one seed each:

| Model | What it reads | All edges | Edges without a twin | Rank correlation of relation MRR with twin share |
|---|---|---|---|---|
| GAT, plain | text, categories, neighbours | 0.331 | 0.155 | 0.82 |
| GAT, residual + LayerNorm | text, categories, neighbours | 0.385 | 0.199 | 0.82 |
| R-GCN in place of the GAT layers | text, categories, neighbours | 0.371 | 0.211 | 0.83 |
| The GAT's scorer alone | text and categories, no graph | 0.328 | 0.152 | 0.82 |
| node2vec, then the GAT's scorer | a frozen vector from random walks | 0.258 | 0.099 | 0.89 |
| RotatE | a free vector per node | 0.454 | 0.252 | 0.87 |
| DistMult | a free vector per node | 0.543 | 0.329 | 0.87 |
| Free vectors under the GAT's scorer | a free vector per node | 0.483 | 0.248 | 0.89 |

- **Every model depends on likeness the same way.** Relation MRR follows twin
  share (0.82 to 0.89) and not relation size (0.11 to 0.34), and per-edge MRR
  rises with the overlap of the closest look-alike for all of them.
- **A model that reads no graph shows it too.** The scorer on text and
  categories alone matches the plain GAT. Nodes with look-alike neighbourhoods
  have look-alike text.
- **Plain embedding models beat both GATs**, overall and on edges without a
  twin. Their lead is on edges with a partial look-alike (20 to 50% overlap).
  Where an edge has next to none, every model is at 0.09 to 0.19.
- **The shortfall is not in the kind of layer or the scorer.** An R-GCN layer
  in place of the GAT layer gives about the same score, and so does
  DistMult's score in place of the GAT's own (0.390 against 0.386,
  validation).
- **Free vectors under the GAT's scorer beat it by 0.10 only at a higher
  learning rate** (0.01; the GAT had 0.001). At 0.001 they score 0.360 on
  validation, below the GAT's 0.386, unless they start very small (0.490).
  Corrected 30 December 2026; section 9.11 has the details.
- **Some large relations the GAT cannot do, DistMult can**: `has_adverse_event`
  0.51 against 0.08, `causes` 0.49 against 0.10, `expressed_in` 0.84 against
  0.23. The GAT is ahead on hierarchy-like relations such as `subclass_of`
  (0.64 against 0.43), which text helps with.
- **`regulates` is near chance for every model** (0.02 to 0.06, with 244,000
  training edges). That is not the GAT's fault.
- Limits: one seed each; the embedding models got the GAT's 4 negatives per
  positive and 50 epochs, less than they are usually given; ranks are against
  999 sampled candidates. Free vectors cannot predict for a node not seen in
  training, which is what an encoder over text is for; no test node here is
  unseen.

Detail: [pilot/other-models.md](pilot/other-models.md).

### 9.10 Is it the look-alike structure? For the lookup yes; for the GAT only a little.

Full page: [pilot/graph-surgery.md](pilot/graph-surgery.md).

**What was run.** Two graphs were each changed to look like the other, and
the GAT's lead over the similarity lookup measured on the same edges each
time.

- FB15k-237 with near-copies of nodes added (each carrying 90% of its
  source's edges), at four doses and in two kinds: copies that also get the
  source's held-out edges as training edges ("twins"), and copies that get
  training edges only ("bystanders").
- ROBOKOP with look-alikes thinned out until it has fewer twins than
  FB15k-237, with the lookup run on the thinned graphs for the first time.
- In the trained ROBOKOP GAT, how much of a node's two-step attention
  lands on its own twins.

![GAT and lookup MRR against the share of FB15k-237 nodes cloned](pilot/figures/graph-surgery-clone-gap.png)

Left: twins. Right: bystanders. Top: all 17,535 original validation edges.
Bottom: edges with no twin in that variant. The number above each pair is
GAT minus lookup.

**What came out.**

- **Twins added to FB15k-237 erase the GAT's lead.** At ROBOKOP's share of
  twins (45% of validation edges) it is 0.387 against 0.398, from 0.390
  against 0.263.
- **The lookup does the moving** (0.26 to 0.75 across the doses). The GAT
  does not use the added twins and slips from 0.390 to 0.354.
- **Copies hurt the GAT where they cannot help.** Bystanders leave the
  lookup at 0.26 and take the GAT from 0.390 to 0.299. The loss is on edges
  with a partial look-alike.
- **Thinning ROBOKOP opens no such gap.** With 4.7% of edges left with a
  twin, the GAT with text leads the lookup by 0.028, and 0.020 of that was
  there on those edges before thinning. With fixed random vectors, as on
  FB15k-237, the GAT is 0.028 behind.
- **Thinning helps the GAT a little**: about 0.02 on the same edges without
  text, under 0.01 with.
- **Nodes in the big families hear mostly from their copies**: 58% of
  two-step attention for nodes with 1,000 or more twins, 50% from the graph
  alone.

So the twins explain why the lookup matches the GAT on ROBOKOP. They do not
explain why the GAT is weak on the rest of ROBOKOP. Not checked: why
bystander copies hurt, why the GAT cannot use a clone twin, and whether a
free-vector model behaves the same.

### 9.11 Why does DistMult win? Free vectors, started small, scored by a product.

DistMult beats the GAT and the similarity lookup on all five graphs, and
RotatE on all but PrimeKG, where the two are level (0.565 and 0.569). That tie
comes from storing PrimeKG's undirected edges one way: with true edges stored
the other way removed from the wrong answers it is 0.675 against 0.602. The
same correction moves no score on the other four graphs by more than 0.006
([what we learned](what-we-learned.md), section 6).
What our DistMult is: one free vector of 256 numbers per node and per
relation, scored by `sum of e_s * w_r * e_o`, trained with the GAT's loss and
negatives on all 6.65 million training edges of the filtered ROBOKOP for 50
epochs, 90 seconds each on 16 CPU cores. It is cheap because negatives and
ranking candidates are sampled; it has not been run on the unfiltered graph
(5.1 million nodes, 91 million edges) or with full ranking.

Each explanation was tested by changing one thing. ROBOKOP validation MRR,
every validation edge:

| Model | Learning rate 0.001 | 0.01 |
|---|---|---|
| Free vector + text per node, small start, product score, no layers | 0.562 | |
| DistMult (free vector, small start, product score) | 0.543 | 0.520 |
| GAT over free vectors + text, small start, product score | 0.531 | |
| Free vector + text, large start, product score, no layers | 0.511 | |
| Free vectors, small start, MLP scorer | 0.490 | 0.506 |
| GAT over free vectors + text, large start, MLP scorer | 0.464 | |
| GAT over text, product score | 0.390 | |
| GAT over text, MLP scorer | 0.386 | |
| DistMult from a large start | 0.382 | |
| GAT over free vectors, no text, large start, MLP scorer | 0.361 | |
| Free vectors, large start, MLP scorer | 0.360 | 0.484 |

Blank: not run. No GAT was tried at a second rate.

"Small start" is PyTorch Geometric's draw for DistMult's vectors, about 400
times smaller than PyTorch's default for an embedding table ("large"). Runs
with no layers had 50 epochs and the GATs 20; each is at its best epoch.

- **A free vector per node, started small, is the main thing.** Scored by
  the product, it takes the GAT from 0.386 to 0.531 with its layers in place.
  The plain GAT does not fit its training edges: ranked like held-out edges they score
  0.40, against 0.78 for DistMult. Models order the same way on training
  edges as on held-out ones.
- **The start matters as much as the vector.** At a rate of 0.001 a small
  start is worth 0.16 under the product and 0.13 under the MLP, and from a
  large start neither beats the plain GAT. A rate of 0.01 makes up most of it
  for the MLP.
- **The product score beats the MLP by 0.05 at the same rate** from a small
  start (0.04 with each at its better rate), and by 0.02 from a large one.
- **Message passing over free vectors does not help on any of the three
  graphs tested.** It costs 0.06 to 0.09 on FB15k-237 and Hetionet. On
  ROBOKOP it is 0.531 against 0.562 without layers, but the no-layer model
  had 50 epochs and the layered one 20; at epoch 20 the no-layer model was at
  0.545 on the validation sample against the layered one's best of 0.530, so
  about half the gap is training length and the rest is close to seed noise.
  Layers do help on the 2% of edges with no stand-in (0.60 against 0.49).
- **Not the reason:** symmetry or our ranking (removing the candidates a
  symmetric score must get wrong moves DistMult by 0.003), training budget
  (it passes the GAT's best in its third epoch), size (32 numbers per node
  match the GAT's 256), or a better sense of likeness (a lookup over the
  GAT's own vectors scores 0.416, above the GAT).
- **The best model here keeps the text.** A free vector added to the node's
  text, with no layers, scores 0.562 on validation and test, and 0.49 on
  edges with no stand-in, where DistMult scores 0.16 and the GAT 0.65.
- Limits: one seed per run; two GAT seeds differ by about 0.01. The GATs had
  one learning rate and the free-vector models two.

Detail: [pilot/distmult.md](pilot/distmult.md).

### 9.12 Can DistMult's vectors be read? Open: the clean model has not been labelled.

Full page: [pilot/distmult-vectors.md](pilot/distmult-vectors.md). Everything here
is from a DistMult retrained without the training leak (validation MRR 0.245;
the leaky one scored 0.540), except where it says leaky.

**Why we looked.** A GAT channel was no easier to describe than a random mixture of
channels. DistMult scores an edge position by position, so its 256 positions
are units the model itself uses, and might be easier to read.

**What this does not settle.** Interpretability is decided here by blind labels scored
on held-out nodes. That was done only for 40 units of the leaky model, and no
kind of unit was clearly better than its control. Everything below on the clean
model is a label-free screen. "Named sets" are groups we made with a script:
98% of them are "every node joined to node X by relation R". They are training
edges, which DistMult was trained to reproduce, so overlapping one is weak
evidence of meaning.

**What we did with single positions.** We mixed positions together to see whether
the model depends on them, counted how many each prediction is spread over, and
compared each position's strongest nodes with those 17,679 groups. Random directions carrying the same scores were the control. We
trained two more runs to see whether the same positions come back.

![Best-matching node set for every unit, DistMult and both GATs](pilot/figures/distmult-vectors-concepts.png)

- The model depends on its positions almost completely: mixing them all takes MRR
  from 0.245 to 0.029.
- It does not use them one at a time. A prediction is spread over about 72 of the
  256, against 102 random directions, and removing any one costs at most 0.003.
- 7 of 256 positions match a named set, and 13 random directions do. So single
  positions overlap these groups no more than random mixtures do.
- Another run does not give the same positions. At most 2 of 256 have a close
  partner.
- Relations differ mainly in which positions they weight positively and which
  negatively. Keeping only the signs of the weights gives 0.220.

**What we did with an autoencoder.** We trained it to rewrite each node's vector
from a few of 1,024 or 4,096 learned directions, and measured those directions
the same way. The control was the same autoencoder before training.

- 410 of 1,024 directions match a named set, against 21 before training. Most are
  compounds acting on one target. About 280 come back in another DistMult run.
- The rewritten vectors keep most of the score. With 4,096 directions, 32 per node,
  edges with no lipid score 0.205 against 0.226 for the original vectors. Over
  every edge they score slightly higher than the originals (0.254 against
  0.245), but only because lipid edges do better.
- Nearly every match is a set of nodes sharing one edge, which is what DistMult was
  trained on. This makes the model easier to read; it is not new biology.
- 40 units labelled blind, on the leaky model, agree in direction but are too few
  to settle anything: 4 of 10 autoencoder features could be described well, and
  0 of 10 from the untrained autoencoder.

**What the leak had changed.** At the same training length it nearly doubled the
score and left these measures of the vectors almost the same. The exception is
that leaky vectors lose much more of their score when rewritten.

Not known: whether an autoencoder on a GAT layer would do as well, why rewriting
helps on lipid edges and hurts elsewhere, and what the unmatched directions are. The GAT channels it
was compared with come from the leaky GATs.

## 10. Where this leaves the project, and what needs deciding

**What now looks settled:**

- Individual channels are not a privileged thing to describe in these
  models. Three independent lines agree: random blends are explained as well
  as channels (9.2); channels look like random blends in selectivity and in
  what their strongest nodes share (9.2b); and a layer has far fewer
  independent directions than channels (9.2b).
- That is not the same as the channel basis being unused. Applying a layer's
  nonlinearity in a rotated basis costs 12 to 22% of the layer's worth in
  both models (9.2e).
- The few large directions are what we can describe, and they carry the
  easy, popular relations: the lipid relations rest on them alone. Most
  other relations also need the many small directions, which labels and
  references barely reach (9.2e).
- Much of what can be explained is there before training (9.2, and
  [pilot/untrained-channels.md](pilot/untrained-channels.md)).
- The labelling method itself is sound as an instrument: it finds nothing
  where there is nothing (9.2), and independent labellers describe the same
  thing (9.3).
- Redefining the unit does not rescue the hypothesis (9.2g). Channels are not
  relation-selective, in the last layer at least. What two seeds share and
  training adds is 12 to 18% of a layer with at most three directions of any
  size, and those are splits inside the lipid families.

**What needs your decision:**

1. **Whether to label all 1,536 channels at all.** The case for it was that
   channels are the unit of meaning. That case is now weak. The pilot and the
   second pass together ran into your usage limit three times for 290 units.
2. **What to do now that directions have been labelled (9.2c).** Switching
   from channels to principal directions did not make units more
   explainable. The largest few per layer are coarse and are there before
   training; the rest follow the text. The open question is what training
   adds, which means comparing trained with untrained directions directly,
   not labelling more units.
3. **What the comparison between the two models should be.** The clearest
   difference found so far needs no labels: after training, the plain model's
   last layer has 12 independent directions and the residual model's has 35.
   One training run of each is still the limit on what can be claimed.
4. **What to do about text.** About 60% of a unit is a simple function of the
   node's own text, which rules cannot use. Any count of "explained" units
   mostly measures how structural a unit is.
5. **How precision should be scored.** As defined it depends on how a rule
   is written, and it is meaningless for units that are flat at the top.
   Fit has neither problem. Precision needs redefining before it is used as a
   gate again.
6. **Rulings the labellers asked for:** whether a list of gene names or a
   pattern over lipid chain names counts as an explanation, and which wins
   when a term improves fit but wrecks precision.
7. **Whether to run the replacement test on the second pass.** It needs the
   ASHE cluster. It can only be run on the 48 real channels, so it would not
   bear on real against fake.
8. **Whether the data should change.** A ninth of the nodes are near-identical
   lipid pathways and species. They dominate what the model predicts well and
   what its layers encode. Rebalancing or collapsing them would be a
   different experiment. The inputs for it now exist: merging every set of
   nodes with identical edges takes the graph from 316,952 nodes to 240,402
   ([pilot/merged-graph.md](pilot/merged-graph.md)). Both models have been
   trained on it (9.2h). The pathway series are near-copies and survive it;
   merging those needs a threshold and is the open part of this decision.
9. **Whether to follow up 9.2g.** Three options, none started: a cluster job
   for single-unit removals at layers 1 and 2 and for the second seed; the
   same test on the laptop with edges grouped by whether they have a
   near-twin in training; or nothing further until the lipid families are
   dealt with (item 8). No new labelling pass is recommended.

## 11. Glossary

- **GAT**: graph attention network, the kind of model trained here.
- **Channel**: one of the 256 numbers a layer gives each node.
- **Unit**: one channel at one layer. 768 per model.
- **Pole**: the high end or the low end of a unit.
- **Residual model / `residual_layernorm`**: the model trained with residual
  connections and LayerNorm.
- **Plain model / `plain`**: the same model trained without them.
- **Labeller**: an AI agent that writes an explanation for a unit.
- **Dossier**: the document a labeller reads about one unit.
- **Label**: the explanation: text plus a rule, for each pole.
- **Rule**: a formula over graph facts that gives one number per node.
- **Node type is free**: a label is judged only on what it adds beyond node
  type.
- **Added R²**: how much of a unit the rule explains beyond node type.
- **Precision**: of the nodes a rule ranks highest, the share that are really
  among the unit's strongest 1%.
- **Held-out half**: the half of the nodes a labeller never sees, used for
  scoring.
- **Replacement**: putting a rule's numbers into the model in place of the
  unit, to see whether the model behaves the same.
- **Null unit**: a fake unit used as a control. A **rotated direction** (a
  random blend of real channels), a **random-initialisation channel** (from
  an untrained network), or a **type-shuffled channel** (a real channel with
  its values shuffled among nodes of the same type).
- **Principal direction**: a combination of a layer's channels along which
  nodes vary most. The first is the single biggest pattern in the layer, the
  second the biggest remaining one, and so on.
- **Effective directions**: how many equally important independent
  directions a layer's 256 channels are worth.
- **Duplicate**: a real unit labelled a second time by another agent.
- **Blind store**: the set of units as handed to labellers, with shuffled
  row numbers and nothing to say what each one is.
- **Text reference / text probe**: a formula from a node's text embedding to
  the unit, used as a yardstick.
- **Block**: a large family of near-identical nodes that owns a pole.
- **Pilot**: the 98-unit trial run on 20 December.
- **Second pass**: the 192-unit run on 21 December, three quarters of it fake
  units.
- **ASHE**: the cluster where training and scoring jobs run.

## 12. Where things are

**Documents**, all in `docs/`:

- [results.md](results.md): the model, the graph and the training runs.
- [labelling-guide.md](labelling-guide.md): the instructions labellers read.
- [labelling-strategy.md](labelling-strategy.md): the design, as revised
  after critique. Not revised in light of the results.
- [pilot-results.md](pilot-results.md): the pilot in full detail, with every
  number behind section 9.
- `pilot/`: one page per conclusion in section 9, each with what ran, the
  calculation and a plot. Also [worked examples](pilot/examples.md),
  [what an untrained channel is](pilot/untrained-channels.md),
  [what a layer's channels amount to](pilot/directions.md),
  [whether channels are a rotation of a few directions](pilot/basis.md),
  [whether the loss cares which way channels point](pilot/rotation.md),
  [what the validation MRR averages over](pilot/relation-scores.md),
  [training without twins](pilot/no-twins.md),
  [whether likeness alone does as well as the GAT](pilot/similarity-baseline.md),
  [the same analysis on other graphs](pilot/other-graphs.md),
  [other kinds of model on the same edges](pilot/other-models.md),
  [why DistMult wins](pilot/distmult.md),
  [whether DistMult's vectors can be read](pilot/distmult-vectors.md),
  [what a second seed and a no-text run show](pilot/runs.md),
  [what "already clean" can mean](pilot/clean.md) with its tables for
  [relations](pilot/relations.md) and [seed-stable directions](pilot/stable.md),
  [labelling principal directions](pilot/principal-directions-labelled.md),
  [every rule and what it uses](pilot/rule-kinds.md) and
  [how the blinding held](pilot/blinding.md).
- [replacement-first-look.md](replacement-first-look.md): how the replacement
  test works.

**Code**: branch `labelling`. It has not been pushed. All tests pass.

**Data**, under `data/` and not in git:

- `data/labels/pilot/`: what the labellers read and wrote.
- `data/labels/pilot-key/`: what each unit really was, and the scores.
- `data/labels/pilot-archive/`: the 32 set-aside first-pass labels.
- `data/labels/run2/`, `data/labels/run2-key/`: the same for the second
  pass, with a record of which batch was labelled under which conditions.
- `data/labels/run2-archive/`: 17 labels from three batches that were
  interrupted and then redone.
- `data/directions.json`: the numbers behind the direction analysis.
- `data/similarity/`: the similarity baseline's sweep and per-edge ranks on
  the validation and test splits, and its comparison with the GAT. The
  shards are on Hatteras under `/home/bizon/cleangat/similarity/results/`.
- `data/stable.json`, `data/relations/`: the numbers behind 9.2g.
- `data/gat_inputs_merged_duplicates/`: model inputs for the graph with
  identical nodes merged, with `merge_map.npy` from old node to new.
- `data/runs/*_merged/`, `data/activations/*_merged/`, `data/merged_runs.json`,
  `data/relations_merged/`: the runs on that graph and the numbers behind 9.2h.
