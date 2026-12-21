# Where we are, from the ground up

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
- Yesterday we redesigned the process, added controls, and ran a small
  **pilot**: 98 units, not the full 1,536.
- The pilot worked mechanically. Its main result is uncomfortable: **fake
  channels that should not be explainable got explanations about as good as
  real ones.** The pilot is too small to be sure of that.
- Nothing has been decided since. Section 10 lists what needs your decision.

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

## 9. The pilot: results

Read all of this with one caveat in mind: there were only **6 null units of
each kind per model**. Differences have to be large to show at that size.

Each result below ends with a link to a page that says exactly what was run,
how the number was calculated, and shows the data behind it.

### 9.1 Did the machinery work? Yes.

- All 98 labels are valid and all were scored.
- **Blinding held.** Labellers guessed the model right 49 times out of 98,
  which is exactly chance. No labeller guessed that any unit was fake.
- **Labellers did not overfit.** Precision on the nodes they never saw
  (24.9%) matched precision on the nodes they did (24.8%).

### 9.2 Are real channels more explainable than fake ones? Not visibly.

Two measurements, each as a median over units.

**How much the label explains beyond node type (added R²; higher is
better):**

| | Model with residual + LayerNorm | Plain model |
|---|---|---|
| Real channels | 0.08 | 0.14 |
| Random blends of channels | 0.09 | 0.13 |
| Untrained channels | 0.02 | 0.07 |

**How often the label is right about the strongest 1% (precision; chance is
1%):**

| | Model with residual + LayerNorm | Plain model |
|---|---|---|
| Real channels | 44% | 41% |
| Random blends of channels | 23% | 36% |
| Untrained channels | 38% | 36% |

What this says:

- **Random blends look like real channels** on the first measure. That is
  evidence against a single channel being special.
- **Untrained channels look worse than real ones on the first measure, but
  not on the second.** That hints training adds something an explanation can
  capture, but not something you can see by checking the top 1%.
- **Random blends: no detectable difference at all.** Pick a real channel and
  a blend at random, and the real one scores higher about half the time on
  every measure.
- **Untrained channels: probably worse on the first measure.** A real channel
  beats an untrained one 71% of the time on it (p = 0.02 with both models
  pooled). That is modest evidence from 12 units. On precision there is no
  difference.
- **It is not a few lucky units.** The distributions overlap across their
  whole range; the plot of every unit is on the linked page.
- Labellers called 17 of the 24 fake units `feature`.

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

Every rule the labellers wrote, with its scores and whether it uses
connectedness, named biology or both, is tabulated by kind of unit in
[pilot/rule-kinds.md](pilot/rule-kinds.md).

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

## 10. What needs deciding

Nothing below has been decided.

1. **What to make of fake units being explainable.** Your direction on 21
   December, and where each part stands:
   - *Are the similar averages driven by a few lucky units?* Checked: no.
     See 9.2 and its linked page.
   - *Show examples, with the node values, not only the rules.* Done for six
     units: [pilot/examples.md](pilot/examples.md).
   - *Is picking a unit's strongest nodes different from picking random
     nodes, or random nodes with a type bias?* Checked without labels: see
     9.2a. Whether labellers would write rules for such random sets needs a
     labelling run.
   - *More runs to sort out the statistics.* Not yet run. It needs a decision
     on size, because labelling is what uses your usage limit.
2. **Whether the full 1,536-unit pass should run at all yet.** The pilot's 98
   units ran into your usage limit twice. The full pass, with controls, is
   about 18 times the size.
3. **What to do about text.** If 60% of a unit is in the text and rules
   cannot use it, the share of units called `feature` mostly measures how
   structural a unit is, not how interpretable.
4. **Questions the labellers raised about the rules:**
   - When one part of a rule improves fit but wrecks precision, which wins?
     Labellers went both ways, which adds noise.
   - Is a list of gene names inside a rule allowed? Several of the sharpest
     rules are "compounds linked to JAK1, JAK2, JAK3 or TYK2".
   - How should a unit that is flat at the top be scored?
5. **Thresholds for automatic verdicts.** The pilot was meant to set them.
   They are not set, so every verdict so far is a labeller's own judgement,
   which is what went wrong in the first pass.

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
- **Null unit**: a fake unit used as a control. Either a **rotated
  direction** (a random blend of real channels) or a **random-initialisation
  channel** (from an untrained network).
- **Duplicate**: a real unit labelled a second time by another agent.
- **Blind store**: the set of units as handed to labellers, with shuffled
  row numbers and nothing to say what each one is.
- **Text reference / text probe**: a formula from a node's text embedding to
  the unit, used as a yardstick.
- **Block**: a large family of near-identical nodes that owns a pole.
- **Pilot**: the 98-unit trial run on 20 December.
- **ASHE**: the cluster where training and scoring jobs run.

## 12. Where things are

**Documents**, all in `docs/`:

- [results.md](results.md): the model, the graph and the training runs.
- [labelling-guide.md](labelling-guide.md): the instructions labellers read.
- [labelling-strategy.md](labelling-strategy.md): the design, as revised
  after critique. Not yet revised in light of the pilot.
- [pilot-results.md](pilot-results.md): the pilot in full detail, with every
  number behind section 9.
- `pilot/`: one page per conclusion in section 9, each with what ran, the
  calculation and a plot, plus [worked examples](pilot/examples.md) and
  [what an untrained channel is](pilot/untrained-channels.md).
- [replacement-first-look.md](replacement-first-look.md): how the replacement
  test works.

**Code**: branch `labelling`. It has not been pushed. All tests pass.

**Data**, under `data/` and not in git:

- `data/labels/pilot/`: what the labellers read and wrote.
- `data/labels/pilot-key/`: what each unit really was, and the scores.
- `data/labels/pilot-archive/`: the 32 set-aside first-pass labels.
