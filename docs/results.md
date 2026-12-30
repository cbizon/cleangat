# A GAT link predictor on ROBOKOP: the model, and what it learned

*Status: both training runs finished 18 December 2026. The interpretability
work they exist to support has not started.*

This document is written for someone joining cold. It covers what we built,
why it is shaped the way it is, what it does and does not predict, and what
we can already say about its internals. Reproduction commands are in the
[README](../README.md); the experiment's motivation is in the vault note
"GNN mechanistic interpretability".

---

## 1. Why a GAT at all

The wider project asks a question borrowed from language-model
interpretability: **what do a network's individual units compute?** Not what
information an embedding contains, and not which training examples caused a
prediction, but what function each hidden channel is calculating.

Two things we already do can't answer it:

- **An SAE over node2vec embeddings** reads a representation. node2vec is a
  lookup table. There is no computation to inspect, and its coordinates have
  no privileged basis, which is exactly why a sparse autoencoder is the right
  tool there.
- **TracIn over RotatE** attributes a prediction to training edges. RotatE's
  score is a fixed rotate-then-distance formula and all its knowledge sits in
  the entity vectors. Again, no mechanism.

A graph attention network does compute. Every layer builds a new embedding
for every node out of its neighbours' embeddings, through weights shared
across all nodes. So one channel at one layer is **one fixed function from a
neighbourhood to a number** — a feature detector, applied at 316,952 places.
That is the thing we want to read.

The vocabulary used throughout:

- **Channel**: one dimension of a layer's node embeddings, e.g. layer 2,
  dimension 47. Every node has a value there.
- **Unit**: one (layer, channel) pair. With 3 layers of 256 channels, the
  inventory is **768 units**, and the goal is to explain all of them.
- **Pole**: a unit's activation can be strongly positive or strongly
  negative, and the two can mean different things. Both are in scope.

There are two goals, and they are separate:

1. **Label every unit** — say what each of the 768 computes, and test the
   claim rather than asserting it from a list of top-activating nodes.
2. **Ask whether the architecture changes how readable the units are** — the
   same model trained with and without residual connections and LayerNorm,
   compared on how well its units can be explained. §4.2 covers what those
   components are and why they might bear on the question.

The second goal is why there are two trained models in this document rather
than one, and why the two components sit behind flags instead of being
baked in.

The model exists to be taken apart. That shaped several decisions below in
ways that a model built purely to predict well would not be.

---

## 2. The graph

ROBOKOP Baseline 1.0.5 (build `53b891a4df5cd009`, Biolink 4.4.2, Babel
2026jul22), filtered by a reimplementation of SimplePredictions'
`multi_filter_1` — the same filter set behind the existing TracIn work —
plus a transitive reduction of `subclass_of`, then repeated removal of nodes
with two or fewer distinct neighbours, leaving the 3-core.

| | |
|---|---|
| Nodes | 316,952 |
| Edges | 7,392,256 |
| Edge types | 207 |
| Biolink categories | 50 |

The subclass reduction matters more than it sounds. Ubergraph supplies mostly
the transitive *closure*, linking every class to all of its ancestors up to
the roots. Left in, a single GAT hop would average a chemical together with
roughly 220,000 siblings through "chemical entity", and every channel would
be swamped. After reduction, `subclass_of` is 290,454 of the 7.4M edges.

**Node features are given, not learned.** Each node gets:

- a 768-dim SapBERT `[CLS]` embedding of its name and description
  (`cambridgeltl/SapBERT-from-PubMedBERT-fulltext`, 64-token cap, fp16);
- a 50-dim multi-hot over its Biolink categories.

818 dimensions in total. This is deliberate. With learned node-ID embeddings,
most of the model's knowledge would sit in a lookup table — node2vec again —
and the message-passing layers would only explain how evidence is combined.
With meaningful inputs, more has to be *computed*, so there is more mechanism
to find.

**Splits are over unordered node pairs**, not edges: 5% validation, 5% test,
seed 0. Every edge between the same two nodes, in either direction and of any
type, lands in the same split. Otherwise a held-out `treats` edge could be
read straight off a training `applied_to_treat` edge between the same pair.

| split | edges |
|---|---|
| train | 6,653,118 |
| valid | 369,519 |
| test | 369,619 |

---

## 3. From dump to units

```mermaid
flowchart TD
    A["ROBOKOP Baseline 1.0.5<br/>nodes + edges, KGX"] --> B["robokop_filter<br/>multi_filter_1, subclass reduction, 3-core"]
    B --> C["gat_inputs<br/>arrays in node order"]
    B --> D["text_embeddings<br/>SapBERT CLS, local GPU"]
    C --> E["edges.npz, node_categories.npy<br/>nodes.tsv, edge_types.json"]
    D --> F["text_embeddings.npy<br/>316,952 x 768 fp16"]
    E --> G["train<br/>mini-batch, one H100"]
    F --> G
    G --> H["checkpoints<br/>one per epoch, 16 MB"]
    H --> I["extract<br/>full-neighbourhood forward"]
    I --> J["activations<br/>768 units x 316,952 nodes"]
    J --> K["channel labelling<br/>NOT STARTED"]
```

Everything left of `train` runs locally. ASHE pods have no internet, so the
job loads `.npy` and `.npz` files and nothing else — no JSON parsing, no
downloads, no tokenizer.

---

## 4. The model

### 4.1 What one layer does

A standard GAT layer, for each node, takes a weighted average of its
neighbours' current embeddings, where the weights come from learned
attention, then passes the result through a weight matrix and a
nonlinearity. Ours adds the **edge type** in two places.

```mermaid
flowchart LR
    subgraph N["neighbours of node i"]
        J1["node j1<br/>h_j1"]
        J2["node j2<br/>h_j2"]
        J3["node i itself<br/>self-loop"]
    end
    J1 -- "type r1" --> M["per-edge message<br/>W_src h_j + E_msg(type)"]
    J2 -- "type r2" --> M
    J3 -- "self-loop type" --> M
    J1 -. "type r1" .-> A["attention logit<br/>a · LeakyReLU(W_src h_j + W_dst h_i + E_att(type))"]
    J2 -. "type r2" .-> A
    J3 -.-> A
    A --> S["softmax over i's incoming edges<br/>per head"]
    S --> W["weighted sum<br/>4 heads x 64, concatenated"]
    M --> W
    W --> Z["z_i : this layer's 256 channels at node i"]
```

Two choices here are ours rather than PyG's.

**Edge type enters the message, not only the attention.** PyG's `GATv2Conv`
accepts an edge feature and uses it solely in the attention logit. That would
leave type information reaching a channel only through *which* neighbours
each of the four heads attends to. We add a type embedding to the message as
well, so a channel can distinguish an inhibitor neighbour from an agonist
neighbour directly. `affects:activity:increased` and
`affects:activity:decreased` are separate types, and telling them apart is
precisely the kind of distinction the labelling work is looking for.

**Edges are bidirectional, with the reverse direction as its own type.** 207
forward types, 207 reverse, and one self-loop type gives **415 message
types**. One-way edges would mean a disease never hears from the drugs that
treat it. Sharing a type between the two directions would throw the direction
away. The training edges produce 13,306,236 directed message edges, plus one
self-loop per node so that a node always retains access to its own features —
including the 76 nodes that have no training edge at all.

### 4.2 The two architectures, and why they are the experiment

The second goal of the project, after labelling units, is to ask whether two
standard architectural components change how readable those units are. They
sit behind flags (`--no-residual`, `--no-layernorm`), the input projection
runs in both variants, and nothing else differs, so the two runs isolate
exactly those components.

**A residual connection** means a layer *adds to* the representation rather
than replacing it: `h_k = h_{k-1} + ELU(z_k)` instead of `h_k = ELU(z_k)`.
The running representation — in transformer interpretability, the *residual
stream* — passes through the network largely intact, and each layer writes a
correction into it. Residuals were introduced to make deep networks
trainable, but at three layers that is not why they are here. The GNN-specific
reason is **oversmoothing**: every layer replaces a node's embedding with a
weighted average over its neighbours, and repeated averaging pulls all
embeddings towards each other, washing out what made a node distinctive. A
residual preserves the node's earlier state alongside the averaged one. It is
also why GNNs stay shallow, and so why the circuits we are looking for will
be short.

**LayerNorm**, as used here, normalises each node's 256 channels against each
other: subtract the mean across the channels, divide by their standard
deviation, then apply a learned per-channel gain and bias. It keeps
activations at a comparable scale from layer to layer, which stabilises
training and, incidentally, makes channels comparable to one another — the
plain run's units are twice as wide and its layer-3 range doubles (§9).

#### Why these two, for an interpretability question

The premise of the whole experiment is that a GAT channel has a **privileged
basis**: it is computed by its own row of weights and passed through a
per-dimension nonlinearity, so the coordinate axes mean something, in a way
node2vec's do not. Both components interact with that premise, and not
obviously in one direction.

Arguments that they *hurt* readability:

- **LayerNorm couples channels.** Subtracting the mean over a node's 256
  channels makes every channel's value depend on all the others at that node.
  A unit is then not an independent read-out — "channel 47 is high here" is
  partly a statement about channels 0–255 collectively. That cuts against the
  per-dimension nonlinearity being what gives the basis its meaning.
- **Residuals tie coordinates across layers.** Layer 2's channel 47 is added
  into the same coordinate as layer 1's channel 47. A feature can be built up
  across depth in one coordinate, and a single layer's contribution to it is
  a fragment rather than a thing in itself.

Arguments that they *help*:

- A residual stream gives a **stable basis across depth** — the same
  coordinate means roughly the same thing at every layer, which is exactly
  the property that makes transformer residual streams a tractable object of
  study.
- LayerNorm keeps every unit on a comparable scale, so "strongly activating"
  means the same thing for channel 3 and channel 200, and thresholds transfer
  across units and layers.

Which effect dominates is an empirical question, and the point of running it.

#### Where the question comes from

The claim comes from **[[Paper 18]]** — Nick Cammarata, "Neural Networks Are
Already Clean" (Goodfire essay, 2026,
<https://already-clean.goodfire.com/>). Its argument is that superposition
was over-called: canonical polysemantic neurons turn out to be single patterns
badly described, artefacts of weak tools, or *recursive generalization*,
where a neuron branches into adjacent territory. Among the causes it gives
for the old picture is **"bad architectures (InceptionV1 has no residual
stream or LayerNorm)"**.

That is the leg we are testing, and it is the weakest one. From the reading
notes on the essay:

> The only matched comparison is InceptionV1 vs ConvNeXt, with several
> changes bundled: residual connections, LayerNorm, "a couple other
> improvements" and modern regularization. Nothing separates their effects.

The ladder for InceptionV1's last layer runs 5% interpretable with the tools
of the time → 50% with better tools → 70% with modern regularization *on the
same architecture* → 99% with ConvNeXt. So architecture accounts for the last
29 points of a 94-point gain, bundled with unspecified other changes, and the
proposed mechanism — that both architectures grow neurons by recursive
generalization but InceptionV1 lets them overgrow — is left at "may be
related".

Three things follow for us. **We can separate the components**, because they
are flags over an otherwise identical model, which the one published
comparison does not. **We can afford to**: settling this on a language model
means retraining one, and nobody retrains a 35B-parameter model to answer an
interpretability question. Ours is 1.4M parameters and 5h35m on one GPU, so
the comparison is a day's work and further variants are affordable. And
**we should not expect a large effect**: most of the reported gain came from
tools and regularization, not from the architecture.

A caveat that belongs with the claim: the reading notes are secondary, the
essay is a working hypothesis its authors put at about 85% confidence, many
of its audits are agent-run, and its percentages depend on thresholds. The
primary source should be read before any of this is cited outside the group.

#### What Paper 18 reads, and what we therefore extract

The essay studies **neurons** — a conv channel, an MLP unit — not the
residual stream. The stream appears in its method only as something to clean
away: one listed tool is removing a residual-stream "sink" coordinate before
visualizing.

That settles which quantity is the faithful analogue here. Our `z` is a
layer's own output, the GAT counterpart of a neuron; `h` is the stream. So
`z` is what we extract and what the labelling should default to, with the
stream read as a secondary view.

It does not dissolve the confound. `z` is still a correction in one
architecture and the representation itself in the other, so the two runs'
units are not the same kind of object — which is also true of the
InceptionV1-versus-ConvNeXt comparison the claim rests on, and may be part of
why that comparison is hard to read. §9 takes it up; it needs settling before
any result here is reported as being about interpretability.

#### What would count as an answer

Not the activation statistics in §9. Those describe the units; they do not
say whether a unit can be *explained*. The answer needs both runs labelled
and the labels tested — how many units earn an explanation that survives a
replacement test, and how specific those explanations are. Until then the
two runs are two sets of numbers that differ, which is not yet a finding.

```mermaid
flowchart LR
    subgraph R["residual + LayerNorm"]
        direction TB
        R0["h0 = W_in · (SapBERT ; categories)"] --> R1["conv 1"]
        R1 --> RN1["LayerNorm → z1"]
        RN1 --> RP1["h1 = h0 + ELU(z1)"]
        RP1 --> R2["conv 2"]
        R2 --> RN2["LayerNorm → z2"]
        RN2 --> RP2["h2 = h1 + ELU(z2)"]
        RP2 --> R3["conv 3"]
        R3 --> RN3["LayerNorm → z3"]
        RN3 --> RP3["h3 = h2 + ELU(z3)"]
    end
    subgraph P["plain (--no-residual --no-layernorm)"]
        direction TB
        P0["h0 = W_in · (SapBERT ; categories)"] --> P1["conv 1"]
        P1 --> PZ1["z1"]
        PZ1 --> PP1["h1 = ELU(z1)"]
        PP1 --> P2["conv 2"]
        P2 --> PZ2["z2"]
        PZ2 --> PP2["h2 = ELU(z2)"]
        PP2 --> P3["conv 3"]
        P3 --> PZ3["z3"]
        PZ3 --> PP3["h3 = ELU(z3)"]
    end
```

**The unit we record is `z`** — after LayerNorm when it is on, before the
ELU. `ELU(z)` follows exactly from `z`, so nothing is lost by reading
earlier, and the negative pole stays visible.

**ELU rather than ReLU** is a direct consequence of wanting that negative
pole. ReLU discards negative values, so a "negative pole" read before a ReLU
would describe something the model never passes on. ELU saturates at −1 and
keeps the sign, so a channel's negative side is something the next layer
actually sees.

### 4.3 Scoring a link

```mermaid
flowchart LR
    HS["h_src (256)"] --> C["concatenate (544)"]
    HD["h_dst (256)"] --> C
    RE["relation embedding (32)"] --> C
    C --> L1["Linear 544 → 256"] --> E["ELU"] --> L2["Linear 256 → 1"] --> S["logit"]
```

Asymmetric, and conditioned on the relation, so attribution questions stay
per-relation — "why did it predict *treats* here". It scores only the 207
forward types.

### 4.4 Size

| part | parameters |
|---|---|
| 3 × typed GATv2 conv | 1,032,192 |
| input projection 818 → 256 | 209,664 |
| scorer | 139,777 |
| relation embeddings | 6,624 |
| LayerNorms | 1,536 |
| **total** | **1,389,793** |

Small, deliberately. Per the design note, the whole inventory should be
labellable, and GNNs are cheap enough to retrain many times.

---

## 5. Training

One H100 on ASHE via Kueue, in `nvcr.io/nvidia/pyg:24.05-py3` (torch 2.4,
PyG 2.6, Python 3.10, numpy 1.24). Adam, lr 1e-3, 20 epochs, batch 4,096
positive edges, seed 0.

### 5.1 Mini-batching

Full-batch message passing would need roughly 13 GB per layer for messages
alone in fp32, which is uncomfortably close to the H100's 80 GB once
autograd holds intermediates. Instead each batch samples a 3-hop neighbourhood
around the nodes it is about to score, with fanouts 15/10/5.

In practice a batch of 4,096 positives touches **~144,000 nodes and ~1.06M
message edges** — 45% of the graph's nodes in a single "mini"-batch, because
hub nodes are shared between seeds. Peak GPU allocation was 17.9 GB.

We sample ourselves rather than using PyG's `LinkNeighborLoader`: its
compiled backends (`pyg-lib`, `torch-sparse`) have no wheel that loads on
macOS with torch 2.4, and doing it in numpy keeps sampling identical on a
laptop and on the cluster.

### 5.2 Negatives

Four per positive, corrupting the subject or the object with equal
probability. The replacement is drawn from **the endpoints of training edges
of the same relation in the same role**.

That choice does real work. Uniform corruption over all nodes would produce
negatives separable on Biolink category alone, and a channel that detects
"this is a disease" would score well — the model would never need biology.
Drawing in proportion to how often a node appears in that role means a hub is
as common a negative as it is a positive, so popularity alone cannot carry
the score. The design note's worry about degree and popularity shortcuts is
exactly what this is meant to keep visible.

It keeps type out of the negatives for most relations but not all: 5.1% of
negatives can still be rejected on type alone, nearly all of them in
`subclass_of`, `has_part` and `related_to`, whose roles span many types
(measured in §8).

A corruption that lands on a real edge is redrawn, up to 16 times. Some
relations are nearly complete between the nodes they connect — 83% of draws
for `affects:transport:increased` hit a true edge — so about **1.7% of
negatives are still true** after that. Those are dropped from the loss rather
than trained on as a wrong label, and the count is reported every epoch as
`negatives_dropped_as_true` (~449,000 per epoch out of ~26.6M negatives).

### 5.3 What the model is not allowed to see

```mermaid
flowchart TD
    A["batch: 4,096 positives + 16,384 negatives"] --> B["seed nodes = every scored endpoint"]
    B --> C["sample 3 hops, fanouts 15/10/5"]
    C --> D["drop message edges between ANY scored pair"]
    D --> E["encode, score, BCE"]
    F["valid + test edges"] -.->|never in the message graph| C
```

Two separate protections:

1. The message graph is built from **training edges only**. Validation and
   test edges never carry messages at any point, including during evaluation.
2. Within a batch, message edges between **any scored pair** are removed —
   negatives as well as positives. Cutting only the positives would leave
   "these two nodes are connected" as a usable signal that a pair is
   *negative*. Measured cost: 0.2% of a batch's sampled edges.

---

## 6. Evaluation, and how to read it

For each held-out triple, the true subject and the true object are each
ranked against 999 other candidates drawn the same way negatives are.
Candidates that are themselves known true triples, in any split, are filtered
out of the ranking. Ties — which are real, because 3,968 nodes share an
identical text embedding — are broken uniformly at random, not optimistically.

**These are sampled ranks.** Ranking against all 316,952 nodes for 369,619
test edges is far too expensive. They compare our own runs and checkpoints
with each other. They are **not** comparable with published KG numbers that
rank against every entity, which are typically lower for the same model.

### The effective-candidate count

Filtering is standard and correct, but it has a consequence worth stating
loudly, because it changes how the per-relation table should be read.

If a relation is nearly complete between the nodes it connects, almost every
drawn candidate is a true edge and gets filtered out — so the target ranks
first against a nearly empty field, whatever the model knows. Every result
below therefore carries `effective_candidates`: how many rivals actually
survived, out of 999. Overall it is **788**. For
`affects:transport:increased` it is **74**.

A per-relation MRR read without that number is close to meaningless.

---

## 7. Results

Both runs: identical seed, schedule, batch size and fanouts. 20 epochs,
5h35m for the residual run and 5h33m for the plain one.

| run | best epoch | MRR | Hits@1 | Hits@10 | AUROC | final train loss | MRR at epoch 20 |
|---|---|---|---|---|---|---|---|
| residual + LayerNorm | 12 | 0.3889 | 0.3312 | 0.5005 | 0.9027 | 0.2228 | 0.3796 |
| plain | 5 | 0.3309 | 0.2774 | 0.4346 | 0.8807 | **0.2217** | 0.2971 |

(validation, 20,000 sampled triples, 1,000 candidates)

Test for the better run, at epoch 12, over the **whole** test split of
369,619 triples: **MRR 0.3847, Hits@1 0.3262, Hits@10 0.4981, AUROC 0.9016**,
with 788 of 999 candidates surviving. Validation and test agree within 0.005
on every figure, so selecting epoch 12 on validation did not overfit the
selection.

Three things to note about the pair:

- **Nearly all learning happens in the first three epochs.** Validation MRR
  goes 0.336 → 0.363 → 0.370 and then crawls. Whatever these models are
  going to learn, they learn fast.
- **Both overfit, and the plain one overfits harder.** It reaches a *lower*
  training loss than the residual model while scoring 0.058 MRR worse, peaks
  at epoch 5 instead of 12, and loses a further 0.034 by epoch 20.
- **Chance is 0.0075.** Keep that in mind for the next section.

---

## 8. What the model actually learned

The aggregate hides almost everything interesting. Here is the test
per-relation MRR for every relation with at least 100,000 edges, with the
rivals that survived filtering:

| relation | MRR | rivals | edges |
|---|---|---|---|
| affects:abundance | 0.983 | **364** | 449,617 |
| has_participant | 0.908 | **501** | 527,933 |
| related_to | 0.808 | 891 | 578,759 |
| subclass_of | 0.639 | 992 | 290,454 |
| affects:activity:decreased | 0.510 | 973 | 159,622 |
| has_part | 0.468 | 985 | 172,236 |
| catalyzes | 0.416 | 908 | 234,453 |
| actively_involved_in | 0.338 | 948 | 868,315 |
| located_in | 0.308 | **741** | 241,720 |
| physically_interacts_with | 0.271 | 937 | 194,223 |
| expressed_in | 0.226 | **414** | 775,613 |
| directly_physically_interacts_with | 0.114 | 967 | 681,133 |
| has_phenotype | 0.112 | 928 | 506,618 |
| causes | 0.103 | **647** | 130,541 |
| genetically_interacts_with | 0.102 | 935 | 147,114 |
| has_adverse_event | 0.077 | **640** | 155,256 |
| regulates:activity_or_abundance:upregulated | 0.041 | 971 | 138,300 |
| regulates:activity_or_abundance:downregulated | 0.034 | 967 | 140,939 |
| regulates | 0.020 | 896 | 271,208 |

Smaller relations continue the pattern: `treats_or_applied_or_studied_to_treat`
0.061, `contraindicated_in` 0.051, `correlated_with` 0.033.

Reading it:

- The two highest scores are **artefacts of filtering**. `affects:abundance`
  at 0.983 faces 364 rivals; `has_participant` at 0.908 faces 501. Those
  relations are dense enough that the field is largely cleared.
- The strongest **honest** results are structural: `related_to` 0.808 against
  891 rivals, `subclass_of` 0.639 against 992. The model learned ontology
  shape. Part of that is node type, measured below: against candidates of a
  compatible type, `subclass_of` is 0.513.
- Against a nearly full field, it is **at or near chance on the predicates
  anyone would want to predict**. `regulates` 0.020 from 271k training edges.
  `has_adverse_event` 0.077. `treats` 0.061. Directional regulation, up or
  down, sits at 0.03–0.04.
- `directly_physically_interacts_with` manages 0.114 from 681k edges —
  protein interaction is the single largest relation after
  `actively_involved_in` and it is barely learned.

**This is a result about the subject of the experiment, before any unit has
been examined.** A model whose competence concentrates where the graph is
structurally predictable, and vanishes on pharmacology, is a model we should
*expect* to have channels encoding category, degree and ontology position. If
the labelling finds exactly that, the behaviour agrees.

It also narrows what step 3 of the design can ask. An attribution graph for a
`treats` prediction would be tracing a prediction the model cannot make. The
TracIn comparison should target relations where it demonstrably works.

### How much of this is node type

Negatives and ranking candidates are drawn from the nodes seen in a
relation's role (§5.2), which is meant to keep them the right type. For a
relation whose roles span many types, that is not enough: corrupting one end
of a `subclass_of` edge can pair a disease with a chemical. Two checks
measure how often that happens and what it is worth.

**Negatives that type alone rejects.** One epoch of negatives was drawn with
the training sampler (26.2M kept). A negative is *type-impossible* if its
(subject category set, relation, object category set) never occurs among
training positives, using the 33 category sets. The last column is the loss
of the best predictor that sees only those three things; knowing nothing
scores 0.50.

| relation | train edges | type-impossible negatives | best type-only loss |
|---|---|---|---|
| subclass_of | 261,281 | 67.9% | 0.276 |
| has_part | 154,862 | 22.7% | 0.407 |
| related_to | 520,832 | 17.5% | 0.437 |
| regulates:activity_or_abundance:up/downregulated | ~125,000 each | 3.7% | 0.489 |
| located_in | 217,663 | 1.4% | 0.493 |
| every other relation over 100,000 edges | | under 1% | 0.49–0.51 |

Over all relations, 5.1% of negatives are type-impossible, and three
relations hold 92% of them. The best type-only predictor scores 0.483 against
0.504 for the base rate and a training loss of 0.22, so type accounts for
about 7% of what the model learns to do with the loss. For `treats`,
`regulates`, `has_phenotype`, `catalyzes` and the interaction relations the
share is zero: there the sampler does what §5.2 says.

**Ranking against candidates of a compatible type.** 3,000 test triples per
relation were re-ranked three ways from one stream of draws: the standard 999
candidates; the first 999 whose type combination occurs in training; and the
first 999 with the true node's own category set. Known true triples are
filtered from all three.

| relation | run | standard | type-compatible | same category set |
|---|---|---|---|---|
| subclass_of | residual + LayerNorm | 0.641 | 0.513 | 0.492 |
| subclass_of | plain | 0.544 | 0.429 | 0.409 |
| has_part | residual + LayerNorm | 0.468 | 0.432 | 0.412 |
| has_part | plain | 0.328 | 0.293 | 0.284 |
| related_to | residual + LayerNorm | 0.815 | 0.793 | 0.782 |
| related_to | plain | 0.768 | 0.746 | 0.739 |

Reading it:

- The standard column agrees with the full-test figures above, so the
  re-ranking matches the evaluation.
- Type-compatible fields keep 877–977 rivals, so the drop is not a thinner
  field. Same-category-set fields keep 772–899, because more candidates of
  the true node's type are themselves true edges; read that column as a rough
  lower bound.
- `subclass_of` loses a fifth of its MRR and stays far above chance. The
  model's ontology knowledge is mostly not type matching.
- `regulates`, `actively_involved_in` and `has_participant`, run as controls,
  do not move under the type-compatible filter.
- The two runs lose about the same amount. In ranking, the plain model does
  not lean on type harder than the residual one, which bears on how its
  type-pure units are read (§9).

This is not a reason to retrain. If the sampler changes for another reason,
drawing the corrupted endpoint within the true node's category set for these
three relations would remove the type-easy negatives.

Both checks were one-off scripts run against the local inputs and the two
best checkpoints; they are not yet part of the package.

---

## 9. First look at the units

#### What is being measured

One forward pass over the whole graph, with no sampling, produces for every
layer `k` a matrix of `316,952 nodes × 256 channels`. Everything in this
section is a description of that matrix. Nothing is trained or optimised
here; these are summary statistics of a single forward pass.

The distinction that matters is **row versus column**:

```
                   channel 0   channel 1    ...   channel 255
node 0                 0.42       -1.07     ...        0.11     <-- a row:
node 1                -0.88        2.31     ...       -0.04         node 0's
  ...                                                               embedding
node 316,951           1.19       -0.52     ...        0.77         at layer k
                          |
                          +-- a column: unit (layer k, channel 0),
                              one value at every node in the graph
```

A **row** is what a node looks like to the model at that layer — the usual
object of study, and what the scorer consumes. A **column** is a *unit*: the
same learned function evaluated at 316,952 places. Reading columns instead of
rows is the whole move of this project: the raw material is nothing more than
the per-layer node embeddings, sliced the other way.

The statistics below are per column, then summarised across the 256 columns
of a layer:

- **std, range, fraction positive**: over all 316,952 values in the column.
- **purity**: take the 100 nodes where the column is largest, look up each
  one's Biolink primary type, and report the share held by the most common
  one. A channel whose top 100 are all SmallMolecule scores 1.00. A crude
  proxy for "does this unit have an obvious meaning", and its weaknesses are
  the subject of the second half of this section.
- The table reports the **median** over a layer's 256 channels, except the
  last column, which counts channels.

#### Which quantity, and a warning about the word "residual"

All of it is computed on **`z`** — the quantity we extract (§4.2): a layer's
own output, after LayerNorm where it is on, before the ELU.

In the table, **"residual + LayerNorm" and "plain" name the two trained
models**, not two parts of a computation. This is worth stating because the
word "residual" does double duty in this section. The *residual run* is the
model trained with residual connections. The *residual stream* is the running
representation `h` that such a model carries, and in that model `z` is the
layer's **correction** to the stream rather than the stream itself. So the
rows labelled "residual" describe corrections, and the rows labelled "plain"
describe representations. That is not a like-for-like comparison, and it is
the first of the two confounds discussed below.

Measured at each run's best checkpoint: epoch 12 for the residual + LayerNorm
run, epoch 5 for the plain one.

| run | layer | std | range | frac. positive | purity | ≥90% one type |
|---|---|---|---|---|---|---|
| residual + LayerNorm | 1 | 1.08 | [−4.5, 4.8] | 0.43 | 0.58 | 51/256 |
| residual + LayerNorm | 2 | 1.01 | [−4.1, 4.5] | 0.47 | 0.61 | 62/256 |
| residual + LayerNorm | 3 | 1.17 | [−4.6, 5.0] | 0.48 | 0.61 | 54/256 |
| plain | 1 | 2.06 | [−10.1, 8.5] | 0.29 | 0.58 | 40/256 |
| plain | 2 | 2.06 | [−8.9, 8.4] | 0.37 | 0.76 | 94/256 |
| plain | 3 | 2.64 | [−10.6, 10.8] | 0.49 | **0.90** | **130/256** |

**No dead units in either run.** Not one channel of 768, by absolute standard
deviation or relative to its layer's median. We expected removing the
residuals might strand layer 1; it did not.

**Both poles are populated.** Median fraction-positive sits near 0.5 in most
layers, so reading `z` before the ELU gives a genuine negative side rather
than a floor of zeros. Early inspection of the residual run bears this out:
channel 26 of layer 3 is triacylglycerol-biosynthesis pathways positive and
genes (`PARK7`, `MTCH1`, `TOMM5`) negative; channel 45 is lipid small
molecules positive and those same pathways negative. The two look like
opposite ends of one axis.

**Without LayerNorm the activations run about twice as wide**, and the
layer-3 range doubles. Anything comparing channels across layers or runs has
to normalise first.

**The worse model has far more type-pure channels.** At layer 3 the median
channel's top 100 nodes are 90% a single type, against 61% for the residual
run, and 130 of 256 channels clear the 90% bar against 54. The gap widens
with depth: layer 1 is identical between the runs (0.58 both), so this is
something the plain architecture does as information moves up the stack.

### Why that last line should not be read as "the plain model is more interpretable"

Two reasons, and both need settling before the comparison means anything.

**`z` denotes different things in the two models**, as flagged above. In the
residual run a layer's output is a *correction* to a stream that already
carries node type, so a unit has no reason to re-encode it. Without residuals, every layer must
re-represent whatever it wants to pass forward, type included. Some unknown
share of the purity gap is that structural difference, not readability.

*Which* quantity to read is settled (§4.2): Paper 18 studies neurons, not the
residual stream, so `z` is the faithful analogue and the default. The stream
is recoverable anyway, without retraining — we store `h0` as `layer_0.npy`
and each layer's `z`, and `h_k = h_{k-1} + ELU(z_k)` exactly — so the
residual run can be read both ways, and reading it as stream states is the
obvious first probe of how much of the gap is structural.

What is *not* settled is how to compare two runs whose `z` are different
kinds of object. That is a problem about the comparison, not about which
number to extract, and it needs an answer before this is reported as a result
about interpretability.

**Top-activation purity is precisely the measure the Paper 18 critics
attack.** Leo Gao's objection is that a pattern over a neuron's top
activations is not understanding; the test is whether a written explanation
can replace the neuron without hurting the model. A channel that fires on
SmallMolecule is easy to describe and may be telling us nothing a node-type
lookup would not. Given that the plain run also *ranks worse*, the likelier
story is that it leans harder on node type as a shortcut — the "chunky
concepts" problem seen from inside the model — and that its apparent
cleanliness is coarseness.

Settling it needs the replacement test and ablation of weak activations.
Neither is built.

---

## 10. The artifacts

Per checkpoint, ~1.6 GB on the ASHE PVC, for epochs 1, 2, 3, 5, 12 and 20 of
both runs:

| file | contents |
|---|---|
| `layer_{0..3}.npy` | float32 `(channels, nodes)`, channel-major — one channel across all nodes is a single contiguous 1.3 MB read |
| `final_embeddings.npy` | float32 `(nodes, hidden)`, what the scorer sees |
| `top_nodes.npz` | per unit, the 200 most positive and 200 most negative nodes, with values |
| `channel_stats.npz` | per channel: mean, std, min, max, fraction positive, quantiles |
| `manifest.json` | checkpoint, epoch, model config, where the activation is read, SHA-256 of `nodes.tsv`, and the code commit |

Layer 0 is the input projection, not a message-passing layer. It is kept
because attribution runs back into it, but it is not one of the 768 units.

Useful for logistics: **`top_nodes.npz` is 3.2 MB and `channel_stats.npz` is
61 KB.** Those two files are everything a labelling pass needs to *start*.
The 310 MB layer files are only needed for replacement and ablation tests, so
the bulk does not have to leave the cluster yet.

---

## 11. What is not done

Everything that answers the original question.

1. **Labelling the 768 units.** Not started.
2. **Testing the labels** — blind maxima from constructed subgraphs, near
   misses that change one edge or node type, confirmation by ablation.
3. **Gao's replacement test**, and ablating weak activations separately, so
   channels are judged by more than their top activations.
4. **Attribution graphs**, and comparing them with the existing TracIn
   explanations. TracIn ran on a different slice, so that comparison needs
   work before it is apples to apples.
5. **Making the architecture comparison commensurable.** Which quantity to
   read is settled — `z`, the neuron analogue (§4.2) — but a correction to a
   stream and a representation are not the same kind of object, so the two
   runs' units still are not directly comparable (§9). Reading the residual
   run as stream states is the cheapest probe of how much of the gap that
   accounts for, and needs no retraining.

---

## 12. Caveats to carry

- **3,968 nodes share an identical text embedding** (duplicate text). They
  differ only by category at layer 0 and will cluster in early-layer top
  lists. Ranking ties are broken randomly partly because of this.
- **36,642 texts hit the 64-token cap**, all of them long descriptions.
- **Some channels fire on families of near-identical nodes.** Layer 3 channel
  173's top nodes are all "Cardiolipin Biosynthesis CL(i-...)" variants.
  ROBOKOP carries many lipid-species-specific pathway duplicates, so such
  channels may be owned by a redundant block rather than computing anything
  general. This is the dense-redundant-block problem from the design note and
  will need near-miss tests to separate from real features.
- **19,237 edges are genuine self-loops** in the source data, distinct from
  the untyped self-loop every node is given.
- **76 nodes have no training edge**; they still get an embedding, from their
  own features through the self-loop.
- **14 tiny relations, 44 edges in total, have every candidate filtered out**
  and so score 1.0 by construction. `triples_without_rivals` reports them.
  Negligible here, but it should not be invisible.
- **136 of 207 relations have any test edges at all.** The rest are small
  enough that every node pair landed in training. A per-relation table does
  not cover the schema.
- Metrics are sampled ranks (§6) and are not comparable with published
  numbers.
