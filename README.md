# cleangat

Mechanistic interpretability of a GAT link predictor on ROBOKOP: label and test
the model's own channels rather than decompose an embedding. The design is in
the vault note "GNN mechanistic interpretability"; ASHE notes are in the vault
under `docs/`.

**Start with [docs/summary.md](docs/summary.md)**, and read the warning at the
top of it: training leaked which edges were held out, so the trained models'
scores in this repository are wrong and are being rerun.

## Setup

Two dependency groups, because they can't share an environment: `transformers`
needs torch >= 2.6, and the ASHE container
(`nvcr.io/nvidia/pyg:24.05-py3`) has torch 2.4, which PyG 2.6 is built for.

```bash
uv sync          # train: torch 2.4.1 + PyG 2.6.1, the container's versions
uv run pytest
```

The SapBERT step runs in the other group, locally only:

```bash
uv sync --no-group train --group embed
uv run embed-node-text --inputs-dir data/gat_inputs_mf1_subclass_reduced
uv sync          # back to the training environment
```

`pytest` skips `tests/test_text_embeddings.py` when `transformers` is absent,
so both environments give a green run.

## Building the graph

`build-robokop-graph` filters a ROBOKOP KGX dump (`nodes.jsonl.gz`,
`edges.jsonl.gz`). It reimplements SimplePredictions' `multi_filter_1`, the
filter set behind the TracIn graph, and adds a subclass reduction. It cleans the whole graph rather than
slicing by node type.

- Dropped nodes (and every edge touching them):
  - OrganismTaxon nodes.
  - Gene/Protein nodes that are non-human or have no taxon.
  - Non-human Reactome pathways.
  - MONDO non-human animal diseases.
- Dropped edges:
  - Text-mined edges.
  - BindingDB `affects` edges with affinity below 7.
  - NCIT-to-NCIT `subclass_of`.
- `subclass_of` edges implied by a longer `subclass_of` path are dropped (a
  transitive reduction). Ubergraph supplies mostly the closure, which links
  every class to its distant ancestors up to the roots. Left in, one GAT hop
  would average a chemical with ~220k siblings through "chemical entity".
  Edges inside subclass cycles (HP/MP pairs) are kept, because a reduction
  isn't unique there.
- Then nodes with two or fewer distinct neighbors are removed repeatedly, which
  leaves the 3-core. Parallel edges and self-loops don't add neighbors.

```bash
uv run build-robokop-graph \
    --input-dir ~/Projects/ROBOKOP/53b891a4df5cd009 \
    --output-dir data/robokop_baseline_1.0.5_mf1_subclass_reduced
```

Use the Baseline graph, not the build that includes variants. Output records
are copied byte for byte from the input. `provenance.json` records the input
version and counts for each rule.

Differences from the original code:

- No NodeNorm lookup for genes and proteins without a taxon. It returns no
  taxon for any of them in Baseline 1.0.5, and all of them were dropped anyway.
- A self-loop doesn't count as a neighbor in degree pruning. The original
  counted it.
- An unknown node id, duplicate node, or unparseable affinity stops the build
  with an error instead of being skipped.

## Building the GAT inputs

`build-gat-inputs` turns the filtered graph into arrays, and `embed-node-text`
adds SapBERT features. Both run locally: ASHE pods have no internet, so the
job only loads tensors.

```bash
uv run build-gat-inputs \
    --graph-dir data/robokop_baseline_1.0.5_mf1_subclass_reduced \
    --output-dir data/gat_inputs_mf1_subclass_reduced \
    --biolink-model ~/Projects/biolink/biolink-model/biolink-model.yaml

uv run embed-node-text --inputs-dir data/gat_inputs_mf1_subclass_reduced
```

Files, all in node order:

| File | What it holds |
|---|---|
| `nodes.tsv` | index, id, primary type, name |
| `node_text.jsonl` | the text embedded per node: name, then description if any |
| `node_categories.npy` | uint8 multi-hot over the 50 biolink categories |
| `text_embeddings.npy` | float16, nodes x 768, SapBERT `[CLS]` |
| `edges.npz` | `src`, `dst`, `edge_type`, `split` (0 train, 1 valid, 2 test) |
| `edge_types.json`, `categories.json`, `provenance.json`, `text_embeddings.json` | names, counts and settings |

- **Edge type** is the predicate plus its object aspect and direction
  qualifiers, e.g. `affects:activity:decreased`. That gives 207 types.
  Records with the same (subject, type, object) collapse to one edge.
- **Primary type** is the deepest non-mixin biolink class, except that a node
  carrying Gene stays a Gene, since Babel merges genes with their protein
  products. It is for reporting; the model reads the multi-hot.
- **Splits** are over unordered node pairs, so every edge between two nodes
  lands in the same split. Otherwise a held-out `treats` edge could be read off
  a training `applied_to_treat` edge between the same pair.

## The model

`train-gat` trains a GAT link predictor; `extract-activations` writes the unit
activations that the channel-labeling work reads.

```bash
uv run train-gat \
    --inputs-dir data/gat_inputs_mf1_subclass_reduced \
    --output-dir runs/residual_layernorm

uv run extract-activations \
    --inputs-dir data/gat_inputs_mf1_subclass_reduced \
    --checkpoint runs/residual_layernorm/checkpoint_epoch_0020.pt \
    --output-dir activations/residual_layernorm_epoch_0020

uv run evaluate-gat \
    --inputs-dir data/gat_inputs_mf1_subclass_reduced \
    --checkpoint runs/residual_layernorm/checkpoint_epoch_0020.pt --split test
```

### Architecture

3 layers x 256 channels, 4 heads x 64. Inputs are the SapBERT vectors
concatenated with the category multi-hot (818 dims), through one linear
projection to 256.

- **Edge types are read by the layers, not just by attention.** PyG's
  `GATv2Conv` puts an edge feature in the attention logit only. Ours adds a
  type embedding to the message as well, so a channel can tell an inhibitor
  neighbor from an agonist neighbor directly, rather than only through which
  head attends to it. `affects:activity:increased` and
  `affects:activity:decreased` are different types, and that distinction is
  the kind of thing the labeling work is looking for.
- **Edges are bidirectional, with the reverse direction as its own type.**
  207 forward types, 207 reverse, and one self-loop type: 415. One-way edges
  would mean a disease never hears from the drugs that treat it, and sharing
  a type between the two directions would throw the direction away.
- **Residuals and LayerNorm are flags** (`--no-residual`, `--no-layernorm`).
  The input projection runs either way, so the two variants differ in nothing
  else. Rerunning without them is one of the experiment's goals.
- **ELU, not ReLU.** A channel's negative pole has to mean something to the
  model, and ReLU would discard it before the next layer.
- **The scorer** is an MLP over `[h_src ; h_dst ; relation embedding]`:
  asymmetric, per relation, and over the 207 forward types only.

### Units

The value written per unit is `z`: the layer's output after LayerNorm when it
is on, before the ELU. `ELU(z)` follows exactly from it, so reading before the
nonlinearity loses nothing and keeps the negative pole readable. Layer 0 is
the input projection, kept for attribution but not part of the 3 x 256 = 768
units to label.

Activations come from full neighborhoods, never sampled, so a unit is a
deterministic function of the graph. The same pass produces the embeddings
that evaluation scores. It is blocked by destination node, since the messages
for all 13.3M message edges at once would be ~13 GB per layer.

Per checkpoint, about 1.5 GB:

| File | What it holds |
|---|---|
| `layer_{0..3}.npy` | float32 (channels, nodes), channel-major: one channel across all nodes is a single 1.3 MB contiguous read |
| `final_embeddings.npy` | float32 (nodes, hidden), what the scorer reads |
| `top_nodes.npz` | per unit, the most positive and most negative nodes with their values |
| `channel_stats.npz` | per channel mean, std, min, max, quantiles, fraction positive |
| `manifest.json` | checkpoint, epoch, model config, where the activation is read, and a SHA-256 of `nodes.tsv` |

### Training

Mini-batch over sampled neighborhoods: full-batch message passing would need
~50 GB on the H100 for messages alone. 4,096 positives per batch with fanouts
15/10/5 samples about 1.06M message edges over ~144k nodes, because the hubs
are shared.

- **Negatives** corrupt the subject or object (half each), 4 per positive,
  with a node drawn from the training edges of the same relation in the same
  role. That keeps node types plausible and makes a hub as common a negative
  as it is a positive, so popularity alone can't carry the score — the
  shortcut this experiment wants to be able to see.
- A corruption that lands on a real edge is redrawn, up to 16 times. Some
  relations are nearly complete between the nodes they connect (83% of draws
  for `affects:transport:increased` hit a real edge), so about 1.6% of
  negatives are still true after that. Those are **left out of the loss**
  rather than trained on as a wrong label, and the count is reported as
  `negatives_dropped_as_true`.
- **Message edges between any scored pair are dropped from the batch's
  subgraph**, for negatives as well as positives. Cutting only the positives
  would leave "these two are connected" as a signal that a pair is negative.
  Valid and test edges are never in the message graph at all.
- **Checkpoints** every epoch, holding model, optimizer, epoch and RNG state.
  A restart resumes from the newest one; a checkpoint whose config differs
  from the current run is an error, not something to work around.

### Evaluation

Filtered MRR, Hits@1, Hits@10 and AUROC, ranking each held-out triple's
subject and object against 1,000 candidates drawn the same way negatives are,
with known true triples filtered out and ties broken at random. Per-relation
MRR too, since `actively_involved_in` and `expressed_in` dominate the counts.

These are **sampled** ranks: ranking against all 316,952 nodes for 369,619
test edges is far too expensive. They compare our own runs and checkpoints
with each other, and should not be read against published numbers that rank
against every entity.

`effective_candidates` says how many rivals survive the filter, overall and
per relation. Read a per-relation MRR next to it, never on its own: in a
relation that is nearly complete between the nodes it connects, almost every
drawn candidate is a true edge and gets filtered out, so the target has few
rivals left and its MRR is high whatever the model knows. On the ASHE smoke
run, 20 batches in, `affects:transport:increased` already showed MRR 0.78
against about 0.03 for most relations, and it is the same relation where 83%
of corruptions land on a real edge. That is the metric, not the model.

### Replacement tests

`replace-units` is how unit explanations get scored. It overwrites a unit's
values `z` at every node, runs the rest of the network on them, and measures
the loss on a fixed set of validation edges. A written explanation enters as
a rule that computes one number per node; the harness only needs the numbers.

```bash
uv run replace-units \
  --inputs-dir data/gat_inputs_mf1_subclass_reduced \
  --checkpoint data/runs/residual_layernorm/checkpoint_epoch_0012.pt \
  --output-dir data/replacement/residual_layernorm/checkpoint_epoch_0012 \
  --whole-layers --weak-fractions 0.5 0.9 0.922 0.99 --units 3:173 2
```

- **Paired.** Every intervention is scored on identical positives, negatives
  (drawn as in training), ranking candidates and tie-breaks: 20,000 loss
  positives and 5,000 ranking triples by default. Differences between
  interventions are not sampling noise, and each loss delta carries its
  standard error.
- **Read against ablation.** `recovered = (loss_mean - loss_x) / (loss_mean -
  loss_original)`: 1 keeps everything the unit contributes, 0 is no better
  than a constant. Where ablating a unit barely moves the loss, the ratio is
  noise; `loss_delta_se` says when.
- **Baselines.** `mean` (a constant) and `category` (the unit's mean for each
  node's Biolink category set). An explanation should beat `category` when it
  claims more than node type. Baseline values are fitted on a fixed half of
  the nodes and applied to all.
- **Whole layers** (`--whole-layers`) replace all 256 channels of a layer at
  once; **weak activations** (`--weak-fractions`) flatten each channel's
  values nearest its median to the median, keeping only the strongest
  activations on both poles. 0.922 is the fraction Goodfire ablated.
- A change at layer k reruns only the layers after it, from the cached clean
  pass, so a layer-3 replacement costs one rescoring. `units.jsonl` is
  appended per unit, and a rerun skips units already there.
- `k8s/ashe/replace-job.yml` and `replace-job-ablation.yml` run every unit of
  each run's best checkpoint.

## Running on ASHE

Manifests are in `k8s/ashe/`, modeled on `protoroborotor`'s. See the vault
note "ASHE OpenShift - access and VNN training jobs" for login and quota.

```bash
oc login --web            # when the session has expired

oc apply -f k8s/ashe/pvc.yml
oc apply -f k8s/ashe/staging-pod.yml
oc wait --for=condition=Ready pod/cleangat-staging --timeout=300s
k8s/ashe/stage.sh data/gat_inputs_mf1_subclass_reduced
oc delete pod cleangat-staging --wait=true      # ReadWriteOnce, and the 8Gi cap

oc apply -f k8s/ashe/train-job.yml
oc logs -f job/cleangat-train
```

- The job loads `.npy` and `.npz` only. No JSON parsing, no downloads, no
  internet. `nodes.tsv` is copied over but only hashed, for the manifest.
- Host memory stays near 1 GB of arrays plus torch; the namespace caps all
  pods at 8Gi together, so the staging pod has to go before the job runs.
- `backoffLimit: 2` with per-epoch checkpoints, because a pod has died here
  once for no traceable reason.
- `peak_gpu_gb` in `metrics.jsonl` is the epoch's peak allocation, for
  sizing the batch against the H100's 80 GB.
- `train-job-ablation.yml` is the same run with `--no-residual
  --no-layernorm`; `extract-job.yml` writes one checkpoint's activations.
  `smoke-job.yml` runs 20 batches and one evaluation pass, which is enough to
  test Kueue admission, H100 scheduling, the PVC paths, CUDA, and the
  full-neighborhood forward pass.

ASHE tokens expire. `oc login --web` opens the OAuth flow in a browser and
writes the token to `~/.kube/config` itself: no console navigation, no copy-
paste, and the token never passes through the clipboard or a shell argument.
It needs no arguments once the ASHE context is in `~/.kube/config`. Read the
token back with `oc whoami -t` when something needs it raw, rather than
keeping a second copy; treat `~/.kube/config` as a secret either way. A
dropped VPN shows up as `no such host` on the API server.

For genuinely unattended runs (a cron job, CI), the alternative is a
ServiceAccount token, which doesn't expire with your SSO session. That needs
rights to create a ServiceAccount and RoleBinding in the namespace, and it
leaves a standing credential on a cluster built for sensitive data, so ask
ACIS before setting one up.

A longer write-up, for a reader who has not been following along, is in
[docs/results.md](docs/results.md): the architecture with diagrams, the
training and evaluation design and why they are shaped that way, the
per-relation results, and the open confounds.

## Results so far

The residual + LayerNorm run, 20 epochs at batch 4096 on one H100, 5h35m.

- Validation MRR peaked at **epoch 12** (0.3889) and drifted to 0.3796 by
  epoch 20 while training loss kept falling, so the last checkpoint is not
  the best one. Nearly all the gain is in the first three epochs.
- Test, the whole split at epoch 12: MRR 0.385, Hits@1 0.326, Hits@10 0.498,
  AUROC 0.902, with 788 of 999 candidates surviving the filter. Validation
  and test agree to within 0.005 on every figure.
- The aggregate is carried by a few relations where the filter clears the
  field: `affects:transport:increased` scores 0.987 with 74 rivals left, and
  `affects:abundance` 0.984 with 353. `related_to` (0.802 against 897) and
  `subclass_of` (0.649 against 992) are the strongest honest results.
- Against a nearly full candidate set the model is at or near chance
  (0.0075) on the predicates worth predicting: `regulates` 0.015,
  `correlated_with` 0.033, `contraindicated_in` 0.051,
  `treats_or_applied_or_studied_to_treat` 0.061, `has_adverse_event` 0.063.
  `directly_physically_interacts_with` manages 0.110 from 681k edges.

So it learned ontology structure and participation, and little about
regulation, treatment or adverse events. That is worth holding in mind before
labeling channels: if the units turn out to encode category, degree and
ontology position, this is the behavioural evidence that agrees with them.
Attribution graphs for a `treats` prediction would be tracing a prediction
the model cannot actually make.

14 tiny relations, 44 edges between them, have every candidate filtered out
and so score 1.0 by default; `triples_without_rivals` reports how many such
triples a run contains.

### The architecture comparison

Same seed, schedule, batch and fanouts; only `--no-residual --no-layernorm`
differ. Validation at each run's best epoch:

| run | best epoch | MRR | Hits@1 | Hits@10 | AUROC | final train loss |
|---|---|---|---|---|---|---|
| residual + LayerNorm | 12 | 0.389 | 0.331 | 0.501 | 0.903 | 0.2228 |
| plain | 5 | 0.331 | 0.277 | 0.435 | 0.881 | 0.2217 |

The plain run reaches a **lower training loss** and a worse validation MRR,
peaks seven epochs earlier and decays further by epoch 20 (0.297 against
0.380). It overfits harder, and it is worse at the task, but not by so much
that the two aren't comparable models.

Unit statistics at each run's best checkpoint:

Medians over each layer's 256 channels; purity is the share of a channel's
top-100 nodes with one Biolink type.

| | std | range | frac positive | purity | >=90% one type |
|---|---|---|---|---|---|
| residual, L3 | 1.17 | [-4.6, 5.0] | 0.48 | 0.61 | 54/256 |
| plain, L3 | 2.64 | [-10.6, 10.8] | 0.49 | **0.90** | **130/256** |

- **Neither run has a dead unit.** Not one channel of 768 in either, by std
  or by a threshold relative to the layer median. Removing the residuals did
  not strand layer 1, which is what we expected it might.
- Without LayerNorm the activations run about twice as wide and the layer-3
  range doubles. Anything that compares channels across layers or runs has
  to normalize first.
- **The worse model has the more type-pure channels**: the median layer-3
  channel's top 100 nodes are 90% one type against 61%, and 130 of 256
  channels clear 90% against 54. Layer 1 is identical in the two runs
  (0.58), so the gap opens as information moves up the stack.

That last result wants care, for two reasons.

The first is a confound in what `z` means. With residuals, a layer's `z` is
a *correction* to the residual stream, and node type is already carried in
the stream, so a unit has no reason to re-encode it. Without residuals every
layer must re-represent everything it wants to pass on, type included. So
part of the purity gap is the two architectures making `z` mean different
things, not one being more readable than the other.

The second is that top-activation purity is exactly the weak measure the
[[Paper 18]] critics attack: a pattern over the top 100 nodes is not
understanding, and a channel that fires on SmallMolecule is readable but may
be saying nothing a node-type lookup doesn't. Gao's replacement test and
ablation of weak activations are what would settle whether the plain run's
channels are cleaner or merely coarser. Given that it also ranks worse, the
likelier reading is that it leans harder on node type as a shortcut, which
is the "chunky concepts" problem seen from inside the model.

## Caveats to carry forward

- 3,968 nodes share an identical text embedding (duplicate text), so they
  differ only by category at layer 0 and will cluster in early-layer top
  lists. Ranking ties are broken at random partly because of this.
- 36,642 texts hit the 64-token cap; all are long descriptions.
- `subclass_of` is 290k of the 7.4M edges after the transitive reduction.
- 19,237 edges in the graph are genuine self-loops (a node related to
  itself). They become typed message edges, separate from the untyped
  self-loop every node gets.
- 76 nodes have no training edge. They still get an embedding, from their own
  features through the self-loop.
- Comparing attribution graphs with the existing TracIn explanations is step
  3 of the design and isn't started; TracIn ran on a different slice.
