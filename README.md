# cleangat

Link prediction on biomedical knowledge graphs, mainly ROBOKOP: what the models learn, whether
they beat copying from similar nodes, and whether a person can read them.

**Start with [docs/findings.md](docs/findings.md)**: what link prediction on these
graphs is really doing, what helps, and whether the models can be read.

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

## The models

`python -m cleangat.kge` trains DistMult and RotatE. `slurm/hatteras/clean-models.sh` lists every run
behind the findings. `train-gat` trains a GAT link predictor; `extract-activations` writes the unit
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
- A corruption that lands on a *training* edge is redrawn, up to 16 times. It is never checked
  against validation or test edges: that would tell the model which edges are held out
  ([how false edges shape a model](docs/pilot/false-edges.md)). Some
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
