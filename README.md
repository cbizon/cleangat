# cleangat

Mechanistic interpretability of a GAT link predictor on ROBOKOP: label and test
the model's own channels rather than decompose an embedding. The design is in
the vault note "GNN mechanistic interpretability"; ASHE notes are in the vault
under `docs/`.

## Setup

```bash
uv sync
uv run pytest
```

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
