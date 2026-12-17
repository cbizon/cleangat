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
