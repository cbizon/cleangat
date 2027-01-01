# Why ROBOKOP's lipids are near-copies of each other

*Similarity and near-copy are defined in [the findings](../findings.md). Everything here is
read from the graph. No model was trained or run.*

ROBOKOP's largest groups of near-identical nodes are lipids. They are 15% of its nodes, and
they make the relations they take part in very easy to predict, for a reason that has nothing
to do with learning biology.

## How alike they are

We compared every node in the graph with every other. Two kinds stand out:

| | Nodes | Typical number of near-copies | Largest set of identical nodes |
|---|---|---|---|
| Lipid pathways | 29,363 | 4,940 | 52 |
| Lipid molecules | 17,082 | 13,906 | 11,527 |
| Other PubChem compounds | 57,557 | 361 | 933 |
| Genes | 20,544 | 0 | 64 |
| Diseases (MONDO) | 18,018 | 0 | 5 |

Having a near-copy is common: more than half of all nodes have one. What sets the lipids apart
is how many. In one set, 11,527 molecules have exactly the same edges as each other, to the
same 30 genes through the same relations.

![Lipid molecules by gene, and lipid pathways by participant](figures/lipids-grid.png)

The two kinds each form a grid. Every molecule is linked to the same genes. Every pathway of a
series lists the same 11 or so cofactors, and typically differs from its nearest sibling by one
participant in 19.

## Where it comes from

99.7% of these nodes' edge records come from one source, HMDB, which carries the SMPDB pathways.

- The biology is that a class of lipids is a family of molecules that differ in their fatty
  acid chains and are handled by the same enzymes.
- The source turns this into repetition. It has a separate pathway record for each combination
  of chains, and attaches the class's list of genes to every member one by one. One statement
  about a class becomes thousands of identical statements about its members.
- Our filtering makes it slightly worse. It removes nodes with fewer than three neighbours,
  which includes most of the end products that told one pathway from the next.

## What it does to a score

A hidden edge between a gene and one of these molecules leaves thousands of identical molecules
in the training data with the same edge. So copying scores 0.96 on `affects:abundance` and 0.98
on `affects:transport:increased`. Any average over ROBOKOP's edges includes these.

Other groups have the same pattern on a smaller scale: series of drug-like compounds that share
the same three or four target genes.

## Details

`python -m cleangat.lipids` computes the tables behind this page, in `data/lipids.json`. Scores
are from `data/clean_models/robokop.json`.
