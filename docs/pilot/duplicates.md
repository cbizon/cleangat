# Do two labellers agree? The calculation

*Supplement to [where-we-are.md](../where-we-are.md), section 9.3. Figure
made by `python -m cleangat.pilot_report`.*

## The claim

"On the 8 duplicated units, the two labellers' rules correlate at about 0.7."

## What was run

Eight real channels were put into the pilot twice, under two different row
numbers, in two different batches. So each was labelled by two agents that
did not know they had the same unit.

- For four pairs, both agents saw the same half of the nodes ("same half").
- For four pairs, the second agent saw the other half ("complementary half").
  Its dossier listed a different set of strongest nodes, with no node in
  common with the first agent's.

## What "the rules correlate" means

A rule is a recipe, but a recipe can be run. Run it at every node and you get
one number per node (see [what a rule produces](real-against-fake.md#what-a-rule-produces)).
Two rules for the same unit give two columns of 316,952 numbers. Those two
columns can be compared like any two measurements.

The steps:

1. For each label, compute its prediction at every node.
2. Subtract what node type alone predicts. What is left is **what the rule
   adds**, node by node. Both labels get node type for free, so leaving it in
   would make any two labels look alike.
3. Compute the Pearson correlation between the two "what the rule adds"
   columns, over all 316,952 nodes.

A correlation of 1 means the two rules pick out the same nodes with the same
relative strengths, even if they are written differently. Zero means they
pick out unrelated nodes.

## The result

![Two labels of the same unit](figures/duplicates.png)

Each panel is one unit. Each dot is one node: across, what the first label
adds there; up, what the second label adds. The dots fall in clumps and
stripes because most rules are yes-or-no or take few values.

| Unit (two row numbers) | Arm | Correlation |
|---|---|---|
| 2:30 and 2:6 | same half | 0.87 |
| 1:5 and 1:25 | same half | 0.85 |
| 2:28 and 2:18 | same half | 0.64 |
| 3:2 and 3:19 | same half | 0.42 |
| 1:12 and 1:2 | complementary half | 0.97 |
| 3:18 and 3:8 | complementary half | 0.84 |
| 1:13 and 1:28 | complementary half | 0.53 |
| 3:32 and 3:30 | complementary half | 0.41 |

Median 0.75 for the same half, 0.69 for the complementary half.

## What the two labellers actually wrote

The correlation understates agreement in words. In every pair the two
labellers describe the same thing:

- **1:5 and 1:25 (0.85).** Both: nodes linked to a JAK kinase (JAK1, JAK2,
  JAK3 or TYK2), mostly patent JAK-inhibitor compounds. Both left the
  negative pole unexplained.
- **2:30 and 2:6 (0.87).** Both: gene families that catalyse protein-modifying
  or phosphate-handling reactions, against GO "regulation of" process terms.
- **3:32 and 3:30 (0.41), the lowest.** Both: nuclear transcription and
  chromatin machinery, against cell-surface and extracellular biology. One
  labeller counted neighbours under GO terms; the other listed target genes
  (CDK, BRD, EP300). Same idea, different rule, different nodes reached.
- **3:2 and 3:19 (0.42).** Both: compounds linked to muscarinic receptors
  (CHRM1-5) and heart muscle, against a lipid series and tooth and digit
  terms. One added a broad graded term the other left out.
- **1:13 and 1:28 (0.53).** Both: phosphatidic acid and diacylglycerol lipid
  species, against small carboxylic acids and acyl-CoAs. One picked the
  lipids by name, the other by how many pathways they take part in.

So where the number is low, it is because the same idea was turned into
rules that reach different nodes, not because the labellers saw different
things.

## What it does and does not show

- Two labellers given the same unit, blind, arrive at the same description
  in all eight cases.
- Their rules agree less than their words. That matters, because the rule is
  what gets scored.
- Seeing a different half of the nodes did not obviously lower agreement
  (0.69 against 0.75), but four pairs an arm cannot show a difference.
- Eight pairs, six of them on one model, is too few for more than this.
