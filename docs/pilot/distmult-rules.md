# Can we read rules off DistMult, and do rules help predict hidden links?

*Written 31 December 2026. Follows [why DistMult wins](distmult.md). The code
names and settings are at the end.*

> **Warning, 31 December 2026: every number here that involves DistMult is
> leaky and will be replaced.** While training, DistMult is shown made-up false
> links. Our code skipped any made-up link that was really a hidden one, so
> hidden links were never called false, and the model could learn from that. On
> FB15k-237, fixing it takes DistMult's score on the tuning links from 0.59 to
> 0.26. The size of the effect on ROBOKOP is not known yet.
>
> - **Affected:** DistMult alone; any rules added to DistMult, including
>   counting's; the rules DistMult picks; and the shuffled DistMult check.
> - **Not affected:** rules found by counting, and rules alone from counting. The
>   step that weighs the rules does use made-up false links, but it skips
>   training links only, so it gives hidden links no protection. The scores for
>   copying from look-alikes are not affected either, as nothing is trained.
> - A clean DistMult is being trained, and these tests will be run again on it.

## The question

A **rule** here is a two-step path that implies a direct link. For example: a
gene is linked to a disease, and that disease has a symptom, so the gene is
linked to the symptom.

[The paper that introduced DistMult](https://arxiv.org/abs/1412.6575) says such
rules can be read off the trained model. We tested that on ROBOKOP, and on
FB15k-237, a graph of general knowledge like the one the paper used.

We also asked whether rules can predict hidden links. Every model so far mostly
copies from look-alike nodes, and does badly on a link that has no close
look-alike. A rule describes how two nodes are connected, so it might do better.

## The answer

**Can you read good rules off DistMult? Not really.**

- It can tell when two relations mean nearly the same thing. On two-step rules
  it is close to guessing.
- Counting how often each path holds in the graph finds much better rules. It
  takes about a minute on 64 cores of the cluster.

**Do rules help predict hidden links? Not alone, but they help DistMult.**

| Score on ROBOKOP test links | All links | No close look-alike |
|---|---|---|
| Copying from look-alikes, no model | 0.37 | 0.15 |
| Rules alone | 0.21 | 0.16 |
| DistMult | 0.54 | 0.27 |
| DistMult with rules added | 0.58 | 0.33 |

The score is MRR: 1 if the right answer is always ranked first, 1/2 if always
second, and so on.

**Is that new biology? Mostly not.**

- Nearly all of the improvement comes from passing a link we already have to a
  neighbouring node. If a gene is involved in a process, it is also involved in
  the broader process that contains it.
- Nearly half of the improvement on links with no close look-alike is on
  `has_phenotype`. For genes, 97% of those links match the
  gene, disease, symptom path above. They look as if they were generated that
  way.

## How the test works

- About 10% of each graph's links were hidden before training: roughly half for
  tuning and half for the final scores. All paths use only the links that were
  left.
- For each hidden link, one end is removed. The model ranks the right answer
  against up to 999 wrong ones, and then the same for the other end. Every model
  in this project gets the same wrong answers.
- A link **has a close look-alike** if another node, sharing at least half its
  connections with one end of the link, already has the same link. (Other pages
  call this having a twin.) About 55% of ROBOKOP's hidden links have none.
- **Shuffled DistMult** is our check against luck. DistMult learns 256 numbers
  for each relation. We hand each relation another relation's numbers and repeat
  the test. If the real numbers do no better, they were not telling us anything.

## 1. Can you read rules off DistMult?

**What was done.** To ask DistMult whether relation A then relation B implies
relation C, we multiply A's 256 numbers by B's, position by position, and see
how closely the result resembles C's. That is the paper's idea. It gives
DistMult's ranking of the rules.

Separately we checked every rule against the graph, with no model. For each one
we found all the pairs of nodes joined by its two steps, and counted how many
also have the direct link. We kept rules that explain at least 20 links, which
leaves 38,227 on ROBOKOP and 6,838 on FB15k-237.

![How often DistMult ranks a good rule above another](figures/distmult-rules-closeness.png)

Orange dots: DistMult. Grey bars: the range of 20 shuffles. The four two-step
rows use four ways of saying what a good rule is.

- **Near-synonyms: yes.** DistMult ranks two relations that mean nearly the same
  above another pair 85% of the time on ROBOKOP and 99% on FB15k-237.
- **Two-step rules: barely.** It ranks a good rule above another 52% to 58% of
  the time, where guessing gives 50%. Shuffled numbers often do as well.
- We tried three other ways of comparing the numbers. None was better than 57%.

![How often each method's top rules are right on hidden links](figures/distmult-rules-first.png)

Left to right in each panel: keeping only the best rule for each relation, up to
the best 50.

- **For each relation's top rule, counting is right on 21% of the new links it
  predicts on ROBOKOP. DistMult is right on 2%**, the same as when shuffled. On
  FB15k-237 it is 27% against 15%, and shuffled also gives 15%.
- These percentages understate all the methods: a predicted link counts as wrong
  if it is true but missing from the graph.
- **Look-alikes are not the reason some rules are good.** The middle panel keeps
  one node from each group of look-alikes and counts again. Little changes.
- **DistMult does not spot good rules that counting underrates.** Between rules
  that hold equally often in training, its ranking says nothing about which will
  be right on hidden links.

**It is better than nothing if you do not count at all.** On ROBOKOP, 38 of
DistMult's 100 favourite rules hold at least 10% of the time, against 9 for
shuffled numbers and 2 for rules taken at random. But a third of its favourites
simply reuse the relation they predict: "similar to a drug that treats Y, so
treats Y". On FB15k-237 it does no better than shuffled.

![How many of DistMult's top rules are any good](figures/distmult-rules-proposals.png)

### The paper's own method

The paper does not use DistMult to rank rules. It uses it to throw most of them
away, keeping about 6.5%, and then ranks the rest by counting. We did the same.

![DistMult picks which rules to keep, counting ranks them](figures/distmult-rules-prune.png)

- **On FB15k-237 DistMult keeps good rules.** Of the first 3,000 links
  predicted, 68% are hidden links, against 27% on average for shuffled numbers.
  The advantage is gone by 10,000.
- **Keeping every rule is still better**, at 90%.
- **On ROBOKOP DistMult throws the best rules away**: 3%, against 98% when every
  rule is kept.

So the paper's effect is there on the kind of graph it used, but its benefit was
having fewer rules to count, and counting is now cheap. This is not an exact
repeat of the paper: its graph, its vector size and its training were different.
We also did not run AMIE, the rule finder it compared with.

## 2. Do rules help predict hidden links?

**What was done.** For each relation we took up to 100 top rules and looked at
which of them connect the known end of a hidden link to each candidate answer. A
small statistical model, fitted on training links, decided how much each rule
should count. We then ranked the candidates by rules alone, by DistMult alone,
and by the two scores added together. We also tried simpler ways of combining
the rules. The best way, and how much weight the rules got beside DistMult, were
chosen on the tuning links. All scores here are on the test links.

![Scores by how close the best look-alike is](figures/distmult-rules-overlap.png)

Left to right in each panel: links with little to copy from, up to links with a
near-identical node to copy from.

- **Rules alone are poor.** For about three quarters of the searches with no
  close look-alike, some rule does reach the right answer. It reaches many wrong
  ones too.
- **Added to DistMult, they help most where there is least to copy**, and not at
  all where there is a near-identical node.
- **`regulates` is not helped.** It is still close to chance for every model.
- For comparison, doubling DistMult's vectors to 512 numbers gives about the
  same scores as adding rules (0.59 overall and 0.33 with no close look-alike,
  on the tuning links).

![What each set of rules adds, and where it comes from](figures/distmult-rules-gain.png)

Left: how much each set of rules adds to DistMult on links with no close
look-alike. Right: the relations that gain comes from.

- **Nearly all of the gain is from rules that reuse the relation they predict**:
  0.056, against 0.006 for rules that do not. Reusing it means taking a link
  that is already there and passing it to a neighbour. That is still a kind of
  copying, from a neighbour instead of a look-alike.
- **Rules that do not reuse it help where there is nothing at all to copy**:
  0.16 to 0.22, on the 2% of links that no other node shares.
- **DistMult's rules help as much as counting's here** (0.053 each), and more
  than any of five shuffles (0.010 to 0.036). It is poor at ranking rules in
  general, but it puts a few of the very largest first, and those do most of the
  work.

On FB15k-237 rules add only 0.006, and it hardly matters which method chose
them.

![The same on FB15k-237](figures/distmult-rules-overlap-fb15k237.png)

### The rule that matters most

*If a gene is associated with a disease, and the disease has a phenotype, the
gene has that phenotype.* (A phenotype is a symptom or other observable trait.)

- In the whole graph, 97% of the 255,981 `has_phenotype` links from genes match
  this path. In the other direction, 88% of the gene and phenotype pairs the
  path joins are linked.
- We take this to mean the links were generated by joining the other two sets.
  We have not checked the source files.
- A model that fills these in has worked out how the data was built. It has not
  predicted biology.

## 3. What the rules look like

These are the 20 most reliable rules, after leaving out the uninteresting ones.
Each explains at least 100 links, does at least five times better than chance,
survives merging look-alikes, and does not reuse the relation it predicts. Each
example is a hidden link from the first node to the last, with the node between.

- **⁻¹** means the step is walked backwards.
- **True in training**: how often the direct link exists where the path does.
- **Right on hidden links**: how often a new link it predicts is a hidden one.
- **DistMult's rank**: 0 means DistMult puts it first for that relation, 1 last.

| | Rule | True in training | Right on hidden links | DistMult's rank | Example: first, middle, last |
|---|---|---|---|---|---|
| 1 | `subclass_of` then `precedes` implies `regulates:activity_or_abundance:upregulated` | 1.00 | 0.95 | 0.77 | positive regulation of cell fate specification; regulation of cell fate specification; cell fate specification |
| 2 | `subclass_of⁻¹` then `regulates:activity_or_abundance:upregulated` implies `precedes` | 1.00 | 0.97 | 0.58 | regulation of protein catabolic process in the vacuole; positive regulation of protein catabolic process in the vacuole; protein catabolic process in the vacuole |
| 3 | `subclass_of⁻¹` then `regulates:activity_or_abundance:downregulated` implies `precedes` | 1.00 | 0.97 | 0.27 | regulation of epithelial to mesenchymal transition; negative regulation of epithelial to mesenchymal transition; epithelial to mesenchymal transition |
| 4 | `subclass_of` then `precedes` implies `regulates:activity_or_abundance:downregulated` | 0.99 | 0.93 | 0.61 | negative regulation of intracellular sterol transport; regulation of intracellular sterol transport; intracellular sterol transport |
| 5 | `precedes` then `has_part⁻¹` implies `causes` | 0.95 | 0.81 | 0.87 | regulation of postsynaptic specialization assembly; postsynaptic specialization assembly; postsynapse assembly |
| 6 | `regulates:activity_or_abundance:upregulated` then `precedes⁻¹` implies `subclass_of` | 0.88 | 0.71 | 0.71 | positive regulation of insulin-like growth factor receptor signaling pathway; insulin-like growth factor receptor signaling pathway; regulation of insulin-like growth factor receptor signaling pathway |
| 7 | `regulates:activity_or_abundance:downregulated` then `precedes⁻¹` implies `subclass_of` | 0.88 | 0.74 | 0.48 | negative regulation of transforming growth factor beta receptor signaling pathway; transforming growth factor beta receptor signaling pathway; regulation of transforming growth factor beta receptor signaling pathway |
| 8 | `gene_associated_with_condition` then `has_participant` implies `located_in` | 0.82 | 0.45 | 0.85 | NDUFAF4; mitochondrial disease; mitochondrion |
| 9 | `gene_product_of` then `regulates:upregulates` implies `affects:activity:increased` | 0.76 | 0.30 | 0.26 | IL-23; IL23A; IL23R |
| 10 | `has_part` then `capable_of⁻¹` implies `has_participant` | 0.81 | 0.27 | 0.72 | skin development; keratinocyte differentiation; basal cell of epidermis |
| 11 | `has_input⁻¹` then `has_input` implies `physically_interacts_with` | 0.75 | 0.33 | 0.85 | PPIL1; Formation of the Spliceosomal Bact complex (Homo sapiens); RNF113A |
| 12 | `subclass_of` then `has_participant` implies `has_input` | 0.71 | 0.20 | 0.06 | acetate catabolic process; acetate metabolic process; Acetate |
| 13 | `subclass_of⁻¹` then `has_output` implies `has_participant` | 0.73 | 0.19 | 0.21 | choline metabolic process; choline biosynthetic process; Choline |
| 14 | `regulates:upregulates⁻¹` then `treats` implies `target_for` | 0.73 | 0.29 | 0.50 | ADRA1B; Terazosin; benign prostatic hyperplasia |
| 15 | `gene_product_of⁻¹` then `affects:activity:increased` implies `regulates:upregulates` | 0.65 | 0.23 | 0.61 | HCRT; orexin-A; HCRTR1 |
| 16 | `subclass_of` then `has_participant` implies `has_output` | 0.70 | 0.21 | 0.10 | UMP biosynthetic process; UMP metabolic process; 5'-O-phosphonatouridine |
| 17 | `has_participant⁻¹` then `has_part` implies `capable_of` | 0.58 | 0.06 | 0.40 | phosphatidylinositol 3-kinase complex; phosphatidylinositol-3-phosphate biosynthetic process; 1-phosphatidylinositol-3-kinase activity |
| 18 | `has_input` then `has_input⁻¹` implies `has_part` | 0.68 | 0.11 | 0.86 | histamine receptor activity; histaminium; histamine binding |
| 19 | `gene_product_of` then `related_to` implies `affects:activity:increased` | 0.65 | 0.16 | 0.25 | ciliary neurotrophic factor; CNTF; IL6ST |
| 20 | `has_input⁻¹` then `has_output` implies `physically_interacts_with` | 0.70 | 0.20 | 0.93 | PARK7; PIAS2-1 SUMOylates PARK7 with SUMO1 (Homo sapiens); UBE2I |

**Most of these describe how the data was put together, not biology.** This is
our reading of the names. We did not trace the sources.

- **Rules 1 to 7, 10, 12, 13 and 16 to 18 restate how ontologies are
  organised**, mainly the Gene Ontology. It has terms such as "positive
  regulation of X" filed under "regulation of X", and links both to X.
- **Rule 8** looks similar, for diseases: a mitochondrial disease is linked to
  the mitochondrion, and its genes are found there.
- **Rules 11 and 20** say that two genes in the same reaction interact.
- **Rules 9, 15 and 19** link a gene to the protein it makes, stored as a
  separate molecule. They mostly show one fact entered twice.
- **Rule 14** says that what a drug acts on is a target for the disease the drug
  treats. That may simply be how targets are defined.

## What this means

Some links with no close look-alike can be predicted, but largely because
ROBOKOP contains links that follow from other links. Those should be found, and
removed or scored separately, before judging a model on this graph.

## What we do not know

- **How many other relations are generated from others.** We checked one.
- **Whether rules are special.** Adding something else to DistMult, such as the
  text about each node, might help as much. We did not try it.
- **What richer rules would do**, such as three-step paths, or rules about one
  particular node ("anything linked to the liver").
- **Whether DistMult trained the paper's way would give better rules.**
- **How much would change with another training run.** We used one model for each
  graph.

## Details

- **One-step rules** ("A implies B") cannot predict any hidden link in ROBOKOP.
  When a pair of nodes was hidden, every link between them was hidden together.
  They are used here only to find relations that mean nearly the same.
- **Relations with fewer than 100 training links** were left out.
- **"Better than chance"** compares a rule with what popularity alone would give.
  Paths often end at very well connected nodes, which have every kind of link.
- **Sample.** Scores for all links use all 369,619 test links. Scores by
  look-alike use 30,000 of them, 16,561 with no close look-alike.
- **Check.** Our DistMult ranks match the ones saved earlier for more than 99.99%
  of ROBOKOP's searches.
- **Code.** `src/cleangat/path_rules.py` counts, chooses and ranks.
  `src/cleangat/path_rules_page.py` does the comparisons, and `python -m
  cleangat.path_rules_page figures` draws the figures.
  `slurm/hatteras/path-rules.sh` runs it on the cluster.
- **Data.** `data/distmult_rules/<graph>/` in the main checkout, not in git. The
  rank files are on Hatteras in `~/cleangat/distmult-rules/<graph>/`.
