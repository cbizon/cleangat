# Can we read rules off DistMult, and do rules help predict hidden links?

*Written 31 December 2026, and redone the same day with a DistMult trained
without a leak. The first version's DistMult numbers were wrong; they are listed
[near the end](#what-changed-from-the-first-version). Code names and settings
are at the end.*

## The question

A **rule** here is a two-step path that implies a direct link. For example: a
gene is linked to a disease, and that disease has a symptom, so the gene is
linked to the symptom.

[The paper that introduced DistMult](https://arxiv.org/abs/1412.6575) says such
rules can be read off the trained model. We tested that on ROBOKOP, and on
FB15k-237, a graph of general knowledge like the one the paper used.

We also asked whether rules can predict hidden links. The best predictor we have
on ROBOKOP is a lookup with no training, which copies links from look-alike
nodes. It does badly on a link that has no close look-alike. A rule describes
how two nodes are connected, so it might do better there.

## The answer

We hid some links, then asked each method to pick out the right answer for each
hidden link from up to 999 wrong ones. The score is MRR: 1 if the right answer
is always ranked first, 1/2 if always second, and so on.

| Score on ROBOKOP test links | All links | No close look-alike |
|---|---|---|
| Copying from look-alikes, no training | **0.37** | 0.15 |
| DistMult alone | 0.24 | 0.14 |
| Rules alone, found by counting | 0.21 | 0.16 |
| DistMult with those rules added | 0.35 | **0.24** |

- On links with no close look-alike, rules alone do slightly better than DistMult
  and than copying. DistMult and rules together do much better than any of them
  alone.
- Over all links, copying from look-alikes is still best. Rules alone do not beat
  it or DistMult, and DistMult with rules comes close to copying without
  reaching it.
- Much of what rules add is not new biology. Nearly half of the gain on links
  with no close look-alike is on `has_phenotype`. For genes, 97% of those links
  match the gene, disease, symptom path above, and look as if they were
  generated that way.
- DistMult is a poor way to find rules. Counting how often each path holds in the
  graph finds more reliable ones, and takes about a minute on 64 cores of the
  cluster. DistMult does put several of the largest rules near the top, so the
  rules it picks still predict well.

## How the test works

- About 10% of each graph's links were hidden before training: roughly half for
  tuning and half for the final scores. All paths use only the links that were
  left.
- For each hidden link, one end is removed and has to be found again among the
  wrong answers. Then the same is done for the other end. Every model in this
  project gets the same wrong answers.
- A link has a **close look-alike** if another node, sharing at least half its
  connections with one end of the link, already has the same link. (Other pages
  call this having a twin.) About 55% of ROBOKOP's hidden links have none.
- **Shuffled DistMult** is our check against luck. DistMult learns 256 numbers
  for each relation. We hand each relation another relation's numbers and repeat
  the test. If the real numbers do no better, they were not telling us anything.
- DistMult is trained by showing it made-up false links beside the true ones. In
  the clean version used here, a made-up link is skipped only if it is a training
  link. Hidden links can be called false, as they should be.

## 1. Can you read rules off DistMult?

To ask DistMult whether relation A then relation B implies relation C, we
multiply A's 256 numbers by B's, position by position, and see how closely the
result resembles C's. That is the paper's idea. It gives DistMult's ranking of
the rules.

Separately we checked every rule against the graph, with no model. For each one
we found all the pairs of nodes joined by its two steps, and counted how many
also have the direct link. We kept rules that explain at least 20 links, which
leaves 38,227 on ROBOKOP and 6,838 on FB15k-237.

### Does DistMult rank good rules above others?

We took the best tenth of each relation's rules, as judged by the graph, and
asked how often DistMult ranks one of them above another rule for the same
relation. Guessing gives 50%. "Best" was judged in four ways, one per row below.
We asked the same about pairs of relations that mean nearly the same thing.

![How often DistMult ranks a good rule above another](figures/distmult-rules-closeness.png)

Orange dots are DistMult, and grey bars are the range of 20 shuffles.

- DistMult is good at finding relations that mean nearly the same thing. It ranks
  them above other pairs 76% of the time on ROBOKOP and 99% on FB15k-237.
- On two-step rules it is much weaker: 48% to 63% on ROBOKOP and 57% to 65% on
  FB15k-237. On FB15k-237 that is better than every shuffle, by a small margin.
  On ROBOKOP it beats every shuffle on two of the four measures.
- It is best at finding the rules that explain the most links, which are the ones
  that matter most for prediction (63% and 65%).
- We tried three other ways of comparing the numbers, and none did better than
  65% on any measure.

### Are its favourite rules right about hidden links?

For each relation we took each method's best rules, from the top one up to the
top 50. We looked at the new links those rules predict, and counted how many are
hidden links. A predicted link counts as wrong if it is true but missing from
the graph, so all these percentages are on the low side.

![How often each method's top rules are right on hidden links](figures/distmult-rules-first.png)

- For each relation's top rule, counting is right on 21% of its new links on
  ROBOKOP and DistMult on 2%, the same as when shuffled. On FB15k-237 counting is
  right on 27%, DistMult on 17% and shuffled on 15%.
- The middle panel keeps one node from each group of look-alikes and counts
  again. Little changes, so look-alikes are not the reason some rules are good.
- DistMult does not spot good rules that counting underrates. Between rules that
  hold equally often in training, its ranking says nothing about which will be
  right on hidden links.

### What if you do not count at all?

We also let DistMult choose from every two-step rule that has any path in the
graph, and checked its favourites afterwards.

![How many of DistMult's top rules are any good](figures/distmult-rules-proposals.png)

- On ROBOKOP, 43 of its 100 favourites hold at least 10% of the time, against 7
  for shuffled numbers and 2 for rules taken at random. On FB15k-237 it is 50,
  against 17 and 10.
- Nearly half of those favourites reuse the relation they predict: "similar to a
  drug that treats Y, so treats Y". Leaving such rules out, 11 of its 100
  favourites are good on ROBOKOP and 13 on FB15k-237, against 2 and 7 for
  shuffled.

### The paper's own method

The paper does not use DistMult to rank rules. It uses it to throw most of them
away, keeping about 6.5%, and then ranks the rest by counting. We did the same,
and as a check we also let shuffled numbers do the throwing away.

![DistMult picks which rules to keep, counting ranks them](figures/distmult-rules-prune.png)

- On FB15k-237, 31% of the first 3,000 links predicted are hidden links. Shuffled
  numbers give 26% on average, and anywhere from 3% to 65%. So DistMult's choice
  cannot be told apart from luck here.
- Keeping every rule is far better, at 90%.
- On ROBOKOP DistMult throws the best rules away: 3%, against 98% when every rule
  is kept.

We therefore did not find the paper's effect. This is not an exact repeat: the
paper's graph, vector size and training were different, and we did not run AMIE,
the rule finder it compared with.

## 2. Do rules help predict hidden links?

For each relation we took up to 100 of a method's top rules and looked at which
of them connect the known end of a hidden link to each candidate answer. We
combined those rules into one score in four ways. The simplest takes the most
reliable rule that applies. The most elaborate is a small statistical model,
fitted on training links, that decides how much each rule should count.

We then ranked the candidates by rules alone, by DistMult alone, and by the two
scores added together. The way of combining the rules, and how much weight they
got beside DistMult, were chosen on the tuning links. All scores here are on the
test links.

![Scores by how close the best look-alike is](figures/distmult-rules-overlap.png)

Left to right in each panel: links with little to copy from, up to links with a
near-identical node to copy from.

- For links with a near-identical node, copying scores 0.96, far above everything
  else. That is why it wins over all links.
- For links whose best look-alike shares less than half its connections, DistMult
  with rules is ahead of copying at every step along the axis.
- Rules alone are held back because they reach many wrong answers as well as the
  right one.
- Rules also help where there is nothing at all to copy, on the 2% of links that
  no other node shares. DistMult goes from 0.10 to 0.22 there, and copying scores
  0.01.
- `regulates` gains only 0.004. No method here predicts it.

### Where does the gain come from?

We repeated the test with different sets of rules added to DistMult: counting's,
DistMult's, those from five shuffles, only rules that reuse the relation they
predict, and only rules that do not. We also split the gain by relation.

![What each set of rules adds, and where it comes from](figures/distmult-rules-gain.png)

Left: how much each set of rules adds to DistMult on links with no close
look-alike. Right: the relations that the gain from counting's rules comes from.

- Nearly all of the gain is from rules that reuse the relation they predict. They
  add 0.093, and rules that do not reuse it add 0.007. An example: if a gene is
  involved in a process, it is also involved in the broader process that contains
  it. Such a rule takes a link that is already there and passes it to a
  neighbour. That is still a kind of copying, from a neighbour instead of a
  look-alike.
- `has_phenotype` gives 46% of the gain. Leaving that relation out, rules still
  add 0.061 on the rest.
- DistMult's own choice of rules adds 0.094, close to counting's 0.099 and more
  than any of the five shuffles (0.013 to 0.064). Used alone, its rules do
  slightly better than counting's: 0.18 against 0.16 with no close look-alike.
  It ranks 8 of the 12 rules that explain the most links in the top 5% for their
  relation, and those do most of the work.

### FB15k-237

![The same on FB15k-237](figures/distmult-rules-overlap-fb15k237.png)

The same test on FB15k-237 gives DistMult 0.26, rules alone 0.24, and the two
together 0.31. Copying from look-alikes scores 0.26 on the tuning links, the same
as DistMult there; we did not run it on the test links. It hardly matters which
method chose the rules, because most relations have fewer than 100 to choose from
and every method ends up with nearly the same ones.

### The rule that matters most

*If a gene is associated with a disease, and the disease has a phenotype, the
gene has that phenotype.* (A phenotype is a symptom or other observable trait.)

We checked this rule against the whole graph, hidden links included. Of the
255,981 `has_phenotype` links from genes, 97% match the path. In the other
direction, 88% of the gene and phenotype pairs the path joins are linked. We take
this to mean the links were generated by joining the other two sets, though we
have not checked the source files. A model that fills these in has worked out how
the data was built. It has not predicted biology.

## 3. What the rules look like

These are the 20 most reliable rules, after leaving out the uninteresting ones.
Each explains at least 100 links, does at least five times better than chance,
survives merging look-alikes, and does not reuse the relation it predicts. Each
example is a hidden link from the first node to the last, with the node between.

- **⁻¹** means the step is walked backwards.
- **True in training** is how often the direct link exists where the path does.
- **Right on hidden links** is how often a new link it predicts is a hidden one.
- **DistMult's rank** is 0 if DistMult puts the rule first for that relation, and
  1 if it puts it last.

| | Rule | True in training | Right on hidden links | DistMult's rank | Example: first, middle, last |
|---|---|---|---|---|---|
| 1 | `subclass_of` then `precedes` implies `regulates:activity_or_abundance:upregulated` | 1.00 | 0.95 | 0.54 | positive regulation of cell fate specification; regulation of cell fate specification; cell fate specification |
| 2 | `subclass_of⁻¹` then `regulates:activity_or_abundance:upregulated` implies `precedes` | 1.00 | 0.97 | 0.81 | regulation of protein catabolic process in the vacuole; positive regulation of protein catabolic process in the vacuole; protein catabolic process in the vacuole |
| 3 | `subclass_of⁻¹` then `regulates:activity_or_abundance:downregulated` implies `precedes` | 1.00 | 0.97 | 0.69 | regulation of epithelial to mesenchymal transition; negative regulation of epithelial to mesenchymal transition; epithelial to mesenchymal transition |
| 4 | `subclass_of` then `precedes` implies `regulates:activity_or_abundance:downregulated` | 0.99 | 0.93 | 0.58 | negative regulation of intracellular sterol transport; regulation of intracellular sterol transport; intracellular sterol transport |
| 5 | `precedes` then `has_part⁻¹` implies `causes` | 0.95 | 0.81 | 0.57 | regulation of postsynaptic specialization assembly; postsynaptic specialization assembly; postsynapse assembly |
| 6 | `regulates:activity_or_abundance:upregulated` then `precedes⁻¹` implies `subclass_of` | 0.88 | 0.71 | 0.83 | positive regulation of insulin-like growth factor receptor signaling pathway; insulin-like growth factor receptor signaling pathway; regulation of insulin-like growth factor receptor signaling pathway |
| 7 | `regulates:activity_or_abundance:downregulated` then `precedes⁻¹` implies `subclass_of` | 0.88 | 0.74 | 0.76 | negative regulation of transforming growth factor beta receptor signaling pathway; transforming growth factor beta receptor signaling pathway; regulation of transforming growth factor beta receptor signaling pathway |
| 8 | `gene_associated_with_condition` then `has_participant` implies `located_in` | 0.82 | 0.45 | 0.75 | NDUFAF4; mitochondrial disease; mitochondrion |
| 9 | `gene_product_of` then `regulates:upregulates` implies `affects:activity:increased` | 0.76 | 0.30 | 0.31 | IL-23; IL23A; IL23R |
| 10 | `has_part` then `capable_of⁻¹` implies `has_participant` | 0.81 | 0.27 | 0.37 | skin development; keratinocyte differentiation; basal cell of epidermis |
| 11 | `has_input⁻¹` then `has_input` implies `physically_interacts_with` | 0.75 | 0.33 | 0.60 | PPIL1; Formation of the Spliceosomal Bact complex (Homo sapiens); RNF113A |
| 12 | `subclass_of` then `has_participant` implies `has_input` | 0.71 | 0.20 | 0.08 | acetate catabolic process; acetate metabolic process; Acetate |
| 13 | `subclass_of⁻¹` then `has_output` implies `has_participant` | 0.73 | 0.19 | 0.04 | choline metabolic process; choline biosynthetic process; Choline |
| 14 | `regulates:upregulates⁻¹` then `treats` implies `target_for` | 0.73 | 0.29 | 0.46 | ADRA1B; Terazosin; benign prostatic hyperplasia |
| 15 | `gene_product_of⁻¹` then `affects:activity:increased` implies `regulates:upregulates` | 0.65 | 0.23 | 0.57 | HCRT; orexin-A; HCRTR1 |
| 16 | `subclass_of` then `has_participant` implies `has_output` | 0.70 | 0.21 | 0.04 | UMP biosynthetic process; UMP metabolic process; 5'-O-phosphonatouridine |
| 17 | `has_participant⁻¹` then `has_part` implies `capable_of` | 0.58 | 0.06 | 0.10 | phosphatidylinositol 3-kinase complex; phosphatidylinositol-3-phosphate biosynthetic process; 1-phosphatidylinositol-3-kinase activity |
| 18 | `has_input` then `has_input⁻¹` implies `has_part` | 0.68 | 0.11 | 0.56 | histamine receptor activity; histaminium; histamine binding |
| 19 | `gene_product_of` then `related_to` implies `affects:activity:increased` | 0.65 | 0.16 | 0.24 | ciliary neurotrophic factor; CNTF; IL6ST |
| 20 | `has_input⁻¹` then `has_output` implies `physically_interacts_with` | 0.70 | 0.20 | 0.64 | PARK7; PIAS2-1 SUMOylates PARK7 with SUMO1 (Homo sapiens); UBE2I |

Most of these describe how the data was put together, not biology. This is our
reading of the names. We did not trace the sources.

- Rules 1 to 7, 10, 12, 13 and 16 to 18 restate how ontologies are organised,
  mainly the Gene Ontology. It has terms such as "positive regulation of X" filed
  under "regulation of X", and links both to X.
- Rule 8 looks similar, for diseases: a mitochondrial disease is linked to the
  mitochondrion, and its genes are found there.
- Rules 11 and 20 say that two genes in the same reaction interact.
- Rules 9, 15 and 19 link a gene to the protein it makes, stored as a separate
  molecule. They mostly show one fact entered twice.
- Rule 14 says that what a drug acts on is a target for the disease the drug
  treats. That may simply be how targets are defined.

## What this means

Some links with no close look-alike can be predicted, but largely because
ROBOKOP contains links that follow from other links. Those should be found, and
removed or scored separately, before judging a model on this graph.

## What we do not know

- We do not know what copying and rules would do together. Copying is best where
  there is a look-alike and rules help where there is none, so this is the
  obvious next test.
- We do not know how many other relations are generated from others. We checked
  one.
- We have not tried adding anything else to the clean DistMult, such as the text
  about each node. It might help as much as rules do.
- We have not tried richer rules, such as three-step paths, or rules about one
  particular node ("anything linked to the liver").
- We used one trained model for each graph. The clean DistMult is best after only
  6 of its 50 rounds of training on ROBOKOP and then gets worse, so different
  training settings might change these scores.

## What changed from the first version

The first version used a DistMult whose training skipped a made-up false link if
it was really a hidden one. Hidden links were therefore never called false, and
the model could learn from that. **The numbers in the "leaky" columns are wrong
and should not be quoted.**

| ROBOKOP test links | All links, leaky | All links, clean | No close look-alike, leaky | No close look-alike, clean |
|---|---|---|---|---|
| DistMult alone | 0.54 | 0.24 | 0.27 | 0.14 |
| DistMult with counting's rules | 0.58 | 0.35 | 0.33 | 0.24 |
| Rules alone, picked by DistMult | 0.19 | 0.21 | 0.16 | 0.18 |

On FB15k-237, DistMult alone went from 0.59 to 0.26, and DistMult with rules from
0.59 to 0.31.

Rules found by counting were not affected, nor was their score alone (0.21).
Finding them uses no made-up links. The step that weighs them does, but it skips
training links only, so it was already done correctly. A test now checks that.
Copying from look-alikes involves no training and was not affected.

## Details

- One-step rules ("A implies B") cannot predict any hidden link in ROBOKOP. When
  a pair of nodes was hidden, every link between them was hidden together. They
  are used here only to find relations that mean nearly the same.
- Relations with fewer than 100 training links were left out.
- "Better than chance" compares a rule with what popularity alone would give.
  Paths often end at very well connected nodes, which have every kind of link.
- Scores for all links use all 369,619 test links. Scores by look-alike use
  30,000 of them, 16,561 with no close look-alike.
- DistMult is `clean-models/runs/<graph>/distmult_lr0.001` on Hatteras. It scored
  higher on tuning links than the run at 0.01 on both graphs. Our ranks match the
  ones saved for the same model on more than 99.99% of searches.
- `src/cleangat/path_rules.py` counts, chooses and ranks.
  `src/cleangat/path_rules_page.py` does the comparisons, and `python -m
  cleangat.path_rules_page figures` draws the figures.
  `slurm/hatteras/path-rules.sh` runs it on the cluster.
- Results are in `data/distmult_rules_clean/<graph>/` in the main checkout, not in
  git. The leaky ones are in `data/distmult_rules/`. The rank files are on
  Hatteras in `~/cleangat/distmult-rules/<graph>-clean/`.
