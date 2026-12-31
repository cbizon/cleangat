# Does DistMult find useful rules, and do rules predict what copying cannot?

*Written 31 December 2026. Follows [why DistMult wins](distmult.md). Overlap,
stand-in and twin are defined in [what we learned](../what-we-learned.md).
Numbers come from `cleangat.path_rules` and `cleangat.path_rules_page`; the
figures are drawn by `python -m cleangat.path_rules_page figures`.*

## The answer

**Does DistMult find useful rules? Partly, and counting finds them better.**

- Its relation weights show very well which relations say the same thing (one
  step). For rules of two steps they are close to guessing, on ROBOKOP and on
  FB15k-237.
- It does put a few of ROBOKOP's largest rules at the top. Those are what
  matters for prediction, so as a set to predict with its choice of rules is
  worth about as much as counting's.
- Counting every two-step rule exactly takes about a minute on 64 cores. We
  found no reason to use DistMult for this.

**Do rules predict what copying cannot? Some of it.**

- Rules alone are poor: MRR 0.21 on ROBOKOP, against 0.54 for DistMult and
  0.37 for the similarity lookup. On edges with no twin they beat the lookup
  slightly (0.161 against 0.146) and are well below DistMult (0.275).
- **Added to DistMult they help, and most where there is no twin:** 0.275 to
  0.331 there, and 0.543 to 0.579 over all test edges.
- **Nearly all of that comes from rules that pass the same relation along**, for
  example up the Gene Ontology. Rules made only of other relations add 0.006.
- **Nearly half of that gain is on one relation, `has_phenotype`, and there the
  main rule is bookkeeping.** ROBOKOP says a gene has a phenotype when the gene is associated with a disease that
  has the phenotype. 97% of its gene-phenotype edges are exactly that path.
- `regulates`, at chance for every model so far, is not helped (+0.003).

## Terms

- **Two-step rule**: if x is joined to z by relation a, and z to y by relation
  b, then x is joined to y by relation r (the *head*). Each step may be walked
  forwards or backwards; ⁻¹ marks backwards.
- **Confidence**: of the pairs the two steps join, the share that have r.
  Training edges only. Pairs count only if x is a subject of r somewhere in
  training and y an object.
- **Lift**: confidence divided by what popularity alone would give. Paths often
  end at hubs, and hubs have every relation.
- **Held-out precision**: of the pairs a rule adds that are not training edges,
  the share that are validation or test edges. About 10% of edges are held out,
  so even a perfect rule may add pairs that are true and not in the graph.
- **Closeness**: the cosine between `w_a * w_b` and `w_r`, DistMult's relation
  weights. DistMult cannot tell direction, so all ways of walking a and b share
  one closeness.
- **Shuffled weights**: the control. Each relation is given another relation's
  trained weights.

## 1. Closeness finds synonyms, not compositions

![How well closeness picks out good rules](figures/distmult-rules-closeness.png)

**What was done.** Rules were counted exactly over every training path, with
no sampling. Relations with fewer than 100 training edges were left out, and a
rule had to explain at least 20. That leaves 38,227 two-step rules on ROBOKOP
and 6,838 on FB15k-237. The figure asks how often closeness ranks a good rule
above another: one-step rules over all pairs of relations, two-step rules
within each head relation and then averaged. A good one-step rule has
confidence of at least 0.5. Good two-step rules are the best tenth for their
head, by four measures.

**What came out.**

- **One step: 0.85 on ROBOKOP and 0.99 on FB15k-237.** Relations that hold
  between the same nodes get similar weights.
- **Two steps: 0.52 to 0.58.** By confidence and by held-out precision, that is
  inside or level with the range of 20 shuffles on both graphs. By lift it is
  just above it. By edges explained it is above it on ROBOKOP only.
- **Other ways of reading the weights do not rescue it.** Euclidean distance,
  weighting by the size of the node vectors, and rescaling so the answer does
  not depend on DistMult's free scale give 0.36 to 0.57.

One-step rules cannot predict anything on ROBOKOP. Its split hides node pairs
whole, so a hidden pair never has another edge in training. They matter here
only for saying which relations are near-synonyms.

## 2. Picking rules for each relation, counting wins

![Held-out precision of the first rules for each relation](figures/distmult-rules-first.png)

**What was done.** Every method ranked the same supported rules for each head
relation. The figure shows the held-out precision of the first 1 to 50,
averaged over heads. The middle panel keeps one node of each family of
near-duplicates (50% overlap, `cleangat.twins`) and counts again.

**What came out.**

- **The rule counting puts first is right 21% of the time on ROBOKOP;
  DistMult's is right 2% of the time**, like shuffled weights. On FB15k-237 it
  is 27% against 15%, again like shuffled weights.
- **Collapsing near-duplicates changes little** (20% and 2%). Good two-step
  rules are not a product of the lipid families: 37,884 of the 38,227 rules
  keep at least half their confidence.
- **DistMult does not find good rules that counting underrates.** Counting
  lists every supported rule, so it cannot miss one, only rank it low. Among
  rules of similar confidence, closeness says nothing about held-out precision
  (partial rank correlation -0.02 on ROBOKOP and -0.03 on FB15k-237, with
  standard errors of 0.01 and 0.03).

![Of the compositions DistMult finds closest, how many are good rules](figures/distmult-rules-proposals.png)

**With no counting at all, DistMult is better than nothing on ROBOKOP.** Here
it chose from all 117,401 compositions that have any path, and each was judged
by its best direction. Of its 100 closest, 38% have confidence of 0.1 or more,
against 9% for shuffled weights and 2% overall. A third of those 100 contain
the head relation itself, such as "similar to a drug that treats Y, so treats
Y". That is copying, written as a rule. Without compositions that hold the
head's fact it is 22% against 2%. On FB15k-237 there is no such effect.

## 3. The paper's own recipe

![Closeness prunes, counting ranks](figures/distmult-rules-prune.png)

[Yang et al.](https://arxiv.org/abs/1412.6575) do not rank rules by closeness.
They use Euclidean distance to cut about 60,000 possible rules to 3,900, then
rank those by counted confidence, and compare with AMIE.

**What was done.** The same: keep the closest 6.5%, rank by confidence, and
take the first N new pairs predicted. The control prunes with shuffled weights.
The blue line does not prune.

**What came out.**

- **On FB15k-237 the pruning keeps good rules:** 68% of the first 3,000
  predictions are held-out edges, above all 20 shuffles (27% on average, 50%
  at best). By 10,000 it is inside their range.
- **Not pruning is better at every point**: 90% at 3,000.
- **On ROBOKOP the pruning throws the best rules away**: 3% at 3,000, below
  every shuffle, against 98% with no pruning.

So the method shows a real effect about where the paper reports one, but its
gain is in having fewer rules to count. Counting them all is now cheap. This is
not a replication: the paper used FB15k-401, 100 numbers per node, node vectors
held at unit length and a margin loss. AMIE itself was not run.

## 4. Rules as a predictor

![Test MRR by best stand-in overlap on ROBOKOP](figures/distmult-rules-overlap.png)

**What was done.** For each relation, each method's first 5, 20 or 100 rules
scored the same candidates every other model ranks. Rules were combined in four
ways: the best rule's confidence, treating rules as independent chances,
counting paths, and a logistic model per relation fitted on training edges. The
number of rules, the combination and the weight given to rules beside DistMult
were chosen on validation; everything below is test. Overall MRR is on all
369,619 test edges, and the split by overlap on 30,000 of them. Our DistMult
ranks match the saved ones on more than 99.99% of queries.

| ROBOKOP, test MRR | All edges | Twin | No twin | No stand-in at all |
|---|---|---|---|---|
| Similarity lookup | 0.373 | 0.659 | 0.146 | 0.006 |
| Rules by counting (confidence) | 0.206 | 0.261 | 0.161 | 0.173 |
| Rules chosen by DistMult | 0.191 | 0.233 | 0.162 | 0.163 |
| DistMult | 0.543 | 0.881 | 0.275 | 0.163 |
| DistMult + rules by counting (lift) | 0.579 | 0.893 | 0.331 | 0.272 |
| DistMult + rules chosen by DistMult | 0.577 | 0.892 | 0.327 | 0.254 |

There are 16,561 edges with no twin in the sample, and 586 with no stand-in.

- **Rules reach most edges but rank them badly.** Some rule leads to the true
  answer for 74% of queries with no twin.
- **The gain is largest at low overlap** and gone above 0.8, where DistMult is
  already near 1.
- For scale: DistMult with 512 numbers per node scores 0.585 overall and 0.325
  with no twin on validation, and free vectors plus text 0.562 and 0.304
  ([why DistMult wins](distmult.md)). Rules were not added to either.

![What each rule set adds on edges with no twin](figures/distmult-rules-gain.png)

Left: test edges with no twin, bars of two standard errors over edges. Right:
the relations the gain comes from. "Holds the head's fact" means that one of
the two steps is the head relation, or one that records much the same fact.

- **Nearly all of the gain comes from rules that pass the head relation along**: +0.056
  from rules with the head's fact in the body, +0.006 from rules without. An
  example is "a gene is involved in a process that is a kind of Y, so it is
  involved in Y". This is still taking an edge that is already there and moving
  it, but to a neighbour and not to a look-alike.
- **Rules built only from other relations help where there is nothing to copy.**
  On the 586 edges with no stand-in they take DistMult from 0.163 to 0.222.
- **DistMult's choice of rules is worth as much as counting by confidence**
  (+0.053 each), and more than any of five shuffles (+0.010 to +0.036). It ranks
  the largest rules of `has_phenotype`, `actively_involved_in` and `catalyzes`
  at or near the top. Those carry the prediction, and an average over all rules
  hides them.
- **Where it comes from.** `has_phenotype` alone gives 45% of the gain (+0.21
  on its 2,038 edges). Leaving that relation out, the gain is 0.035.
  `actively_involved_in` is next, through the Gene Ontology hierarchy.

### The rule behind the largest gain

A gene associated with a disease that has a phenotype has the phenotype:
confidence 0.80, held-out precision 0.46. DistMult ranks it third of 686 rules
for `has_phenotype`.

Over the whole graph, 97% of the 255,981 edges from a gene to something it "has
as a phenotype" are such a path, and 88% of the pairs such a path joins are
edges. We take this to mean the edges were made by joining the other two sets.
We did not check the source files. A model that fills these in has rediscovered
a join, not predicted biology.

### FB15k-237

![Test MRR by best stand-in overlap on FB15k-237](figures/distmult-rules-overlap-fb15k237.png)

- Rules alone score 0.24 against DistMult's 0.59. Added, they give +0.006.
- Rules chosen by shuffled weights do as well. Most relations have fewer than
  100 supported rules, so at that size the methods hold nearly the same rules.

## 5. The rules themselves

The 20 most confident rules that explain at least 100 edges, beat popularity
and random held-out pairs five times over, keep half their confidence with
near-duplicates collapsed, and have no body relation that records the head's
own fact. 902 rules pass; near-repeats are shown once. "DistMult's place" is
the share of the head's rules that DistMult ranks above it: 0 is first, 0.5 is
guessing. The example is a held-out edge from x to y, with the node between.

| | Rule | Confidence | Held-out precision | DistMult's place | Example: x, middle, y |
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

**These look like how the data was assembled, more than like biology.**

- **1 to 7 and 10, 12, 13, 16 to 18 restate ontology structure.** The Gene
  Ontology has terms such as "positive regulation of X", placed under
  "regulation of X", with links from both to X.
- **8 looks like the same kind of thing for diseases:** a mitochondrial disease
  is linked to the mitochondrion, and its genes are located there.
- **11 and 20 are reactions**: two genes that take part in one reaction
  interact physically.
- **9, 14, 15 and 19 are pharmacology**, and the closest to a biological
  statement: IL-23 is the product of IL23A, which acts on IL23R. But 9, 15 and
  19 join a protein stored as a gene to the same protein stored as a molecule,
  so they mostly say that one fact was entered twice. 14 says that a drug's
  target is a target for the disease the drug treats, which may be how such
  targets are defined.
- DistMult's median place for the 902 rules is 0.36, a little better than
  guessing.

These readings are ours, from the names. We did not trace the sources.

## What remains unknown

- **Whether the gain is special to rules.** We did not add the similarity
  lookup, text or a larger vector to the same mix, so we cannot say rules bring
  something those would not.
- **Longer rules, and rules that name a node** ("anything linked to the liver").
  Published rule miners lean on the second kind. Neither was tried.
- **Whether a model trained as the paper's was would give better weights.** Unit
  length node vectors were not tried.
- **How many other ROBOKOP relations are stored joins.** We checked one.
- One DistMult per graph, one seed.

## Where things are

- Code: `src/cleangat/path_rules.py` (counting, choosing, ranking) and
  `path_rules_page.py` (analysis, figures); `slurm/hatteras/path-rules.sh` runs
  it.
- Data: `data/distmult_rules/<graph>/` in the main checkout, not in git. Rank
  files are on Hatteras under `~/cleangat/distmult-rules/<graph>/`.
