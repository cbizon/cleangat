# Is a unit's strongest 200 different from 200 random nodes?

*Supplement to [where-we-are.md](../where-we-are.md), section 9.2. A new
analysis, run 21 December on the pilot's units. It needs no labels: it looks
only at which nodes a unit picks out. Figure made by
`python -m cleangat.pilot_report`.*

## The question

A labeller is shown the 200 nodes where a unit is highest and asked what they
have in common. Before asking whether the explanation is good, ask something
simpler: **do those 200 nodes have more in common than 200 nodes picked at
random?** And if node type is the only thing they share, than 200 random
nodes of the same types?

## What was run

For each of the 90 pilot units, and for each of its two poles (180 poles),
three sets of 200 nodes:

1. **Strongest 200.** The 200 nodes where the unit is highest (or lowest),
   exactly as the dossier lists them.
2. **Random, same types.** 200 nodes drawn at random, with the same number of
   each node type as set 1. If set 1 is 150 pathways and 50 genes, so is
   this.
3. **Random.** 200 nodes drawn at random with no constraint.

For each set, four measures of how alike its nodes are. None of them uses a
label or a rule.

| Measure | How it is computed | Alike means |
|---|---|---|
| Text similarity | cosine between the text embeddings of every pair of nodes, averaged | higher |
| One source | share of the 200 from the single commonest source vocabulary (SMPDB, CHEBI, GO, ...) | higher |
| Distinct families | group near-duplicate nodes into families; count how many equally sized families the set is worth | lower |
| Spread of connectedness | standard deviation of log(1 + number of edges) across the 200 | lower |

## The result

![Strongest 200 against random](figures/strongest-against-random.png)

Each dot is one pole. The first three columns are the strongest 200 of real
channels, random blends and untrained channels. The last two are the random
sets.

Medians:

| | Real channel | Random blend | Untrained channel | Random, same types | Random |
|---|---|---|---|---|---|
| Text similarity | 0.41 | 0.42 | 0.33 | 0.34 | 0.31 |
| One source | 0.54 | 0.67 | 0.43 | 0.46 | 0.23 |
| Distinct families (of 200) | 121 | 104 | 172 | 176 | 155 |
| Spread of connectedness | 0.59 | 0.62 | 0.51 | 1.00 | 1.19 |

Each pole compared with its own same-types random set:

| | Real channel (132 poles) | Random blend (24) | Untrained channel (24) |
|---|---|---|---|
| Text similarity higher by more than 0.10 | 49 (37%) | 11 (46%) | 1 (4%) |
| Fewer than half as many families | 46 (35%) | 10 (42%) | 2 (8%) |
| Connectedness less spread | 114 (86%) | 16 (67%) | 23 (96%) |

## What it shows

**Node type does a lot of the work.** Compare the two random columns. Just
matching node types takes "one source" from 0.23 to 0.46. Some same-types
random sets are highly alike in text (the grey dots up to 0.7) and collapse
to a handful of families. That happens when the types are mostly pathways:
91% of the graph's pathways come from one source, SMPDB, and much of that is
lipid pathways that differ only in a fatty-acid chain. So 200 random pathways
already look alike.

**Real channels: about a third of poles are clearly more alike than chance.**
For the rest, the strongest 200 look like a random draw of the same node
types on text, source and families. The real-channel column is two groups: a
dense clump near the random level, and a long tail of very alike poles
(text similarity up to 0.99, a single family). Those tail poles are the
blocks: one lipid series.

**Random blends look like real channels.** The same two groups, the same
proportions.

**Untrained channels look like random nodes of the same types, in what they
are about.** On text, source and families they are indistinguishable from the
same-types random column. One pole in 24 is clearly more alike in text.

**But untrained channels pick nodes that are alike in how connected they
are.** Their spread of connectedness is the lowest of all (0.51, against 1.00
for same-types random), and lower than random in 23 of 24 poles. Real
channels and blends show the same thing less strongly.

## What it means for the labelling

- **Every kind of unit selects on connectedness.** A labeller can always
  write a rule about degree or neighbour counts, for a real channel or a
  fake one, and it will score. That is likely a large part of why untrained
  channels get rules with 36% to 38% precision while their strongest nodes
  share no theme.
- **For about two thirds of real-channel poles, the strongest 200 have
  nothing obvious in common beyond node type and connectedness.** Whatever a
  labeller writes about them has to be a pattern in graph structure, or it
  is a story.
- **The poles that are clearly alike are mostly one family repeated.** Those
  are easy to label and score well, and they are the `block` verdict.
- **This suggests the third control you asked about.** A unit made by
  shuffling a real channel's values among nodes of the same type has exactly
  the real unit's node-type profile and nothing else. Its strongest 200 are
  the "random, same types" column here. If labellers write rules for those
  that score, the scoring is broken; if they write `unclear`, that calibrates
  how often a labeller invents a pattern. It needs labelling to find out.

## Limits

- 200 nodes is the dossier's listing, not the 1% that precision is scored
  against (about 1,580). The comparison has not been repeated at 1%.
- The four measures are the ones the dossier already had to hand. A pole can
  be alike in a way none of them captures, for example sharing one
  neighbour.
- One random draw per pole. The random columns would move slightly with
  another seed.
