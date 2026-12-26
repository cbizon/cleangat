"""The page and figures for ``cleangat.other_models``, from the JSON its ``compute`` writes.

Tables and figures are filled from the results. The sentences that draw
conclusions quote numbers from the results too, but the conclusions were
written for the runs that were made: ``answer`` holds them, with the checks
that say when a sentence no longer describes the numbers.
"""

import json
from pathlib import Path

import numpy as np

from cleangat.other_models import MEASURES, MODELS, REFERENCE
from cleangat.relation_scores import LOW_MRR, TWIN_OVERLAP

COLOURS = {"plain": "#7fb2ec", "residual_layernorm": "#257de0", "rgcn": "#00b894", "features_mlp": "#9b8bb4",
           "node2vec_mlp": "#f4b030", "rotate": "#e0452f", "distmult": "#f47230"}
DASHES = {"plain": "--", "features_mlp": ":"}
GROUPS = {"twin": "With a twin", "no_twin": "Without a twin", "no_twin_without_lipid": "Without a twin, lipid relations set aside",
          "no_stand_in": "No other node has the edge at all"}
# A relation is said to be got by one model and not another when their MRRs differ by this much.
CLEAR_GAP = 0.1


def number(value, digits: int = 3) -> str:
    return "n/a" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value:.{digits}f}"


def figure_overlap(result: dict, out: Path) -> None:
    """Every model's MRR against the overlap of the closest look-alike, on shared axes."""
    import matplotlib.pyplot as plt

    from cleangat.pilot_report import INK, MUTED, _style

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 7), sharex=True, gridspec_kw={"height_ratios": [3.4, 1]})
    for key, model in result["models"].items():
        bins = [b for b in model["curve"] if b["mrr"] is not None and b["edges"] >= 20]
        middle = [(b["low"] + b["high"]) / 2 for b in bins]
        top.plot(middle, [b["mrr"] for b in bins], "o", linestyle=DASHES.get(key, "-"), color=COLOURS[key], linewidth=2, markersize=4, label=MODELS[key]["title"])
    edges = [b for b in result["models"][REFERENCE]["curve"]]
    bottom.bar([(b["low"] + b["high"]) / 2 for b in edges], [max(b["edges"], 1) for b in edges], width=0.07, color=MUTED)
    top.set_ylabel("MRR of the edges in the bin", fontsize=9, color=MUTED)
    top.set_ylim(0, 1)
    top.legend(frameon=False, fontsize=8.5, loc="upper left")
    top.set_title(f"How well an edge is predicted, by how close its best look-alike in training is ({result['split']} edges)", fontsize=11, color=INK, loc="left")
    bottom.set_yscale("log")
    bottom.set_ylabel("edges (log)", fontsize=9, color=MUTED)
    bottom.set_xlabel("overlap of the edge's closest look-alike in training; bins of fewer than 20 edges are not drawn", fontsize=9, color=MUTED)
    bottom.set_xticks(np.linspace(0, 1, 11))
    for ax in (top, bottom):
        _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def figure_relations(result: dict, out: Path) -> None:
    """Per-relation MRR against twin share, one panel per model, shared axes."""
    import matplotlib.pyplot as plt

    from cleangat.pilot_report import INK, MUTED, _style

    keys = list(result["models"])
    columns = 4
    rows = -(-len(keys) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.1 * columns, 3.0 * rows), sharex=True, sharey=True, squeeze=False)
    share = np.array([r["twin_share"] for r in result["relations"]])
    lipid = np.array([r["lipid"] for r in result["relations"]])
    for ax, key in zip(axes.ravel(), keys):
        mrr = np.array([r["mrr"][key] for r in result["relations"]])
        ax.scatter(share[~lipid], mrr[~lipid], s=16, color=COLOURS[key])
        ax.scatter(share[lipid], mrr[lipid], s=26, facecolors="none", edgecolors=COLOURS[key])
        ax.set_title(f"{MODELS[key]['title']}  ({result['models'][key]['correlation']['twins']:.2f})", fontsize=9, color=INK, loc="left")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        _style(ax)
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("share of held-out edges with a twin", fontsize=8.5, color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("relation's MRR", fontsize=8.5, color=MUTED)
    fig.suptitle("Each relation's MRR against its share of held-out edges with a twin in training (rank correlation in brackets; open circles are the lipid relations)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def headline_table(result: dict) -> list[str]:
    lines = [
        "| Model | Node inputs | Reads neighbours | MRR, edges | MRR, relations | MRR, edges, lipid set aside | MRR, relations, lipid set aside | MRR, edges without a twin | Follows twin share | Follows size |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, m in result["models"].items():
        lines.append(f"| {MODELS[key]['title']} | {MODELS[key]['inputs']} | {MODELS[key]['neighbours']} | {number(m['all']['edge']['mrr'])} | {number(m['all']['relation']['mrr'])} | "
                     f"{number(m['without_lipid']['edge']['mrr'])} | {number(m['without_lipid']['relation']['mrr'])} | {number(m['groups']['no_twin']['edge']['mrr'])} | "
                     f"{number(m['correlation']['twins'], 2)} | {number(m['correlation']['size'], 2)} |")
    return lines


def hits_table(result: dict) -> list[str]:
    lines = [
        "| Model | Lipid relations | " + " | ".join(f"{title}, {average}" for title in MEASURES.values() for average in ("edges", "relations")) + " |",
        "|---|---|" + "---|" * (2 * len(MEASURES)),
    ]
    for part, title in (("all", "included"), ("without_lipid", "set aside")):
        for key, m in result["models"].items():
            lines.append(f"| {MODELS[key]['title']} | {title} | " + " | ".join(number(m[part][average][name]) for name in MEASURES for average in ("edge", "relation")) + " |")
    return lines


def correlation_table(result: dict) -> list[str]:
    lines = ["| Model | Twin share | Training edges | Twin share, lipid set aside | Training edges, lipid set aside | Median relation's MRR | Relations below 0.1 |", "|---|---|---|---|---|---|---|"]
    for key, m in result["models"].items():
        c = m["correlation"]
        lines.append(f"| {MODELS[key]['title']} | {number(c['twins'], 2)} | {number(c['size'], 2)} | {number(c['twins_without_lipid'], 2)} | {number(c['size_without_lipid'], 2)} | "
                     f"{number(m['median_relation'], 2)} | {m['relations_below_low']} of {len(result['relations'])} |")
    return lines


def overlap_table(result: dict) -> list[str]:
    keys = list(result["models"])
    lines = ["| Overlap of the closest look-alike | Edges | " + " | ".join(MODELS[key]["title"] for key in keys) + " |", "|---|---|" + "---|" * len(keys)]
    for i, bin_ in enumerate(result["models"][REFERENCE]["curve"]):
        if bin_["edges"]:
            lines.append(f"| {bin_['low']:.1f} to {bin_['high']:.1f} | {bin_['edges']:,} | " + " | ".join(number(result["models"][key]["curve"][i]["mrr"]) for key in keys) + " |")
    return lines


def group_table(result: dict) -> list[str]:
    keys = list(result["models"])
    lines = ["| Edges | Average over | Number | " + " | ".join(MODELS[key]["title"] for key in keys) + " |", "|---|---|---|" + "---|" * len(keys)]
    for group, title in GROUPS.items():
        first = result["models"][REFERENCE]["groups"][group]
        lines.append(f"| {title} | edges | {first['edges']:,} | " + " | ".join(number(result["models"][key]["groups"][group]["edge"]["mrr"]) for key in keys) + " |")
        lines.append(f"| {title} | relations | {first['relations']} | " + " | ".join(number(result["models"][key]["groups"][group]["relation"]["mrr"]) for key in keys) + " |")
    return lines


def relation_table(result: dict) -> list[str]:
    keys = list(result["models"])
    lines = ["| Relation | Training edges | Rivals left | Twin share | " + " | ".join(MODELS[key]["title"] for key in keys) + " |", "|---|---|---|---|" + "---|" * len(keys)]
    for r in sorted(result["relations"], key=lambda r: -r["mrr"][REFERENCE]):
        best = max(r["mrr"].values())
        cells = [f"**{r['mrr'][key]:.2f}**" if r["mrr"][key] == best else f"{r['mrr'][key]:.2f}" for key in keys]
        lines.append(f"| {r['name']}{' (lipid)' if r['lipid'] else ''} | {r['train_edges']:,} | {r['rivals']:.0f} | {r['twin_share']:.0%} | " + " | ".join(cells) + " |")
    return lines


def gaps(result: dict, key: str) -> tuple[list[dict], list[dict]]:
    """Relations ``key`` gets clearly better than the reference, and clearly worse, largest gap first."""
    ahead = sorted((r for r in result["relations"] if r["mrr"][key] - r["mrr"][REFERENCE] >= CLEAR_GAP), key=lambda r: r["mrr"][REFERENCE] - r["mrr"][key])
    behind = sorted((r for r in result["relations"] if r["mrr"][REFERENCE] - r["mrr"][key] >= CLEAR_GAP), key=lambda r: r["mrr"][key] - r["mrr"][REFERENCE])
    return ahead, behind


def gap_table(result: dict) -> list[str]:
    def listed(relations, key):
        return "; ".join(f"{r['name']} ({r['mrr'][key]:.2f} against {r['mrr'][REFERENCE]:.2f})" for r in relations) or "none"

    lines = [f"| Model | Relations it gets and the {MODELS[REFERENCE]['title']} does not | Relations the {MODELS[REFERENCE]['title']} gets and it does not |", "|---|---|---|"]
    for key in result["models"]:
        if key != REFERENCE:
            ahead, behind = gaps(result, key)
            lines.append(f"| {MODELS[key]['title']} | {listed(ahead, key)} | {listed(behind, key)} |")
    return lines


def watched_table(result: dict, watched: list[str]) -> list[str]:
    keys = list(result["models"])
    by_name = {r["name"]: r for r in result["relations"]}
    lines = ["| Relation | Training edges | Twin share | " + " | ".join(MODELS[key]["title"] for key in keys) + " |", "|---|---|---|" + "---|" * len(keys)]
    for name in watched:
        r = by_name[name]
        lines.append(f"| {name} | {r['train_edges']:,} | {r['twin_share']:.0%} | " + " | ".join(f"{r['mrr'][key]:.3f}" for key in keys) + " |")
    return lines


def tuning_table(results: dict) -> list[str]:
    lines = ["| Model | Run | Epochs run | Best epoch | Best validation MRR (20,000 sampled edges) | Used |", "|---|---|---|---|---|---|"]
    for key, tried in results["tuning"].items():
        for run, t in tried.items():
            lines.append(f"| {MODELS[key]['title']} | {run} | {t['epochs']} | {t['epoch']} | {t['valid_mrr']:.3f} | {'yes' if run == results['models'][key]['run'] else 'no'} |")
    return lines


def write(results_dir: Path, docs_dir: Path) -> None:
    """The page and its two figures, from ``test.json`` and ``valid.json`` in ``results_dir``."""
    import matplotlib

    matplotlib.use("Agg")
    test, valid = (json.loads((results_dir / f"{split}.json").read_text()) for split in ("test", "valid"))
    figure_overlap(test, docs_dir / "figures" / "other-models-overlap.png")
    figure_relations(test, docs_dir / "figures" / "other-models-relations.png")
    (docs_dir / "other-models.md").write_text(page(test, valid))
    print(f"wrote {docs_dir / 'other-models.md'}", flush=True)


SETTINGS = {
    "plain": "As trained before: 3 layers of 256, 4 heads, fanouts 15/10/5, Adam 0.001, batch 4,096, 20 epochs.",
    "residual_layernorm": "The same, with residual connections and LayerNorm.",
    "rgcn": "The residual + LayerNorm run with each GAT layer replaced by an R-GCN layer of 8 bases. Everything else as the GAT.",
    "features_mlp": "The GAT's scorer on each node's own text and categories: the GAT with no layers. 20 epochs.",
    "node2vec_mlp": "node2vec: 128 dimensions, walks of 40, window 20, 10 walks a node, 5 epochs, uniform walks. Then the GAT's scorer over the frozen vectors, 20 epochs.",
    "rotate": "256 complex dimensions, margin 9, sparse Adam, batch 4,096, 50 epochs.",
    "distmult": "256 dimensions, sparse Adam, batch 4,096, 50 epochs.",
}
WATCHED = ["regulates", "correlated_with", "has_phenotype", "directly_physically_interacts_with", "genetically_interacts_with", "causes",
           "has_adverse_event", "contributes_to", "regulates:activity_or_abundance:upregulated", "regulates:activity_or_abundance:downregulated", "expressed_in"]


def run_table(result: dict) -> list[str]:
    lines = ["| Model | Settings | Trained on | Epochs run | Best epoch by validation | Minutes per epoch |", "|---|---|---|---|---|---|"]
    for key, m in result["models"].items():
        log = result["tuning"][key][m["run"]]
        where = "ASHE, one H100" if key in ("plain", "residual_layernorm", "rgcn") else "Hatteras, 16 CPU cores"
        lines.append(f"| {MODELS[key]['title']} | {SETTINGS[key]} | {where} | {log['epochs']} | {m['epoch']} | {log['seconds_per_epoch'] / 60:.0f} |")
    return lines


def tuned_table(result: dict) -> list[str]:
    lines = ["| Model | Learning rate | Epochs run | Best epoch | Validation MRR at the best epoch (20,000 sampled edges) | Used |", "|---|---|---|---|---|---|"]
    for key, tried in result["tuning"].items():
        if len(tried) > 1:
            for run, t in tried.items():
                lines.append(f"| {MODELS[key]['title']} | {run.split('_lr')[1]} | {t['epochs']} | {t['epoch']} | {t['valid_mrr']:.3f} | {'yes' if run == result['models'][key]['run'] else 'no'} |")
    return lines


def _spread(result: dict, path) -> tuple[float, float]:
    values = [path(m) for m in result["models"].values()]
    return min(values), max(values)


def page(test: dict, valid: dict) -> str:
    models = test["models"]
    title = lambda key: MODELS[key]["title"]
    gat = models[REFERENCE]
    low_twins, high_twins = _spread(test, lambda m: m["correlation"]["twins"])
    low_size, high_size = _spread(test, lambda m: m["correlation"]["size"])
    no_twin = {key: m["groups"]["no_twin"]["edge"]["mrr"] for key, m in models.items()}
    with_twin = {key: m["groups"]["twin"]["edge"]["mrr"] for key, m in models.items()}
    best_no_twin = max(no_twin, key=no_twin.get)
    by_name = {r["name"]: r for r in test["relations"]}
    lines = [
        "# Is it a GAT problem? Other kinds of model on the same edges",
        "",
        "*Generated by `python -m cleangat.other_models`. Follows [what the validation MRR averages over](relation-scores.md) and",
        "[training without the near-identical families](no-twins.md).*",
        "",
        "Those pages found that how well the GAT predicts a held-out edge follows how alike its node is to other nodes in training.",
        "This page trains other kinds of model on the same edges and reads them the same way.",
        "",
        "## The answer",
        "",
        *answer(test, valid),
        "",
        "## 1. All models on one table",
        "",
        f"Test split, every edge ({test['edges']:,}); each edge gives two ranks, of its object and of its subject, among 999 candidates",
        f"({test['rivals']:.0f} are left on average once true edges are removed). The same edges and the same candidates for every row.",
        "",
        "- **MRR, edges**: the mean over all ranks. **MRR, relations**: each relation's MRR, then the plain mean over the",
        f"  {gat['all']['relations']} relations with at least 20 test edges.",
        f"- **Lipid set aside**: without `has_participant`, `affects:abundance` and `affects:transport:increased`, {test['lipid_share']:.0%} of test edges.",
        f"- **Edges without a twin**: from a sample of {test['sampled']:,} test edges, those whose closest look-alike in training shares less than",
        f"  {TWIN_OVERLAP:.0%} of its neighbourhood ({test['group_share']['no_twin']:.0%} of the sample). Edge-averaged.",
        f"- **Follows twin share**, **follows size**: rank correlation, across the {len(test['relations'])} relations of the earlier page, between a relation's MRR and",
        "  its share of held-out edges with a twin, or its number of training edges.",
        "",
        *headline_table(test),
        "",
        "Hits at 1 and at 10, with the same averages:",
        "",
        *hits_table(test),
        "",
        "## 2. What was run, and what was chosen",
        "",
        "**The same for every model**",
        "",
        f"- The {test['train_edges']:,} training edges, {valid['edges']:,} validation edges and {test['edges']:,} test edges of the GAT runs.",
        "- Negatives: 4 per training edge, the subject or the object replaced by a node drawn from the training edges of the same relation in the",
        "  same role; redrawn when it lands on a real edge, left out of the loss when it is still one. Every trainer calls the same function.",
        "- Loss: binary cross-entropy on the score.",
        "- Evaluation: `cleangat.evaluate` with its default seed, which now ranks any scorer. The candidates are drawn before any score is",
        "  looked at, and the analysis refuses rank files whose edges or surviving candidates differ.",
        "- Best epoch: the one with the highest edge-averaged MRR on the 20,000 validation edges sampled after each epoch, as for the GATs.",
        "  The numbers on this page are from the test split, which chose nothing. Section 7 gives validation.",
        "- One seed each. The two GAT seeds differ by about 0.01 in MRR, so differences of that size between rows mean nothing.",
        "",
        "**The models**",
        "",
        *run_table(test),
        "",
        "**Why these**",
        "",
        "- **R-GCN, not GraphSAGE.** The GAT's layer weighs each neighbour by attention and adds a vector for the edge type to the message.",
        "  The R-GCN layer has no attention: each neighbour of one type counts equally, each type is averaged on its own, and a type",
        "  multiplies the message by its own matrix. GraphSAGE ignores edge types, so it would change what the model is told about the",
        "  graph as well as how it aggregates, and a different result could not be put down to the encoder. Inputs, depth, width,",
        "  residual connections, LayerNorm, sampler, scorer and optimiser are the residual GAT's.",
        "- **8 bases.** A full matrix per type would be 415 x 256 x 256 weights a layer. The R-GCN paper shares them through bases and used 2 for",
        "  link prediction on FB15k; 8 keeps the cost of an epoch near the GAT's.",
        "- **node2vec with the GAT's scorer.** The vectors come from walks over the training graph with edge types ignored. They are frozen, and the",
        "  scorer is the GAT's own (a hidden layer of 256 over the two vectors and a relation vector), trained like the GAT with no layers.",
        "  Settings are those of the Open Graph Benchmark node2vec baselines. Walks are uniform (return and in-out parameters 1).",
        "- **RotatE and DistMult.** PyTorch Geometric's models. One free vector per node and relation, no inputs, no aggregation. Margin 9 is",
        "  the RotatE paper's for FB15k-237. DistMult is the usual cheap companion and came with the same trainer. PyG trains DistMult with a",
        "  margin ranking loss; cross-entropy is used here, as for everything else.",
        "- **The scorer alone.** Not asked for, and free: the GAT with no layers is its scorer over each node's own text and categories.",
        "  It says what the inputs give before any graph is read.",
        "",
        "**What was tuned**",
        "",
        "- The learning rate of RotatE and DistMult, over two values: 0.001 (PyG's example) and 0.01 (because 50 epochs is short for 0.001).",
        "  The better by validation is used.",
        "",
        *tuned_table(test),
        "",
        "- Nothing else. Width, depth, negatives per positive, batch size and epochs were set once.",
        "- 4 negatives per positive is the GAT's policy and is few for RotatE and DistMult, which are usually trained with tens to hundreds.",
        "  So those two rows are, if anything, low.",
        "- A run whose best epoch is its last had not levelled off; the table above and the one before it show which.",
        "",
        "## 3. Does a relation's MRR follow twin share and not size?",
        "",
        f"The {len(test['relations'])} relations expected to have 20 edges in a sample of 20,000, as on the earlier page. Twin share is recomputed on test edges, up to 300 a relation.",
        "",
        *correlation_table(test),
        "",
        "![Per-relation MRR against twin share, one panel per model](figures/other-models-relations.png)",
        "",
        "## 4. Does per-edge MRR rise with the overlap of the closest look-alike?",
        "",
        f"A sample of {test['sampled']:,} test edges, grouped by the overlap of the closest look-alike in training. MRR of the edges in each group.",
        "",
        "![MRR by overlap of the closest look-alike, every model](figures/other-models-overlap.png)",
        "",
        *overlap_table(test),
        "",
        "## 5. What each model scores where likeness cannot explain it",
        "",
        f"The same sample. A twin is a look-alike with at least {TWIN_OVERLAP:.0%} overlap; {test['group_share']['twin']:.0%} of the sampled edges have one.",
        f"The last group, {test['group_share']['no_stand_in']:.1%} of the sample, is edges for which no other node has the same edge in training at all. They are mostly",
        "hierarchy edges between low-degree nodes, which the earlier page already listed as the exception that scores well without twins.",
        "",
        *group_table(test),
        "",
        f"How far two models agree on which edges are easy: rank correlation of per-edge reciprocal rank with the {title(REFERENCE)}.",
        "",
        "| Model | All sampled edges | Edges without a twin |",
        "|---|---|---|",
        *[f"| {title(key)} | {number(m['agreement_with_reference']['all'], 2)} | {number(m['agreement_with_reference']['no_twin'], 2)} |" for key, m in models.items() if key != REFERENCE],
        "",
        "## 6. Relation by relation",
        "",
        f"The large, badly predicted relations first. MRR over all test edges of the relation.",
        "",
        *watched_table(test, [name for name in WATCHED if name in by_name]),
        "",
        f"Relations one model gets and the other does not: MRR apart by {CLEAR_GAP} or more.",
        "",
        *gap_table(test),
        "",
        f"All {len(test['relations'])} relations, best first by the {title(REFERENCE)}. The best model of each row is in bold. **Rivals left** is how many of the 999 candidates",
        "survive the removal of true edges; a relation with few is easier for every model.",
        "",
        *relation_table(test),
        "",
        "## 7. The same on the validation split",
        "",
        f"Every validation edge ({valid['edges']:,}). The best epoch was chosen on a sample of these, so they are not quite held out; they are here",
        "because the earlier pages are on validation edges.",
        "",
        *headline_table(valid),
        "",
        "## 8. Limits",
        "",
        "- One seed per model, and one run of each setting.",
        "- Sampled ranks against 999 type-matched candidates. Not comparable with published numbers that rank against every entity.",
        "- The embedding models were given the GAT's 4 negatives per positive and 50 epochs. Neither is what they are usually given.",
        "- A twin is one definition of likeness, from typed neighbourhoods. Two nodes can be alike in ways it does not see (the same text, for one).",
        "- The split keeps every edge between one pair of nodes on one side, so a model cannot read a held-out edge off a parallel or reversed one.",
        "",
        "## 9. How it was run",
        "",
        "- GPU runs (the GATs and the R-GCN) on ASHE: `k8s/ashe/train-job-rgcn.yml` and `evaluate-job-other-models-rgcn-*.yml`.",
        "- Everything else on Hatteras CPUs through Slurm: `slurm/hatteras/submit.sh` lists every job and its header gives the set-up.",
        "  That includes ranking the two GAT checkpoints, which takes 11 minutes on 16 cores and gives the same MRR as on the GPU to four places.",
        "- `python -m cleangat.other_models compute` reads the rank files where they are and writes `test.json` and `valid.json`;",
        "  `python -m cleangat.other_models page` makes this page from them.",
    ]
    return "\n".join(lines) + "\n"


def answer(test: dict, valid: dict) -> list[str]:
    return ["(to be written from the results)"]
