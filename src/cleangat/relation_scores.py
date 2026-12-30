"""Validation MRR by relation: what the headline number averages over, and what a fairer one says.

The MRR logged during training is a mean over ranks, so each relation counts
in proportion to its edges. This module reads the per-relation MRRs that the
same log holds and reports four numbers for every run and epoch:

  - the edge-averaged MRR, as logged;
  - the edge-averaged MRR with the lipid relations set aside;
  - the relation-averaged MRR: the plain mean over relations, each once;
  - the relation-averaged MRR with the lipid relations set aside.

Runs logged before per-relation triple counts were recorded do not say how
many triples each relation had in an epoch's sample. Each epoch ranks a
uniform sample of the validation split, so the expected count is the
relation's share of the split, and that is what the edge averages here are
weighted by. It reproduces the logged MRR to within sampling noise, which
``compute`` checks.

It also asks what separates the relations a model scores well on from the
rest, with no model involved. For a held-out edge ``(s, r, o)``, a *twin* is
another node that has the same edge in training (some ``s'`` with
``(s', r, o)``, or some ``o'`` with ``(s, r, o')``) and whose training
neighbourhood mostly coincides with that of the node it stands in for. A
model that has seen the twin's edge can answer by likeness alone.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.evaluate import supported_relations
from cleangat.graph_data import Triples, load_inputs

# Relations whose edges are mostly lipid species and the SMPDB lipid pathway series.
LIPID_RELATIONS = ("has_participant", "affects:abundance", "affects:transport:increased")
RUNS = {
    "plain": {"model": "Plain", "seed": "first", "text": "yes"},
    "residual_layernorm": {"model": "Residual + LayerNorm", "seed": "first", "text": "yes"},
    "plain_seed1": {"model": "Plain", "seed": "second", "text": "yes"},
    "residual_layernorm_seed1": {"model": "Residual + LayerNorm", "seed": "second", "text": "yes"},
    "plain_random_text": {"model": "Plain", "seed": "first", "text": "no"},
    "residual_layernorm_random_text": {"model": "Residual + LayerNorm", "seed": "first", "text": "no"},
}
MEASURES = {
    "edge": "Edge-averaged",
    "edge_without_lipid": "Edge-averaged, lipid relations set aside",
    "relation": "Relation-averaged",
    "relation_without_lipid": "Relation-averaged, lipid relations set aside",
}
TWIN_OVERLAP = 0.5
LOW_MRR = 0.1
PLATEAU = range(9, 21)  # epochs over which the residual runs are flat; their spread bounds the sampling noise


def weighted_mean(values: np.ndarray, weights: np.ndarray, relations: np.ndarray) -> float:
    """Mean of ``values`` over ``relations``, each weighted by its share of ``weights``."""
    if np.isnan(values[relations]).any():
        raise ValueError(f"No MRR for relations {relations[np.isnan(values[relations])].tolist()}")
    return float((values[relations] * weights[relations]).sum() / weights[relations].sum())


def epoch_scores(row: dict, valid_counts: np.ndarray, supported: np.ndarray, lipid: np.ndarray) -> dict:
    """The four averages for one logged epoch, and how MRR is spread over the supported relations."""
    valid = row["valid"]
    per_relation = np.full(len(valid_counts), np.nan)
    for relation, value in valid["per_relation_mrr"].items():
        per_relation[int(relation)] = value
    present = np.flatnonzero(~np.isnan(per_relation))
    counts = valid_counts.astype(np.float64)
    ones = np.ones_like(counts)
    kept = supported[~np.isin(supported, lipid)]
    values = per_relation[supported]
    return {
        "epoch": row["epoch"],
        "loss": row["loss"],
        "edge": valid["mrr"],
        "edge_reconstructed": weighted_mean(per_relation, counts, present),
        "edge_without_lipid": weighted_mean(per_relation, counts, present[~np.isin(present, lipid)]),
        "relation": weighted_mean(per_relation, ones, supported),
        "relation_without_lipid": weighted_mean(per_relation, ones, kept),
        "median": float(np.median(values)),
        "below_low": int((values < LOW_MRR).sum()),
        # keyed by str, as they are after a round trip through JSON
        "per_relation": {str(r): float(per_relation[r]) for r in supported},
        "rivals": {str(r): valid["per_relation_effective_candidates"][str(r)] for r in supported},
    }


def neighbourhoods(train: Triples, num_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Each node's training neighbourhood as a CSR of (relation, direction, neighbour) codes."""
    code = np.concatenate([(2 * train.rel) * num_nodes + train.dst, (2 * train.rel + 1) * num_nodes + train.src])
    owner = np.concatenate([train.src, train.dst])
    ptr = np.zeros(num_nodes + 1, dtype=np.int64)
    np.cumsum(np.bincount(owner, minlength=num_nodes), out=ptr[1:])
    return ptr, code[np.argsort(owner, kind="stable")]


def partners(key: np.ndarray, member: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group ``member`` by ``key``: the sorted distinct keys, where each group ends, and the members in key order."""
    order = np.argsort(key, kind="stable")
    keys, start = np.unique(key[order], return_index=True)
    return keys, np.append(start, len(key)), member[order]


def best_overlap(node: int, key: int, groups: tuple, ptr: np.ndarray, code: np.ndarray, rng: np.random.Generator, sample: int) -> float:
    """Largest Jaccard overlap between ``node``'s neighbourhood and that of another member of group ``key``."""
    keys, bounds, members = groups
    at = np.searchsorted(keys, key)
    if at == len(keys) or keys[at] != key:
        return 0.0
    others = members[bounds[at] : bounds[at + 1]]
    others = others[others != node]
    if len(others) > sample:
        others = rng.choice(others, size=sample, replace=False)
    own = code[ptr[node] : ptr[node + 1]]
    best = 0.0
    for other in others:
        theirs = code[ptr[other] : ptr[other + 1]]
        shared = len(np.intersect1d(own, theirs))
        union = len(np.union1d(own, theirs))
        if union:
            best = max(best, shared / union)
    return best


def twin_overlaps(train: Triples, held_out: Triples, num_nodes: int, rng: np.random.Generator, sample: int = 20) -> np.ndarray:
    """For each held-out edge, how closely its best stand-in in training resembles the node it stands in for.

    The stand-ins for the subject of ``(s, r, o)`` are the other training
    subjects of ``(r, o)``, and likewise for the object; up to ``sample`` of
    each are compared. 1 means some other node with an identical training
    neighbourhood already has this edge; 0 means no other node has it at all.
    """
    ptr, code = neighbourhoods(train, num_nodes)
    by_object = partners(train.rel * num_nodes + train.dst, train.src)
    by_subject = partners(train.rel * num_nodes + train.src, train.dst)
    out = np.zeros(len(held_out))
    for i, (s, r, o) in enumerate(zip(held_out.src, held_out.rel, held_out.dst)):
        out[i] = max(
            best_overlap(s, r * num_nodes + o, by_object, ptr, code, rng, sample),
            best_overlap(o, r * num_nodes + s, by_subject, ptr, code, rng, sample),
        )
    return out


def relation_twin_shares(train: Triples, held_out: Triples, relations: np.ndarray, num_nodes: int, rng: np.random.Generator, twin_edges: int = 300) -> list[float]:
    """For each relation, the share of up to ``twin_edges`` of its held-out edges that have a twin in training."""
    shares = []
    for r in relations:
        edges = np.flatnonzero(held_out.rel == r)
        overlaps = twin_overlaps(train, held_out.take(rng.choice(edges, size=min(twin_edges, len(edges)), replace=False)), num_nodes, rng)
        shares.append(float((overlaps >= TWIN_OVERLAP).mean()))
    return shares


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    return float(spearmanr(a, b).statistic)


def compute(inputs_dir: Path, runs_dir: Path, seed: int = 0, twin_edges: int = 300) -> dict:
    inputs = load_inputs(inputs_dir)
    names = [entry["name"] for entry in json.loads((inputs_dir / "edge_types.json").read_text())]
    train, valid = inputs.triples["train"], inputs.triples["valid"]
    train_counts = np.bincount(train.rel, minlength=inputs.num_relations)
    valid_counts = np.bincount(valid.rel, minlength=inputs.num_relations)
    lipid = np.array([names.index(name) for name in LIPID_RELATIONS])

    runs, sample_size = {}, None
    for run in RUNS:
        rows = [json.loads(line) for line in (runs_dir / run / "metrics.jsonl").read_text().splitlines()]
        sizes = {row["valid"]["num_triples"] for row in rows}
        if len(sizes) != 1 or (sample_size is not None and sizes != {sample_size}):
            raise ValueError(f"{run} ranks {sizes} triples per epoch; expected one size shared by every run")
        sample_size = sizes.pop()
        supported = supported_relations(valid_counts, sample_size)
        runs[run] = [epoch_scores(row, valid_counts, supported, lipid) for row in rows]
        worst = max(abs(e["edge"] - e["edge_reconstructed"]) for e in runs[run])
        if worst > 0.01:
            raise ValueError(f"{run}: expected counts reproduce the logged MRR only to {worst:.3f}")

    shares = relation_twin_shares(train, valid, supported, inputs.num_nodes, np.random.default_rng(seed), twin_edges)
    relations = []
    for r, share in zip(supported, shares):
        relations.append({
            "id": int(r),
            "name": names[r],
            "lipid": names[r] in LIPID_RELATIONS,
            "train_edges": int(train_counts[r]),
            "valid_edges": int(valid_counts[r]),
            "expected_in_sample": float(valid_counts[r] * sample_size / valid_counts.sum()),
            "twin_share": share,
        })
    return {
        "sample_size": sample_size,
        "valid_edges": int(valid_counts.sum()),
        "num_relations": inputs.num_relations,
        "relations_with_valid_edges": int((valid_counts > 0).sum()),
        "lipid_share_of_valid": float(valid_counts[lipid].sum() / valid_counts.sum()),
        "supported_share_of_valid": float(valid_counts[supported].sum() / valid_counts.sum()),
        "relations": relations,
        "runs": runs,
    }


def best(epochs: list[dict], measure: str) -> dict:
    return max(epochs, key=lambda e: e[measure])


def per_relation(result: dict, run: str, measure: str = "edge") -> np.ndarray:
    """A run's per-relation MRR at its best epoch by ``measure``, in the order of ``result['relations']``."""
    at = best(result["runs"][run], measure)["per_relation"]
    return np.array([at[str(r["id"])] for r in result["relations"]])


def summary(result: dict) -> dict:
    """The numbers the page's conclusions quote."""
    relations = result["relations"]
    twins = np.array([r["twin_share"] for r in relations])
    size = np.array([r["train_edges"] for r in relations])
    rest = np.array([not r["lipid"] for r in relations])
    out = {"correlation": {}, "noise": {}}
    for run in ("plain", "residual_layernorm"):
        mrr = per_relation(result, run)
        out["correlation"][run] = {
            "twins": rank_correlation(twins, mrr),
            "size": rank_correlation(size, mrr),
            "twins_without_lipid": rank_correlation(twins[rest], mrr[rest]),
            "size_without_lipid": rank_correlation(size[rest], mrr[rest]),
        }
    for measure in MEASURES:
        spread = [np.std([e[measure] for e in result["runs"][run] if e["epoch"] in PLATEAU]) for run in ("residual_layernorm", "residual_layernorm_seed1")]
        out["noise"][measure] = float(np.mean(spread))
    return out


# --------------------------------------------------------------------------- figures and page

COLOURS = {"Plain": "#257de0", "Residual + LayerNorm": "#f47230"}
DASHES = {("first", "yes"): "-", ("second", "yes"): "--", ("first", "no"): ":"}


def run_name(run: str) -> str:
    facts = RUNS[run]
    return f"{facts['model']}, {facts['seed']} seed" + ("" if facts["text"] == "yes" else ", no text")


def figure_epochs(result: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    from cleangat.pilot_report import INK, MUTED, _style

    fig, axes = plt.subplots(1, len(MEASURES), figsize=(4.6 * len(MEASURES), 4.4), sharey=True)
    for ax, (measure, title) in zip(axes, MEASURES.items()):
        for run, epochs in result["runs"].items():
            facts = RUNS[run]
            ax.plot([e["epoch"] for e in epochs], [e[measure] for e in epochs], color=COLOURS[facts["model"]],
                    linestyle=DASHES[(facts["seed"], facts["text"])], linewidth=2, label=run_name(run))
            top = best(epochs, measure)
            ax.plot(top["epoch"], top[measure], "o", color=COLOURS[facts["model"]], markersize=5)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("epoch", fontsize=9, color=MUTED)
        ax.set_xticks(range(2, 21, 2))
        _style(ax)
    axes[0].set_ylabel("validation MRR", fontsize=9, color=MUTED)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Validation MRR by epoch under four averages. A dot marks each run's best epoch.", fontsize=11, color=MUTED, x=0.03, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def figure_spread(result: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    from cleangat.pilot_report import INK, MUTED, _style

    relations = result["relations"]
    mrr = per_relation(result, "residual_layernorm")
    lipid = np.array([r["lipid"] for r in relations])
    panels = [
        ("train_edges", "training edges in the relation (log scale)", "Relation size does not say how well a relation is predicted", True),
        ("twin_share", "share of held-out edges with a twin in training", "Whether its held-out edges have a twin does", False),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    for ax, (key, label, title, log) in zip(axes, panels):
        x = np.array([r[key] for r in relations], dtype=np.float64)
        ax.scatter(x[~lipid], mrr[~lipid], s=34, color="#257de0", label="other relations")
        ax.scatter(x[lipid], mrr[lipid], s=34, color="#f47230", label="lipid relations")
        for r, xi, yi in zip(relations, x, mrr):
            if r["lipid"] or yi > 0.6 or xi > (5e5 if log else 0.6):
                ax.annotate(r["name"], (xi, yi), xytext=(4, 4), textcoords="offset points", fontsize=7, color=MUTED)
        if log:
            ax.set_xscale("log")
        ax.set_xlabel(label, fontsize=9, color=MUTED)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        _style(ax, "both")
    axes[0].set_ylabel("validation MRR of the relation", fontsize=9, color=MUTED)
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle(f"One point per relation ({len(relations)} with enough validation edges). Residual + LayerNorm model, first seed, best epoch.",
                 fontsize=11, color=MUTED, x=0.03, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def page(result: dict) -> str:
    runs, relations = result["runs"], result["relations"]
    facts = summary(result)
    kept = [r for r in relations if not r["lipid"]]
    plain, residual = per_relation(result, "plain"), per_relation(result, "residual_layernorm")
    low = [r for r, value in zip(relations, residual) if value < LOW_MRR]

    def top(run: str, measure: str) -> str:
        at = best(runs[run], measure)
        return f"{at[measure]:.3f} ({at['epoch']})"

    lines = [
        "# What the validation MRR averages over, and what a fairer average says",
        "",
        "*Generated by `python -m cleangat.relation_scores` from the training logs. Supplement to [where-we-are.md](../where-we-are.md). No labels and no new training.*",
        "",
        "## 1. What each number is",
        "",
        f"- **What is ranked.** After each epoch, {result['sample_size']:,} of the {result['valid_edges']:,} validation edges are drawn uniformly at random,",
        "  a fresh draw each epoch. Runs with the same seed draw the same edges at the same epoch; the second-seed runs draw others.",
        "- **Against what.** For each edge the true object is ranked among 999 other objects drawn from the training objects of the same",
        "  relation, in proportion to how often each occurs, and the same is done for the subject. A candidate that is itself a true",
        "  edge is removed. So each edge gives two ranks, and a node is as common among the candidates as among the answers.",
        "- **Edge-averaged MRR**, the number quoted so far: the mean of 1/rank over all the ranks. A relation counts in proportion to its edges.",
        "- **Relation-averaged MRR**: each relation's own MRR, then the plain mean over relations. A relation counts once.",
        f"- **Lipid relations set aside**: the same two averages without {', '.join(f'`{n}`' for n in LIPID_RELATIONS)}.",
        f"  They are {result['lipid_share_of_valid']:.0%} of validation edges.",
        "",
        "**Which relations can be trusted.**",
        "",
        f"- Of {result['num_relations']} relations, {result['relations_with_valid_edges']} have any validation edge at all.",
        f"- {len(relations)} are expected to have at least 20 edges (40 ranks) in a sample of {result['sample_size']:,}. They hold",
        f"  {result['supported_share_of_valid']:.1%} of validation edges. The relation average here is over these {len(relations)} only.",
        "- The rest have too few edges for their own MRR to mean anything, and which of them appear changes from epoch to epoch.",
        "  This is a limit of the sample, not of the split: ranking every validation edge of the small relations would support more of them.",
        "- The logs do not record how many edges each relation had in an epoch's sample. The edge averages below weight each relation",
        "  by its share of the validation split, which reproduces the logged MRR to within 0.01 at every epoch of every run.",
        "- Epoch-to-epoch noise, from the residual runs after they level off (standard deviation over epochs 9 to 20): "
        + "; ".join(f"{facts['noise'][m]:.3f} {MEASURES[m].lower()}" for m in MEASURES) + ". Differences of that size are not differences.",
        "- The first-run figures quoted elsewhere (0.338 and 0.388) are from the replacement test's own sample of validation edges.",
        "  The training log has 0.331 and 0.389 at the same epochs.",
        "",
        "## 2. Best epoch of each run under each average",
        "",
        "Each cell is the best validation MRR, with the epoch it was reached in brackets.",
        "",
        "| Model | Seed | Text | " + " | ".join(MEASURES.values()) + " |",
        "|---|---|---|---|---|---|---|",
    ]
    for run in RUNS:
        lines.append(f"| {RUNS[run]['model']} | {RUNS[run]['seed']} | {RUNS[run]['text']} | " + " | ".join(top(run, m) for m in MEASURES) + " |")
    lines += [
        "",
        "![Validation MRR by epoch under four averages](figures/relation-scores-epochs.png)",
        "",
        "## 3. How MRR is spread over relations",
        "",
        f"The {len(relations)} relations with enough validation edges, best first. MRR is at each first-seed run's best epoch by the logged measure.",
        "",
        "- **Rivals left**: of the 999 candidates, how many remain after true edges are removed. A relation with few is easier to rank.",
        f"- **Twin share**: the share of held-out edges for which some other node has the same edge in training and at least {TWIN_OVERLAP:.0%}",
        "  the same training neighbourhood as the node it stands in for (section 4).",
        "",
        "| Relation | Training edges | Validation edges | Expected in the sample | Rivals left | Twin share | MRR, plain | MRR, residual + LayerNorm |",
        "|---|---|---|---|---|---|---|---|",
    ]
    rivals = best(runs["residual_layernorm"], "edge")["rivals"]
    for i in np.argsort(-residual):
        r = relations[i]
        left = rivals[str(r["id"])]
        lines.append(f"| {r['name']}{' (lipid)' if r['lipid'] else ''} | {r['train_edges']:,} | {r['valid_edges']:,} | {r['expected_in_sample']:.0f} | "
                     f"{left:.0f} | {r['twin_share']:.0%} | {plain[i]:.2f} | {residual[i]:.2f} |")
    lines += [
        "",
        "![Per-relation MRR against relation size and against twin share](figures/relation-scores-spread.png)",
        "",
        f"- Residual + LayerNorm model: median relation {np.median(residual):.2f}; {len(low)} of {len(relations)} relations below {LOW_MRR}, and they hold "
        f"{sum(r['valid_edges'] for r in low) / result['valid_edges']:.0%} of validation edges. Plain model: median {np.median(plain):.2f}, "
        f"{int((plain < LOW_MRR).sum())} below {LOW_MRR}.",
        "- With 999 candidates, a model that knows nothing scores about 0.008. Several large relations are within a few times that.",
        "",
        "## 4. What separates the relations that score well",
        "",
        "For a held-out edge `(s, r, o)`, look for a stand-in: another subject `s'` that has the edge `(s', r, o)` in training, or another",
        "object `o'` with `(s, r, o')`. Compare the training neighbourhood of the stand-in with that of the node it stands in for (the",
        f"overlap of their sets of typed, directed neighbours). The edge *has a twin* if the best stand-in shares at least {TWIN_OVERLAP:.0%}.",
        "Up to 300 validation edges per relation and 20 stand-ins per side. No model is involved.",
        "",
        "Rank correlation with per-relation MRR, across relations:",
        "",
        "| Model | Relations | Twin share | Training edges |",
        "|---|---|---|---|",
    ]
    for run in ("plain", "residual_layernorm"):
        c = facts["correlation"][run]
        lines.append(f"| {RUNS[run]['model']} | all {len(relations)} | {c['twins']:.2f} | {c['size']:.2f} |")
        lines.append(f"| {RUNS[run]['model']} | the {len(kept)} that are not lipid | {c['twins_without_lipid']:.2f} | {c['size_without_lipid']:.2f} |")
    b = {run: {m: best(runs[run], m) for m in MEASURES} for run in RUNS}
    gap = {m: b["residual_layernorm"][m][m] - b["plain"][m][m] for m in MEASURES}
    last = {run: runs[run][-1] for run in RUNS}
    lines += [
        "",
        "## 5. What it shows",
        "",
        "**The ranking of the two architectures does not change.**",
        "",
        f"- Residual + LayerNorm is ahead of plain under every average, in both seeds and without text. First seed, best epochs: by {gap['edge']:.3f}",
        f"  edge-averaged, {gap['relation']:.3f} relation-averaged, {gap['relation_without_lipid']:.3f} relation-averaged without the lipid relations.",
        "",
        "**The best epoch barely changes for the runs with text, and is later for the runs without.**",
        "",
        f"- Plain, first seed: epoch {b['plain']['edge']['epoch']} under every average, and it declines afterwards under every average",
        f"  (relation-averaged {b['plain']['relation']['relation']:.3f} at its best, {last['plain']['relation']:.3f} at epoch 20). The overfitting is real, not an effect of the weighting.",
        f"- Residual + LayerNorm: the best epoch moves from {b['residual_layernorm']['edge']['epoch']} to {b['residual_layernorm']['relation']['epoch']}, but the curve is flat from about epoch 9",
        "  to within the noise under every average. It does not overfit under any of them.",
        f"- Without text, the edge-averaged peak at epoch {b['plain_random_text']['edge']['epoch']} (plain) and {b['residual_layernorm_random_text']['edge']['epoch']} (residual) is early because of the large relations.",
        f"  Relation-averaged, the peaks are at epochs {b['plain_random_text']['relation']['epoch']} and {b['residual_layernorm_random_text']['relation']['epoch']}.",
        "",
        "**The level changes a lot.**",
        "",
        f"- The lipid relations are {result['lipid_share_of_valid']:.0%} of validation edges and are worth about 0.09 of the headline: residual model "
        f"{b['residual_layernorm']['edge']['edge']:.3f} with them, {b['residual_layernorm']['edge_without_lipid']['edge_without_lipid']:.3f} without.",
        f"- Half the relations are below {np.median(residual):.2f} in the better model, and {len(low)} of {len(relations)} are below {LOW_MRR}.",
        "",
        "**Size is not what makes a relation easy or hard. Twins are.**",
        "",
        f"- Across relations, MRR has no relation to the number of training edges (rank correlation {facts['correlation']['residual_layernorm']['size']:.2f}). `regulates` has",
        "  244,000 training edges and an MRR of 0.02; `has_phenotype` and `directly_physically_interacts_with` have about half a million each and 0.11.",
        f"- MRR follows the share of held-out edges that have a twin in training (rank correlation {facts['correlation']['residual_layernorm']['twins']:.2f}, and "
        f"{facts['correlation']['residual_layernorm']['twins_without_lipid']:.2f} with the lipid relations left out).",
        "  Where nearly every held-out edge has a twin, MRR is above 0.9. Where almost none does, it is mostly below 0.1.",
        "- The lipid block is the extreme case of this, not a separate thing. `related_to`, `temporally_related_to` and",
        "  `affects:activity:decreased` are milder cases of the same.",
        "- The exceptions without twins that still score well are small hierarchy-like relations between low-degree nodes: `precedes`,",
        "  `subclass_of`, `has_input`, `occurs_in`. `expressed_in` goes the other way: many twins, low MRR, and few rivals left.",
        "",
        "**What this means for a training change.**",
        "",
        "- The weak relations are not starved of examples, so weighting the loss evenly across relations is not aimed at the problem:",
        "  it would move weight from large relations to small ones, and the large ones include the worst.",
        "- What the model can do is answer by likeness: a node much like this one already has this edge. Near-identical families are",
        "  where that works perfectly, which is why they carry the score and, plausibly, why they own the largest directions.",
        "- Not shown here: whether the twins hold the other relations back, or whether those are out of this architecture's reach",
        "  whatever the data. That needs a training run with the twins removed or down-weighted, scored on the same twin-free edges.",
        "- Not shown either: scores per edge. Everything here is per relation, because that is what the logs hold. Splitting the",
        "  ranks by whether the edge has a twin would be the direct test, and needs the checkpoints re-scored.",
        "",
        "## 6. Every epoch",
        "",
    ]
    for measure, title in MEASURES.items():
        lines += [f"**{title}**", "", "| Epoch | " + " | ".join(run_name(run) for run in RUNS) + " |", "|---|" + "---|" * len(RUNS)]
        for i in range(len(runs["plain"])):
            lines.append(f"| {runs['plain'][i]['epoch']} | " + " | ".join(f"{runs[run][i][measure]:.3f}" for run in RUNS) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validation MRR by relation, from the training logs")
    parser.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
    parser.add_argument("--runs-dir", type=Path, default=Path("data/runs"))
    parser.add_argument("--output", type=Path, default=Path("data/relation_scores.json"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs/pilot"))
    args = parser.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    if args.output.exists():
        result = json.loads(args.output.read_text())
    else:
        result = compute(args.inputs_dir, args.runs_dir)
        args.output.write_text(json.dumps(result) + "\n")
    figure_epochs(result, args.docs_dir / "figures" / "relation-scores-epochs.png")
    figure_spread(result, args.docs_dir / "figures" / "relation-scores-spread.png")
    (args.docs_dir / "relation-scores.md").write_text(page(result))
    print(f"wrote {args.docs_dir / 'relation-scores.md'}", flush=True)


if __name__ == "__main__":
    main()
