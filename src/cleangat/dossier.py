"""Everything a labeller needs about one unit, and a tool to check a label.

A dossier shows, for each pole:
  - the strongest nodes grouped into families of near-duplicates, with names,
    types, degree and hierarchy depth, and the start of each description;
  - the pole's primary-type mix against the whole graph;
  - neighbour patterns over-represented at the pole, measured against nodes
    of the pole's dominant type, so a gene pole is compared with other genes
    rather than with everything;
and for the unit as a whole:
  - how much of it node type alone explains (held-out R^2 of per-type means);
  - the graph features it correlates with most, over the fitting half;
  - nodes from the middle of the distribution, not only the extremes, since
    the replacement test showed weak activations carry real function.

All statistics use the fitting half of the nodes (``replace.fit_mask``).
The held-out half is kept for scoring labels, so a labeller iterating
against ``label-tool check`` cannot tune to the numbers labels are judged on.

Node counts that describe the graph and not the unit (how many nodes a type
or a source has, how many have a given neighbour) are taken over every node.
They involve no activation, so they give nothing away about the held-out
half, and they are then the same whichever half a unit is shown. Counted on
the fitting half they differed between the halves, and a duplicate shown the
complementary half stood out from the rest of its batch.

Every value of a unit shown here is standardised to the unit's own mean and
standard deviation. Nothing a labeller does depends on the scale (rule
coefficients are fitted, precision is by rank), and the raw scale says which
model a unit came from. In a blind store (``units``) some units are shown
the complementary half of the nodes; ``Context.for_unit`` picks the half.
"""

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from cleangat.families import DEFAULT_THRESHOLD, effective_families, family_labels, link_evidence
from cleangat.features import GraphFacts, build_graph_facts
from cleangat.replace import fit_mask
from cleangat.rules import RuleError, check_label, evaluate, predict, terms, type_design
from cleangat.units import load_flipped

TOP = 200
FAMILIES_SHOWN = 25
DESCRIBED = 10
MIN_SUPPORT = 20  # nodes that must have a neighbour pattern before it is shown


@dataclass
class Context:
    """Loaded once per run: graph facts, text, descriptions, activations."""

    facts: GraphFacts
    text: np.ndarray
    descriptions: list[str]
    activations_dir: Path
    fit: np.ndarray
    log_counts: object  # scipy csr, log1p of neighbour counts
    importance: dict[tuple[int, int], dict]
    flipped: dict[tuple[int, int], bool]  # blind stores only: units shown the complementary half

    def z(self, layer: int, channel: int) -> np.ndarray:
        """The unit at every node, standardised to its own mean and standard deviation."""
        z = np.asarray(np.load(self.activations_dir / f"layer_{layer}.npy", mmap_mode="r")[channel], dtype=np.float64)
        std = z.std()
        if std == 0:
            raise ValueError(f"unit {layer}:{channel} never varies")
        return (z - z.mean()) / std

    def for_unit(self, layer: int, channel: int) -> "Context":
        """This context with the fitting half that unit's labeller is shown."""
        return replace(self, fit=~self.fit) if self.flipped.get((layer, channel), False) else self


def load_descriptions(path: Path, limit: int = 160) -> list[str]:
    out = []
    with open(path) as handle:
        for line in handle:
            text = json.loads(line)["text"]
            out.append(text if len(text) <= limit else text[: limit - 1] + "…")
    return out


def load_context(inputs_dir: Path, activations_dir: Path, replacement_dir: Path | None, seed: int = 0) -> Context:
    facts = build_graph_facts(inputs_dir)
    fit = fit_mask(facts.nodes.num_nodes, seed)
    log_counts = facts.neighbour_counts.log1p().tocsr()
    flipped = load_flipped(activations_dir) if activations_dir is not None else {}
    if flipped and replacement_dir is not None:
        # a blind store's rows are not channels, so a replacement sweep's records would attach to the wrong units
        raise ValueError(f"{activations_dir} is a blind store; it cannot be read with a replacement directory")
    importance = {}
    if replacement_dir is not None and (replacement_dir / "units.jsonl").exists():
        for line in (replacement_dir / "units.jsonl").read_text().splitlines():
            record = json.loads(line)
            importance[(record["layer"], record["channel"])] = record["modes"]
    return Context(
        facts=facts,
        text=np.load(inputs_dir / "text_embeddings.npy", mmap_mode="r"),
        descriptions=load_descriptions(inputs_dir / "node_text.jsonl"),
        activations_dir=activations_dir,
        fit=fit,
        log_counts=log_counts,
        importance=importance,
        flipped=flipped,
    )


def _r2_on(prediction: np.ndarray, z: np.ndarray, nodes: np.ndarray) -> float:
    """R^2 of ``prediction`` for ``z`` over the nodes in the mask ``nodes``."""
    residual = z[nodes] - prediction[nodes]
    total = z[nodes] - z[nodes].mean()
    return 1.0 - float(residual @ residual) / float(total @ total)


def type_only_r2(ctx: Context, z: np.ndarray) -> float:
    """Held-out R^2 of predicting the unit by its mean for each primary type."""
    types = ctx.facts.nodes.primary_type.astype(np.int64)
    k = len(ctx.facts.nodes.type_names)
    sums = np.bincount(types[ctx.fit], weights=z[ctx.fit], minlength=k)
    counts = np.bincount(types[ctx.fit], minlength=k)
    means = np.where(counts > 0, sums / np.maximum(counts, 1), z[ctx.fit].mean())
    return _r2_on(means[types], z, ~ctx.fit)


def correlations(ctx: Context, z: np.ndarray, top: int = 10, within: np.ndarray | None = None) -> dict[str, list[dict]]:
    """Pearson correlation of the unit with each log neighbour count, and with type, degree and depth.

    Over the fitting half, or over the fitting nodes in ``within`` (a mask).
    Within one type the picture can reverse: in residual 3:26, degree runs
    one way in genes and the other in small molecules. ``nodes_with_any`` is
    a fact about the graph, counted over every node (in ``within``).
    """
    everywhere = np.ones(len(z), dtype=bool) if within is None else within
    graph_support = np.asarray((ctx.log_counts[everywhere] > 0).sum(axis=0)).ravel()
    rows_mask = ctx.fit if within is None else ctx.fit & within
    zf = z[rows_mask]
    if len(zf) < MIN_SUPPORT or zf.std() == 0:
        return {"positive": [], "negative": []}
    zc = (zf - zf.mean()) / zf.std()
    rows = ctx.log_counts[rows_mask]
    n = rows_mask.sum()
    mean = np.asarray(rows.mean(axis=0)).ravel()
    sq = np.asarray(rows.multiply(rows).mean(axis=0)).ravel()
    std = np.sqrt(np.maximum(sq - mean**2, 0.0))
    cov = np.asarray(rows.T @ zc).ravel() / n
    support = np.asarray((rows > 0).sum(axis=0)).ravel()
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where((std > 1e-9) & (support >= MIN_SUPPORT), cov / std, 0.0)
    found = []
    for column in np.argsort(-np.abs(r))[: 4 * top]:
        if r[column] == 0:
            break
        found.append({"feature": {"log1p": {"count": ctx.facts.describe_column(int(column))}}, "r": float(r[column]),
                      "nodes_with_any": int(graph_support[column])})
    nodes = ctx.facts.nodes
    if within is None:
        for t, name in enumerate(nodes.type_names):
            indicator = (nodes.primary_type[rows_mask] == t).astype(np.float64)
            if indicator.sum() >= MIN_SUPPORT:
                found.append({"feature": {"type": name}, "r": float(np.corrcoef(indicator, zf)[0, 1]), "nodes_with_any": int((nodes.primary_type == t).sum())})
    for feature, values in (({"log1p": {"degree": {}}}, np.log1p(ctx.facts.degree[rows_mask])), ({"depth": {}}, ctx.facts.hierarchy.depth[rows_mask])):
        values = values.astype(np.float64)
        if values.std() > 0:
            found.append({"feature": feature, "r": float(np.corrcoef(values, zf)[0, 1]), "nodes_with_any": int(everywhere.sum())})
    found.sort(key=lambda f: -f["r"])
    return {"positive": [f for f in found[:top] if f["r"] > 0], "negative": [f for f in sorted(found[-top:], key=lambda f: f["r"]) if f["r"] < 0]}


def within_type(ctx: Context, z: np.ndarray, types: list[int], top: int = 6) -> list[dict]:
    """Correlations inside each of ``types``: what varies the unit among nodes of one type."""
    out = []
    for t in types:
        mask = ctx.facts.nodes.primary_type == t
        out.append({"type": ctx.facts.nodes.type_names[t], "nodes": int(mask.sum()),
                    **correlations(ctx, z, top=top, within=mask)})
    return out


def source_means(ctx: Context, z: np.ndarray, min_nodes: int = 30, shown: int = 8) -> dict[str, list[dict]]:
    """The unit's mean in each (primary type, identifier prefix) group: which vocabularies sit where.

    Found the pilot's lipid block: SMPDB pathways high, every other pathway source low.
    """
    nodes = ctx.facts.nodes
    keys = np.char.add(np.char.add(np.array([nodes.type_names[t] for t in nodes.primary_type]), " / "), nodes.prefixes.astype(str))
    unique, inverse, in_graph = np.unique(keys, return_inverse=True, return_counts=True)
    fitting = np.bincount(inverse[ctx.fit], minlength=len(unique))
    means = np.bincount(inverse[ctx.fit], weights=z[ctx.fit], minlength=len(unique)) / np.maximum(fitting, 1)
    groups = [{"group": str(unique[i]), "nodes": int(in_graph[i]), "mean": round(float(means[i]), 3)}
              for i in np.argsort(-means) if fitting[i] >= min_nodes]
    return {"highest": groups[:shown], "lowest": groups[::-1][:shown]}


def _node_row(ctx: Context, node: int, value: float) -> dict:
    nodes = ctx.facts.nodes
    return {
        "node": int(node),
        "id": nodes.ids[node],
        "name": nodes.names[node],
        "type": nodes.type_names[nodes.primary_type[node]],
        "value": round(float(value), 3),
        "degree": int(ctx.facts.degree[node]),
        "depth": int(ctx.facts.hierarchy.depth[node]),
    }


def pole_summary(ctx: Context, z: np.ndarray, sign: int) -> dict:
    """Every one of the pole's strongest nodes, grouped into families, largest family first.

    The whole pole is listed. Showing a sample of it, chosen by peak value, once let a
    labeller describe 25 gene names while two thirds of the pole was a lipid series that
    never appeared: they described what was displayed, which is the tool's fault.
    """
    nodes = ctx.facts.nodes
    candidates = np.flatnonzero(ctx.fit)
    order = candidates[np.argsort(-sign * z[candidates], kind="stable")[:TOP]]
    labels = family_labels(order, ctx.text, nodes.categories, nodes.names)
    sizes = np.bincount(labels)

    families = []
    for family in np.argsort(-sizes):  # largest first: what the pole is mostly made of
        members = order[labels == family]
        families.append({
            "family": int(family),
            "size": int(len(members)),
            "members": [{**_node_row(ctx, node, z[node]), "description": ctx.descriptions[node]} for node in members],
        })

    type_counts = np.bincount(nodes.primary_type[order], minlength=len(nodes.type_names))
    base = np.bincount(nodes.primary_type, minlength=len(nodes.type_names)) / nodes.num_nodes
    # Each type also carries its largest family, because a type mix reading as a balanced
    # blend can be one redundant block wearing a type: two labellers were misled by
    # "42% GeneFamily / 38% Pathway" when the Pathway half was a single 73-member family.
    mix = []
    for t in np.argsort(-type_counts):
        if not type_counts[t]:
            continue
        of_type = labels[nodes.primary_type[order] == t]
        biggest = int(np.bincount(of_type).max()) if len(of_type) else 0
        mix.append({"type": nodes.type_names[t], "share": round(type_counts[t] / TOP, 3),
                    "graph_share": round(float(base[t]), 3),
                    "count": int(type_counts[t]), "largest_family": biggest})
    depths = ctx.facts.hierarchy.depth[order]
    # What the names have in common, whatever the families do: the family rule splits a
    # series whose members are named by their differing parts, so a pole that is one
    # series can still report a high family count.
    counts = Counter()
    for name in nodes.names[order]:
        counts.update(_name_tokens(name))
    shared = [{"word": w, "share": round(n / len(order), 3)} for w, n in counts.most_common(8) if n / len(order) >= 0.2]
    prefixes = Counter(nodes.prefixes[order])

    # The listing is the strongest 200, but precision scores a rule against the strongest
    # 1% (~1,589 nodes). Those populations can differ sharply: on one unit the top 200 was
    # 91% Reactome while the top 1% was mostly lipids, so a labeller read one group and was
    # graded on another. Summarise the wider group so the divergence is visible.
    wide_n = max(int(len(candidates) * HIGH_QUANTILE), TOP)
    wide = candidates[np.argsort(-sign * z[candidates], kind="stable")[:wide_n]]
    wide_counts = np.bincount(nodes.primary_type[wide], minlength=len(nodes.type_names))
    wide_words = Counter()
    for name in nodes.names[wide]:
        wide_words.update(_name_tokens(name))
    wider = {
        "share": HIGH_QUANTILE,
        "type_mix": [{"type": nodes.type_names[t], "share": round(float(wide_counts[t] / wide_n), 3)}
                     for t in np.argsort(-wide_counts)[:6] if wide_counts[t]],
        "shared_words": [{"word": w, "share": round(n / wide_n, 3)}
                         for w, n in wide_words.most_common(6) if n / wide_n >= 0.2],
    }
    return {
        "wider": wider,
        "families": families,
        "shared_words": shared,
        "sources": [{"prefix": str(k), "share": round(n / len(order), 3)} for k, n in prefixes.most_common(6)],
        "num_families": int(labels.max() + 1),
        "effective_families": round(effective_families(labels), 1),
        "type_mix": mix,
        "in_hierarchy": round(float((depths >= 0).mean()), 3),
        "median_depth": int(np.median(depths[depths >= 0])) if (depths >= 0).any() else None,
    }


def middle_samples(ctx: Context, z: np.ndarray, seed: int, per_band: int = 6) -> dict[str, list[dict]]:
    """Random fitting-half nodes from bands across the distribution."""
    rng = np.random.default_rng(seed)
    fit = np.flatnonzero(ctx.fit)
    ranks = np.argsort(np.argsort(z[fit])) / (len(fit) - 1)
    bands = {"99.0-99.9%": (0.99, 0.999), "90-99%": (0.9, 0.99), "45-55%": (0.45, 0.55), "1-10%": (0.01, 0.1), "0.1-1%": (0.001, 0.01)}
    out = {}
    for name, (lo, hi) in bands.items():
        pool = fit[(ranks >= lo) & (ranks < hi)]
        chosen = rng.choice(pool, size=min(per_band, len(pool)), replace=False)
        out[name] = [_node_row(ctx, n, z[n]) for n in chosen[np.argsort(-z[chosen])]]
    return out


def build_dossier(ctx: Context, run: str, layer: int, channel: int) -> dict:
    ctx = ctx.for_unit(layer, channel)
    z = ctx.z(layer, channel)
    q = np.quantile(z, [0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999])
    return {
        "run": run,
        "layer": layer,
        "channel": channel,
        "distribution": {
            "quantiles": dict(zip(["0.1%", "1%", "10%", "50%", "90%", "99%", "99.9%"], map(float, q))),
        },
        "type_only_r2": type_only_r2(ctx, z),
        "importance": ctx.importance.get((layer, channel)),
        "positive": pole_summary(ctx, z, +1),
        "negative": pole_summary(ctx, z, -1),
        "correlations": correlations(ctx, z),
        "within_type": within_type(ctx, z, _pole_types(ctx, z)),
        "source_means": source_means(ctx, z),
        "middle": middle_samples(ctx, z, seed=layer * 1000 + channel),
    }


def _pole_types(ctx: Context, z: np.ndarray, count: int = 3) -> list[int]:
    """The primary types most common among both poles' strongest nodes."""
    fit = np.flatnonzero(ctx.fit)
    order = np.argsort(z[fit])
    extremes = np.concatenate([fit[order[:TOP]], fit[order[-TOP:]]])
    tally = np.bincount(ctx.facts.nodes.primary_type[extremes], minlength=len(ctx.facts.nodes.type_names))
    return [int(t) for t in np.argsort(-tally)[:count] if tally[t]]


def render_markdown(d: dict) -> str:
    """The dossier as a page for the labeller."""
    lines = [f"# {d['run']} — layer {d['layer']}, channel {d['channel']}", ""]
    dist = d["distribution"]
    lines += [
        "## Distribution",
        "Every value on this page is standardised: 0 is the unit's mean and 1 is one standard deviation.",
        "Quantiles: " + ", ".join(f"{k} {v:.2f}" for k, v in dist["quantiles"].items()),
        "",
        f"**Node type alone** (mean per primary type) explains held-out R² = {d['type_only_r2']:.3f} of this unit. "
        "Labels get node type for free and are judged on what they add to this.",
        "",
    ]
    if d["importance"]:
        mean = d["importance"]["mean"]
        lines += [f"**Importance**: switching the unit off moves the model's predictions by KL {mean['kl']:.5f} nats/edge "
                  f"(loss change {mean['loss_delta']:+.5f} ± {mean['loss_delta_se']:.5f}).", ""]
    for pole in ("positive", "negative"):
        p = d[pole]
        lines += [f"## {pole.capitalize()} pole",
                  f"All {TOP} strongest nodes are listed below, grouped into {p['num_families']} families of "
                  f"near-duplicates, largest family first (effective number {p['effective_families']}).",
                  f"{p['in_hierarchy']:.0%} are in the subclass hierarchy"
                  + (f", median depth {p['median_depth']}." if p["median_depth"] is not None else "."),
                  "A high family count does NOT mean a varied pole: a series whose members are named by "
                  "their differing parts splits into one family per member. Read the shared words.", ""]
        if p.get("shared_words"):
            lines += ["Words shared across these names: "
                      + ", ".join(f"'{w['word']}' in {w['share']:.0%}" for w in p["shared_words"]), ""]
        lines += ["Type mix (count of these 200, share of the graph, and the largest single family within that type):"]
        for m in p["type_mix"][:8]:
            flag = "  <- nearly all one family" if m["count"] >= 10 and m["largest_family"] >= 0.6 * m["count"] else ""
            lines.append(f"- {m['type']}: {m['count']} ({m['share']:.0%}; graph {m['graph_share']:.0%}), "
                         f"largest family {m['largest_family']}{flag}")
        lines.append("")
        lines += ["Source vocabularies: "
                  + ", ".join(f"{x['prefix']} {x['share']:.0%}" for x in p["sources"]), ""]
        w = p["wider"]
        lines += [f"WIDER VIEW — your rule's precision is scored against this pole's strongest "
                  f"{w['share']:.0%} of nodes, not the {TOP} listed below. If these two disagree, trust this line "
                  f"for what the rule must capture:",
                  "- types: " + ", ".join(f"{m['type']} {m['share']:.0%}" for m in w["type_mix"]),
                  "- words: " + (", ".join(f"'{x['word']}' in {x['share']:.0%}" for x in w["shared_words"]) or "none above 20%"),
                  ""]
        for f in p["families"]:
            head = f["members"][0]
            lines.append(f"**Family {f['family']} — {f['size']} node{'s' if f['size'] > 1 else ''}** "
                         f"({head['type']})")
            for m in f["members"]:
                note = f" — {m['description']}" if m["description"] and m["description"] != m["name"] else ""
                lines.append(f"- {m['value']:+.2f}  {m['name']}  [{m['type']}, degree {m['degree']}, "
                             f"depth {m['depth']}, {m['id']}]{note}")
            lines.append("")
    lines += ["## Correlations over all nodes (fitting half)",
              "Pearson r between the unit and each feature; counts are log1p. `nodes_with_any` is how many nodes in the graph have a nonzero value.", ""]
    for sign in ("positive", "negative"):
        lines.append(f"Most {sign}:")
        for c in d["correlations"][sign]:
            lines.append(f"- r = {c['r']:+.3f}: `{json.dumps(c['feature'])}` (nodes_with_any {c['nodes_with_any']})")
        lines.append("")
    lines += ["## Within the commonest types",
              "Correlations among nodes of one type only, which can differ from the all-node picture.", ""]
    for block in d["within_type"]:
        lines.append(f"**{block['type']}** ({block['nodes']} nodes in the graph)")
        for sign in ("positive", "negative"):
            for c in block[sign]:
                lines.append(f"- r = {c['r']:+.3f}: `{json.dumps(c['feature'])}` (nodes_with_any {c['nodes_with_any']})")
        lines.append("")
    lines += ["## Mean by type and source vocabulary",
              "The unit's mean in each (primary type / identifier prefix) group; n is the group's size in the graph.", ""]
    for side in ("highest", "lowest"):
        lines.append(f"{side.capitalize()}: " + "; ".join(f"{g['group']} {g['mean']:+.2f} (n={g['nodes']})" for g in d["source_means"][side]))
    lines.append("")
    lines += ["## Nodes from across the distribution", "Random nodes from each percentile band of the unit's values.", ""]
    for band, rows in d["middle"].items():
        lines.append(f"- **{band}**: " + "; ".join(f"{r['name'][:60]} ({r['type']}, {r['value']})" for r in rows))
    return "\n".join(lines) + "\n"


def check(ctx: Context, layer: int, channel: int, label: dict, examples: int = 8) -> dict:
    """How a label fits the unit on the fitting half, with its worst mistakes.

    Reports R^2 on the fitting half only (the held-out half is for scoring),
    next to what node type alone gives there, since type is free.
    Mistakes are by residual after the fit, so they mean the same for
    graded and yes-or-no rules.
    """
    check_label(label)
    ctx = ctx.for_unit(layer, channel)
    z = ctx.z(layer, channel)
    fit = ctx.fit
    prediction = predict(label, ctx.facts, z, fit)
    base = type_design(ctx.facts, fit)
    coef, *_ = np.linalg.lstsq(base[fit], z[fit], rcond=None)
    fit_r2 = _r2_on(prediction.values, z, fit)
    type_r2 = _r2_on(base @ coef, z, fit)
    out = {"fit_r2": fit_r2, "type_only_fit_r2": type_r2, "added_by_label": fit_r2 - type_r2,
           "coefficients": prediction.coefficients, "term_contributions": term_contributions(ctx, z, label, fit_r2),
           "sign_warnings": [], "poles": {}}
    fit_nodes = np.flatnonzero(fit)
    residual = z[fit_nodes] - prediction.values[fit_nodes]
    for pole, sign in (("positive", 1), ("negative", -1)):
        if not label.get(pole):
            continue
        weights = [prediction.coefficients[f"{pole}[{i}]"] for i in range(len(terms(label[pole])))]
        # the commonest mistake by far: a term written for one pole that fits pulling the other way
        for i, term in enumerate(terms(label[pole])):
            if not (evaluate(term, ctx.facts) != 0)[fit].any():
                out["sign_warnings"].append(
                    f"{pole} term[{i}] names no node at all: check the edge name and direction "
                    "against `label-tool vocab`, and the dossier's neighbour lines, which can "
                    "describe a pattern this rule language spells differently")
        for i, weight in enumerate(weights):
            # values are standardised, so a coefficient this small is noise, and warning about its sign only misleads
            if weight * sign < 0 and abs(weight) >= SIGN_WARNING_FLOOR:
                out["sign_warnings"].append(
                    f"{pole} term[{i}] fits pulling the other way (coefficient {weight:+.3f}). "
                    "If its own precision below is good, it is probably redundant with the free "
                    "per-type mean rather than wrong, and dropping it costs coverage; say so in the "
                    "evidence. Otherwise move it to the other pole, reword the text, or drop it")
        out["poles"][pole] = pole_accuracy(ctx, z, label[pole], sign, weights=weights)
    def rows(order):
        return [{**_node_row(ctx, fit_nodes[i], z[fit_nodes[i]]), "predicted": round(float(prediction.values[fit_nodes[i]]), 3)}
                for i in order[:examples]]
    out["under_predicted"] = rows(np.argsort(-residual))
    out["over_predicted"] = rows(np.argsort(residual))
    return out


HIGH_QUANTILE = 0.01
SIGN_WARNING_FLOOR = 0.02  # a wrong-sign coefficient smaller than this, in standard deviations of the unit, is not reported
TOKEN = re.compile(r"[^a-z]+")


def _name_tokens(name: str) -> set[str]:
    return {w for w in TOKEN.split(name.lower()) if len(w) >= 4}


def strongest_mask(fit: np.ndarray, z: np.ndarray, sign: int, quantile: float = HIGH_QUANTILE) -> tuple[np.ndarray, float]:
    """The fitting nodes in the top ``quantile`` on one side, and the realized share they are."""
    fit_nodes = np.flatnonzero(fit)
    cut = max(1, int(len(fit_nodes) * quantile))
    high = np.zeros(len(z), bool)
    high[fit_nodes[np.argsort(-sign * z[fit_nodes])[:cut]]] = True
    return high, cut / len(fit_nodes)


def selection_accuracy(fit: np.ndarray, high: np.ndarray, flagged: np.ndarray, ranked: np.ndarray | None = None) -> dict:
    """How well a rule picks out ``high``, both ways a rule can be read.

    ``precision`` is over every node the rule names, which says how broad it
    is. A graded count names almost everything it touches, so that number
    sits near the base rate by construction however well the count orders
    them; ``precision_at_top`` fixes that by ranking the fitting nodes by
    ``ranked`` (the rule's own value, signed towards this pole) and asking
    what share of its strongest ``len(high)`` are really strongest. For a
    yes-or-no rule naming fewer nodes than that, the two agree.
    """
    flagged = flagged & fit
    n = int(flagged.sum())
    out = {
        "names": n,
        "precision": float(high[flagged].mean()) if n else 0.0,
        "recall": float(flagged[high & fit].mean()),
    }
    if ranked is not None:
        fit_nodes = np.flatnonzero(fit)
        values = ranked[fit_nodes]
        # A rule is judged on the nodes it actually picks out, never more. Taking a
        # fixed 1% would pad a rule naming fewer than that with nodes it says nothing
        # about, capping a sharp narrow rule far below 100% however right it is: a
        # perfect rule naming 618 nodes could not pass 39%.
        named = int((values > 0).sum())
        if named == 0:
            # Nothing points towards this pole (a term that fits the other way, or names no node here).
            # Judging it on one node drawn at random scored 0% or 100% by luck.
            out.update(precision_at_top=0.0, judged_on=0, full_pole=False, tied_at_cut=0, ceiling=out["recall"])
            return out
        k = min(int(high[fit].sum()), named)
        # Ties are broken at random, from a fixed seed. A yes-or-no rule gives one
        # value to every node it names, so ordering those by node index would make
        # the score depend on where in the graph they happen to sit.
        jitter = np.random.default_rng(0).random(len(fit_nodes))
        order = np.lexsort((jitter, -values))
        picked = fit_nodes[order[:k]]
        out["precision_at_top"] = float(high[picked].mean())
        out["judged_on"] = k
        out["full_pole"] = bool(k == int(high[fit].sum()))
        out["tied_at_cut"] = int((values == values[order[k - 1]]).sum())
        # The best this rule could do if it ranked its own hits first. Since the target has
        # k members, precision@k <= recall, with equality when every node it names that is
        # really strong comes first; the gap is what its ordering wastes. An earlier
        # version used target/named, which is the bound for a rule whose nodes are ALL
        # tied, and printed it for graded rules too, contradicting their own precision.
        out["ceiling"] = out["recall"]
    return out


def pole_accuracy(ctx: Context, z: np.ndarray, pole: dict, sign: int, quantile: float = HIGH_QUANTILE,
                  weights: list[float] | None = None) -> dict:
    """Precision and recall of a pole's rule against the unit's strongest nodes.

    "Strongest" is the top ``quantile`` of fitting nodes on this pole's side,
    so the base rate is ``quantile``: a rule whose precision is near that is
    no better than naming nodes at random, however well it fits. Recall alone
    is satisfied by any rule that happens to cover a large block of
    near-identical nodes, which is why precision is reported beside it.

    ``hits_share`` names what the nodes the rule gets right have in common
    that the ones it gets wrong do not. A word in nearly every hit and almost
    no miss means the rule is really about that word's population, whatever
    the rule says.
    """
    fit = ctx.fit
    high, base = strongest_mask(ctx.fit, z, sign, quantile)
    values = [evaluate(t, ctx.facts) for t in terms(pole)]
    coefs = weights if weights is not None else [1.0] * len(values)
    parts = [v != 0 for v in values]
    flagged = np.any(parts, axis=0) & fit
    contribution = sum(c * v for c, v in zip(coefs, values)) * sign
    n = int(flagged.sum())
    hits, misses = flagged & high, flagged & ~high
    names = ctx.facts.nodes.names
    shared = []
    if hits.sum() >= 20:
        hit_counts, miss_counts = Counter(), Counter()
        for name in names[hits]:
            hit_counts.update(_name_tokens(name))
        for name in names[misses]:
            miss_counts.update(_name_tokens(name))
        for word, count in hit_counts.most_common(40):
            in_hits = count / int(hits.sum())
            in_misses = miss_counts[word] / max(int(misses.sum()), 1)
            if in_hits >= 0.3:
                shared.append({"word": word, "in_hits": round(in_hits, 3), "in_misses": round(in_misses, 3)})
        shared.sort(key=lambda r: r["in_misses"] - r["in_hits"])
    return {
        "nodes_the_rule_touches": n,
        **selection_accuracy(ctx.fit, high, flagged, contribution),
        "base_rate": base,  # the realized share called strongest, which precision is read against
        # per term as well: a sharp term's precision is otherwise hidden by a broad one it sits beside
        # Ranked by the term's own value, NOT by its fitted coefficient and NOT signed by the
        # pole: a term names its pole's nodes with high values whichever pole it is written
        # for. Signing by the pole turned every negative-pole term's values negative, so none
        # pointed at the pole and each was judged on a single node, then on none: per-term
        # precision read 0% for every negative term, the number labellers are told to prune on.
        # A term whose fit opposes its pole is reported by the sign warning; this answers
        # "does the term, as written, pick the pole out?"
        "per_term": [selection_accuracy(ctx.fit, high, part, v)
                     for part, v in zip(parts, values)] if len(parts) > 1 else [],
        "hits_share": shared[:3],
    }


def term_contributions(ctx: Context, z: np.ndarray, label: dict, fit_r2: float) -> dict[str, float]:
    """How much fitting-half R^2 each term carries: the drop when it alone is removed."""
    out = {}
    for pole in ("positive", "negative"):
        if not label.get(pole):
            continue
        parts = terms(label[pole])
        for i in range(len(parts)):
            reduced = {k: v for k, v in label.items() if k in ("positive", "negative")}
            rest = parts[:i] + parts[i + 1:]
            reduced[pole] = {**label[pole], "rule": rest} if rest else None
            if not any(reduced.get(q) for q in ("positive", "negative")):
                base = type_design(ctx.facts, ctx.fit)
                coef, *_ = np.linalg.lstsq(base[ctx.fit], z[ctx.fit], rcond=None)
                without = _r2_on(base @ coef, z, ctx.fit)
            else:
                without = _r2_on(predict(reduced, ctx.facts, z, ctx.fit).values, z, ctx.fit)
            out[f"{pole}[{i}]"] = fit_r2 - without
    return out


def suggest(ctx: Context, z: np.ndarray, label: dict | None = None, top: int = 15) -> list[dict]:
    """Single terms that would add most to node type (and to ``label``, if given), on the fitting half.

    Candidates: each log neighbour count, alone and restricted to each of the
    unit's commonest types; each identifier prefix with enough nodes; log
    degree and depth within those types. Ranked by the R^2 the term would add,
    from its correlation with what type (and the label) leave unexplained.
    A screen, not a label: a term earns its place only if the text can say
    what it means.
    """
    fit = ctx.fit
    base = type_design(ctx.facts, fit)
    if label:
        design = np.concatenate([base, np.stack([evaluate(t, ctx.facts) for pole in ("positive", "negative")
                                                  if label.get(pole) for t in terms(label[pole])], axis=1)], axis=1)
    else:
        design = base
    coef, *_ = np.linalg.lstsq(design[fit], z[fit], rcond=None)
    residual = z - design @ coef
    total = float(((z[fit] - z[fit].mean()) ** 2).sum())
    rf = residual[fit]
    rss = float(rf @ rf)

    high_pos, _ = strongest_mask(ctx.fit, z, +1)
    high_neg, _ = strongest_mask(ctx.fit, z, -1)

    def gain(x: np.ndarray) -> tuple[float, int]:
        """R^2 the term would add, and which pole it points to."""
        xf = x[fit] - x[fit].mean()
        sxx = float(xf @ xf)
        if sxx <= 1e-12:
            return 0.0, 1
        cov = float(xf @ rf)
        return cov ** 2 / sxx / total, (1 if cov >= 0 else -1)

    def scored(expr, x: np.ndarray) -> dict:
        """A candidate with both numbers: the R^2 it adds and how precisely it names the pole it points to.

        Ranking on R^2 alone promotes a graded count over a large redundant
        series, which fits well and names almost nothing: precision is what
        separates those from a real selector.
        """
        added, sign = gain(x)
        high = high_pos if sign > 0 else high_neg
        # by the candidate's own value: high values name the pole it points to, positive or negative
        accuracy = selection_accuracy(ctx.fit, high, x != 0, x)
        base = float(high[ctx.fit].mean())
        # A term that buys R^2 while naming nodes no better than chance is shifting a
        # whole population's mean, not detecting anything: the commonest wrong turn here.
        mass_shift = added > 0.01 and accuracy.get("precision_at_top", 0.0) < 2 * base
        return {"term": expr, "added_r2": added, "pole": "positive" if sign > 0 else "negative",
                "mass_shift": bool(mass_shift), **accuracy}

    found = []
    nodes = ctx.facts.nodes
    groups = [None] + _pole_types(ctx, z)
    rows_all = ctx.log_counts
    for t in groups:
        mask = np.ones(nodes.num_nodes, dtype=bool) if t is None else nodes.primary_type == t
        sub = rows_all[fit & mask]
        support = np.asarray((sub > 0).sum(axis=0)).ravel()
        r_sub = residual[fit & mask]
        r_sub = r_sub - r_sub.mean()
        cov = np.abs(np.asarray(sub.T @ r_sub).ravel())
        for column in np.argsort(-cov)[:40]:
            if support[column] < MIN_SUPPORT:
                continue
            count = {"log1p": {"count": ctx.facts.describe_column(int(column))}}
            expr = count if t is None else {"mul": [{"type": nodes.type_names[t]}, count]}
            values = np.asarray(rows_all[:, column].todense()).ravel() * mask
            found.append(scored(expr, values))
        if t is not None:
            for name, values in (("degree", np.log1p(ctx.facts.degree)), ("depth", ctx.facts.hierarchy.depth.astype(np.float64))):
                inner = {"log1p": {"degree": {}}} if name == "degree" else {"depth": {}}
                found.append(scored({"mul": [{"type": nodes.type_names[t]}, inner]}, values * mask))
    prefixes, counts = np.unique(nodes.prefixes[fit], return_counts=True)
    for prefix, n in zip(prefixes, counts):
        if n >= 50:
            found.append(scored({"prefix": str(prefix)}, (nodes.prefixes == prefix).astype(np.float64)))
    found.sort(key=lambda f: -f["added_r2"])
    seen, out = set(), []
    for f in found:
        key = json.dumps(f["term"], sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out[:top]


def family_report(ctx: Context, z: np.ndarray, sign: int, near_low: float = 0.95) -> dict:
    """Every one of a pole's 200 strongest nodes by family, with why it joined, and the near misses.

    For each node: its family, its strongest same-family partner by cosine,
    and whether it shares a name key with any family member. Near misses
    are pairs in different families with cosine in [near_low, threshold),
    or with the same name but different category sets.
    """
    nodes = ctx.facts.nodes
    candidates = np.flatnonzero(ctx.fit)
    order = candidates[np.argsort(-sign * z[candidates], kind="stable")[:TOP]]
    labels = family_labels(order, ctx.text, nodes.categories, nodes.names)
    ev = link_evidence(order, ctx.text, nodes.categories, nodes.names)
    cosine, same_name, same_cats = ev["cosine"], ev["same_name"], ev["same_categories"]
    families = []
    for family in range(labels.max() + 1):
        members = np.flatnonzero(labels == family)
        rows = []
        for i in members:
            others = members[members != i]
            row = _node_row(ctx, order[i], z[order[i]])
            if len(others):
                j = others[np.argmax(cosine[i, others])]
                row.update(best_partner=nodes.names[order[j]], best_cosine=round(float(cosine[i, j]), 4),
                           shares_name_key=bool(same_name[i, others].any()))
            rows.append(row)
        families.append({"family": int(family), "size": int(len(members)), "members": rows})
    near = []
    n = len(order)
    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] == labels[j]:
                continue
            close = near_low <= cosine[i, j] < DEFAULT_THRESHOLD and same_cats[i, j]
            if close or (same_name[i, j] and not same_cats[i, j]):
                near.append({"a": nodes.names[order[i]], "b": nodes.names[order[j]], "cosine": round(float(cosine[i, j]), 4),
                             "same_name_key": bool(same_name[i, j]), "same_categories": bool(same_cats[i, j]),
                             "families": [int(labels[i]), int(labels[j])]})
    near.sort(key=lambda r: -r["cosine"])
    return {"families": families, "near_misses": near}


def render_families(report: dict, near_shown: int = 40) -> str:
    lines = [f"{len(report['families'])} families over {sum(f['size'] for f in report['families'])} nodes", ""]
    for f in report["families"]:
        lines.append(f"family {f['family']} ({f['size']} nodes)")
        for m in f["members"]:
            why = ""
            if "best_cosine" in m:
                why = f"  [closest member cos {m['best_cosine']:.3f}{', same name key' if m['shares_name_key'] else ''}]"
            lines.append(f"  {m['value']:+7.2f}  {m['name'][:80]}  ({m['type']}, {m['id']}){why}")
    lines += ["", f"near misses, kept apart ({len(report['near_misses'])}; showing {min(near_shown, len(report['near_misses']))}):"]
    for r in report["near_misses"][:near_shown]:
        reason = "same name key, different categories" if r["same_name_key"] and not r["same_categories"] else "cosine below threshold"
        lines.append(f"  cos {r['cosine']:.3f}  {r['a'][:50]}  |  {r['b'][:50]}  (families {r['families'][0]}, {r['families'][1]}: {reason})")
    return "\n".join(lines)


def lookup(ctx: Context, query: str, limit: int = 20) -> list[dict]:
    """Nodes whose id equals, or whose name contains, ``query`` (case-insensitive).

    Ranked by how many descendants each has in the subclass hierarchy, then by
    degree. Ranking by degree alone buried exactly what the search is usually
    for: an ontology root to put in ``descendant_of``, which is high in the
    hierarchy and often sparsely connected in the message graph.
    """
    nodes = ctx.facts.nodes
    q = query.lower()
    exact = np.flatnonzero(nodes.ids == query)
    rest = [i for i, name in enumerate(nodes.names) if q in name.lower()][: 8 * limit]
    candidates = [i for i in rest if i not in set(exact.tolist())]
    below = {i: int(ctx.facts.hierarchy.descendants(np.array([i]), include_self=False).sum()) for i in candidates}
    order = list(exact) + sorted(candidates, key=lambda i: (-below[i], -ctx.facts.degree[i]))
    rows = []
    for i in order[:limit]:
        descendants = below.get(i)
        if descendants is None:
            descendants = int(ctx.facts.hierarchy.descendants(np.array([i]), include_self=False).sum())
        rows.append({**_node_row(ctx, i, float("nan")), "descendants": descendants})
    return rows


def vocabulary(ctx: Context) -> dict[str, list[str]]:
    """Every name a rule may use: relations, primary types, categories, identifier prefixes."""
    prefixes, counts = np.unique(ctx.facts.nodes.prefixes, return_counts=True)
    return {
        "relations": list(ctx.facts.relation_names),
        "types": list(ctx.facts.nodes.type_names),
        "categories": list(ctx.facts.nodes.category_names),
        "prefixes": [f"{p} ({n})" for p, n in sorted(zip(prefixes, counts), key=lambda x: -x[1])],
    }


def _judged(stats: dict) -> str:
    """How many nodes a precision was judged on. A full pole's size differs between the halves, so it is not printed."""
    return "1%, a full pole's worth" if stats.get("full_pole") else str(stats.get("judged_on", 0))


def _precision(stats: dict) -> str:
    """A precision as text. A rule judged on no node has no precision, and printing 0.0% for it reads as a score."""
    if stats.get("judged_on", 0) == 0:
        return "NOT SCORED (as fitted, it points no node towards this pole)"
    return f"PRECISION {stats['precision_at_top']:.1%}"


def brief(result: dict) -> str:
    """The check result as a few lines of text."""
    lines = [f"fit R² {result['fit_r2']:.3f}; node type alone {result['type_only_fit_r2']:.3f}; "
             f"added by the label {result['added_by_label']:+.3f}",
             "coefficients: " + ", ".join(f"{k} {v:+.3f}" for k, v in result["coefficients"].items()),
             "R² carried by each term (drop if removed): "
             + ", ".join(f"{k} {v:+.3f}" for k, v in result.get("term_contributions", {}).items())]
    for warning in result.get("sign_warnings", []):
        lines.append("WARNING: " + warning)
    # both poles' headline numbers first, then the detail: with several hint lines under
    # the positive pole, a labeller lost the negative pole's line off the end of a read
    for pole, stats in result["poles"].items():
        lines.append(f"{pole}: {_precision(stats)} "
                     f"against a {stats['base_rate']:.0%} base rate "
                     f"(its own strongest {_judged(stats)}, "
                     f"{stats.get('tied_at_cut', 0)} tied at the cut; "
                     f"{stats['precision']:.1%} over all "
                     f"{stats['nodes_the_rule_touches']} it names, recall {stats['recall']:.1%})"
                     # the bound holds only for a rule judged on a full pole: a narrower one is judged on
                     # the nodes it names and can score above its recall
                     + (f"  [at best {stats['ceiling']:.1%} if it ranked its own hits first; "
                        "the gap is what its ordering wastes]" if stats.get("full_pole") and stats.get("ceiling", 1.0) < 0.95 else ""))
    for pole, stats in result["poles"].items():
        for i, t in enumerate(stats["per_term"]):
            lines.append(f"  {pole} term[{i}] alone: {_precision(t)} "
                         f"(its own strongest {_judged(t)}; {t['precision']:.1%} over all "
                         f"{t['names']} it names, recall {t['recall']:.1%})")
        for w in stats["hits_share"]:
            lines.append(f"  {pole}: '{w['word']}' is in {w['in_hits']:.0%} of the nodes it gets right "
                         f"and {w['in_misses']:.0%} of the ones it gets wrong")
    for key in ("under_predicted", "over_predicted"):
        lines.append(f"{key.replace('_', ' ')} (unit value, prediction):")
        lines += [f"  {r['value']:+.2f} vs {r['predicted']:+.2f}  {r['name'][:70]} [{r['type']}, deg {r['degree']}, {r['id']}]"
                  for r in result[key]]
    return "\n".join(lines)


def sample_units(seed: int, per_layer: int, layers: int = 3, channels: int = 256) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    return [(layer, int(c)) for layer in range(1, layers + 1) for c in sorted(rng.choice(channels, per_layer, replace=False))]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Unit dossiers, and a check for labels")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("write", "check", "suggest", "lookup", "vocab", "families"):
        p = sub.add_parser(name)
        p.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
        # lookup and vocab read only the graph, so they need no run or activations
        reads_a_unit = name not in ("lookup", "vocab")
        p.add_argument("--activations-dir", type=Path, required=reads_a_unit, default=None)
        p.add_argument("--replacement-dir", type=Path, default=None)
        p.add_argument("--run", required=reads_a_unit, default=None)
    write = sub.choices["write"]
    write.add_argument("--out-dir", type=Path, required=True)
    write.add_argument("--units", nargs="*", default=[], help="layer:channel")
    write.add_argument("--sample-per-layer", type=int, default=0)
    write.add_argument("--seed", type=int, default=0)
    chk = sub.choices["check"]
    chk.add_argument("--unit", required=True, help="layer:channel")
    chk.add_argument("--label", type=Path, required=True, help="a label JSON file")
    chk.add_argument("--json", action="store_true", help="full JSON instead of the brief text")
    chk.add_argument("--stamp", action="store_true", help="write fit_r2 and type_only_fit_r2 into the label file")
    sug = sub.choices["suggest"]
    sug.add_argument("--unit", required=True, help="layer:channel")
    sug.add_argument("--label", type=Path, default=None, help="suggest terms that add to this label")
    fam = sub.choices["families"]
    fam.add_argument("--unit", required=True, help="layer:channel")
    fam.add_argument("--pole", choices=["positive", "negative"], default="positive")
    fam.add_argument("--json", action="store_true")
    look = sub.choices["lookup"]
    look.add_argument("query", nargs="+", help="node ids, or text to find in names; several may be given")
    args = parser.parse_args(argv)

    ctx = load_context(args.inputs_dir, args.activations_dir, args.replacement_dir)
    if args.command == "vocab":
        print(json.dumps(vocabulary(ctx), indent=1))
        return
    if args.command == "lookup":
        for query in args.query:
            rows = lookup(ctx, query)
            # saying so plainly saves a round trip: an id absent from the reduced graph
            # makes descendant_of reject the whole label
            print(f"{query}: {'no node of that id, and no name contains it' if not rows else ''}")
            for row in rows:
                print(f"  {row['id']}  {row['name'][:70]}  [{row['type']}, {row['descendants']} below it, "
                      f"degree {row['degree']}, depth {row['depth']}]")
        return
    if args.command == "families":
        layer, channel = (int(x) for x in args.unit.split(":"))
        ctx = ctx.for_unit(layer, channel)
        report = family_report(ctx, ctx.z(layer, channel), 1 if args.pole == "positive" else -1)
        print(json.dumps(report, indent=1) if args.json else render_families(report))
        return
    if args.command == "suggest":
        layer, channel = (int(x) for x in args.unit.split(":"))
        ctx = ctx.for_unit(layer, channel)
        base = json.loads(args.label.read_text()) if args.label else None
        rows = suggest(ctx, ctx.z(layer, channel), base, top=40)

        def show(row):
            flag = "MASS SHIFT " if row["mass_shift"] else "           "
            print(f"R2 {row['added_r2']:+.3f}  {row['pole']:8s} PRECISION {row.get('precision_at_top', 0.0):5.1%} "
                  f"recall {row['recall']:5.1%}  names {row['names']:6d}  {flag}{json.dumps(row['term'])}")

        print("most R2 (what the fit likes; often a mass shift):")
        for row in rows[:12]:
            show(row)
        # Ranking by R^2 alone can be all mass shifts, telling a labeller only what not
        # to use. These are the same candidates ordered by how well they name nodes.
        usable = [r for r in rows if not r["mass_shift"] and r["names"] >= MIN_SUPPORT]
        print("\nmost precise (what actually names the pole):")
        for row in sorted(usable, key=lambda r: -r.get("precision_at_top", 0.0))[:12]:
            show(row)
        if not usable:
            print("  none: every candidate here only shifts a mean, which is itself the finding")
        return
    if args.command == "check":
        layer, channel = (int(x) for x in args.unit.split(":"))
        try:
            result = check(ctx, layer, channel, json.loads(args.label.read_text()))
        except RuleError as error:
            raise SystemExit(f"label rejected: {error}") from error
        print(json.dumps(result, indent=1) if args.json else brief(result))
        if args.stamp:
            label = json.loads(args.label.read_text())
            label.update(fit_r2=result["fit_r2"], type_only_fit_r2=result["type_only_fit_r2"])
            args.label.write_text(json.dumps(label, indent=1) + "\n")
            print(f"STAMPED: label accepted; fit_r2 and type_only_fit_r2 written to {args.label}")
        return
    units = [tuple(int(x) for x in u.split(":")) for u in args.units]
    if args.sample_per_layer:
        layers = len(list(args.activations_dir.glob("layer_*.npy"))) - 1  # layer_0 is the input projection
        channels = np.load(args.activations_dir / "layer_1.npy", mmap_mode="r").shape[0]
        units += sample_units(args.seed, args.sample_per_layer, layers, channels)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for layer, channel in units:
        dossier = build_dossier(ctx, args.run, layer, channel)
        stem = f"L{layer}_C{channel:03d}"
        (args.out_dir / f"{stem}.json").write_text(json.dumps(dossier, indent=1) + "\n")
        (args.out_dir / f"{stem}.md").write_text(render_markdown(dossier))
        print(f"wrote {stem}", flush=True)


if __name__ == "__main__":
    main()
