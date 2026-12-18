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
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cleangat.families import effective_families, family_labels
from cleangat.features import GraphFacts, build_graph_facts
from cleangat.replace import fit_mask
from cleangat.rules import RuleError, check_label, evaluate, predict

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
    count_mean: np.ndarray
    count_std: np.ndarray
    importance: dict[tuple[int, int], dict]

    def z(self, layer: int, channel: int) -> np.ndarray:
        return np.asarray(np.load(self.activations_dir / f"layer_{layer}.npy", mmap_mode="r")[channel], dtype=np.float64)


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
    fit_rows = log_counts[fit]
    mean = np.asarray(fit_rows.mean(axis=0)).ravel()
    sq = np.asarray(fit_rows.multiply(fit_rows).mean(axis=0)).ravel()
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
        count_mean=mean,
        count_std=np.sqrt(np.maximum(sq - mean**2, 0.0)),
        importance=importance,
    )


def _held_out_r2(prediction: np.ndarray, z: np.ndarray, held: np.ndarray) -> float:
    residual = z[held] - prediction[held]
    total = z[held] - z[held].mean()
    return 1.0 - float(residual @ residual) / float(total @ total)


def type_only_r2(ctx: Context, z: np.ndarray) -> float:
    """Held-out R^2 of predicting the unit by its mean for each primary type."""
    types = ctx.facts.nodes.primary_type.astype(np.int64)
    k = len(ctx.facts.nodes.type_names)
    sums = np.bincount(types[ctx.fit], weights=z[ctx.fit], minlength=k)
    counts = np.bincount(types[ctx.fit], minlength=k)
    means = np.where(counts > 0, sums / np.maximum(counts, 1), z[ctx.fit].mean())
    return _held_out_r2(means[types], z, ~ctx.fit)


def correlations(ctx: Context, z: np.ndarray, top: int = 10) -> dict[str, list[dict]]:
    """Pearson correlation of the unit with each log neighbour count, and with type, degree and depth."""
    fit = ctx.fit
    zf = z[fit]
    zc = (zf - zf.mean()) / zf.std()
    rows = ctx.log_counts[fit]
    cov = np.asarray(rows.T @ zc).ravel() / fit.sum()
    support = np.asarray((rows > 0).sum(axis=0)).ravel()
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where((ctx.count_std > 0) & (support >= MIN_SUPPORT), cov / ctx.count_std, 0.0)
    found = []
    for column in np.argsort(-np.abs(r))[: 4 * top]:
        if r[column] == 0:
            break
        found.append({"feature": {"log1p": {"count": ctx.facts.describe_column(int(column))}}, "r": float(r[column]),
                      "nodes_with_any": int(support[column])})
    nodes = ctx.facts.nodes
    for t, name in enumerate(nodes.type_names):
        indicator = (nodes.primary_type[fit] == t).astype(np.float64)
        if indicator.sum() >= MIN_SUPPORT:
            found.append({"feature": {"type": name}, "r": float(np.corrcoef(indicator, zf)[0, 1]), "nodes_with_any": int(indicator.sum())})
    for feature, values in (({"log1p": {"degree": {}}}, np.log1p(ctx.facts.degree[fit])), ({"depth": {}}, ctx.facts.hierarchy.depth[fit])):
        found.append({"feature": feature, "r": float(np.corrcoef(values.astype(np.float64), zf)[0, 1]), "nodes_with_any": int(fit.sum())})
    found.sort(key=lambda f: -f["r"])
    return {"positive": found[:top], "negative": sorted(found[-top:], key=lambda f: f["r"])}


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
    """The pole's strongest nodes, from the fitting half, with their families and patterns."""
    nodes = ctx.facts.nodes
    candidates = np.flatnonzero(ctx.fit)
    order = candidates[np.argsort(-sign * z[candidates], kind="stable")[:TOP]]
    labels = family_labels(order, ctx.text, nodes.categories, nodes.names)
    families = []
    for family in range(min(labels.max() + 1, FAMILIES_SHOWN)):
        members = order[labels == family]
        row = _node_row(ctx, members[0], z[members[0]])
        row["family_size"] = int(len(members))
        if family < DESCRIBED:
            row["description"] = ctx.descriptions[members[0]]
        families.append(row)

    type_counts = np.bincount(nodes.primary_type[order], minlength=len(nodes.type_names))
    base = np.bincount(nodes.primary_type[candidates], minlength=len(nodes.type_names)) / len(candidates)
    mix = [
        {"type": nodes.type_names[t], "share": round(type_counts[t] / TOP, 3), "graph_share": round(float(base[t]), 3)}
        for t in np.argsort(-type_counts) if type_counts[t]
    ]
    dominant = int(np.argmax(type_counts))
    reference = candidates[nodes.primary_type[candidates] == dominant] if type_counts[dominant] >= TOP // 2 else candidates
    at_pole = np.asarray((ctx.facts.neighbour_counts[order] > 0).mean(axis=0)).ravel()
    in_reference = np.asarray((ctx.facts.neighbour_counts[reference] > 0).mean(axis=0)).ravel()
    patterns = []
    for column in np.argsort(-(at_pole - in_reference))[:12]:
        if at_pole[column] < 0.2:
            continue
        patterns.append({
            "count": ctx.facts.describe_column(int(column)),
            "share_at_pole": round(float(at_pole[column]), 3),
            "share_in_reference": round(float(in_reference[column]), 3),
        })
    depths = ctx.facts.hierarchy.depth[order]
    return {
        "families": families,
        "num_families": int(labels.max() + 1),
        "effective_families": round(effective_families(labels), 1),
        "type_mix": mix,
        "reference": f"nodes of type {nodes.type_names[dominant]}" if len(reference) < len(candidates) else "all nodes",
        "over_represented_neighbours": patterns,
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
    z = ctx.z(layer, channel)
    q = np.quantile(z, [0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999])
    return {
        "run": run,
        "layer": layer,
        "channel": channel,
        "distribution": {
            "mean": float(z.mean()), "std": float(z.std()), "frac_positive": float((z > 0).mean()),
            "quantiles": dict(zip(["0.1%", "1%", "10%", "50%", "90%", "99%", "99.9%"], map(float, q))),
        },
        "type_only_r2": type_only_r2(ctx, z),
        "importance": ctx.importance.get((layer, channel)),
        "positive": pole_summary(ctx, z, +1),
        "negative": pole_summary(ctx, z, -1),
        "correlations": correlations(ctx, z),
        "middle": middle_samples(ctx, z, seed=layer * 1000 + channel),
    }


def render_markdown(d: dict) -> str:
    """The dossier as a page for the labeller."""
    lines = [f"# {d['run']} — layer {d['layer']}, channel {d['channel']}", ""]
    dist = d["distribution"]
    lines += [
        "## Distribution",
        f"mean {dist['mean']:.3f}, std {dist['std']:.3f}, positive at {dist['frac_positive']:.0%} of nodes.",
        "Quantiles: " + ", ".join(f"{k} {v:.2f}" for k, v in dist["quantiles"].items()),
        "",
        f"**Node type alone** (mean per primary type) explains held-out R² = {d['type_only_r2']:.3f} of this unit.",
        "",
    ]
    if d["importance"]:
        mean = d["importance"]["mean"]
        lines += [f"**Importance**: switching the unit off moves the model's predictions by KL {mean['kl']:.5f} nats/edge "
                  f"(loss change {mean['loss_delta']:+.5f} ± {mean['loss_delta_se']:.5f}).", ""]
    for pole in ("positive", "negative"):
        p = d[pole]
        lines += [f"## {pole.capitalize()} pole",
                  f"Top {TOP} nodes (fitting half) form {p['num_families']} families "
                  f"(effective number {p['effective_families']}). {p['in_hierarchy']:.0%} are in the subclass hierarchy"
                  + (f", median depth {p['median_depth']}." if p["median_depth"] is not None else "."), "",
                  "Type mix (share of the top 200, share of the graph): "
                  + ", ".join(f"{m['type']} {m['share']:.0%} ({m['graph_share']:.0%})" for m in p["type_mix"][:8]), "",
                  "| value | family size | name | type | degree | depth | id |", "|---|---|---|---|---|---|---|"]
        for f in p["families"]:
            name = f["name"].replace("|", "/")
            lines.append(f"| {f['value']} | {f['family_size']} | {name} | {f['type']} | {f['degree']} | {f['depth']} | {f['id']} |")
        lines += ["", "Descriptions of the first families:"]
        for f in p["families"][:DESCRIBED]:
            lines.append(f"- **{f['name']}**: {f.get('description', '')}")
        lines += ["", f"Neighbour patterns over-represented at this pole, against {p['reference']} "
                  "(share of pole nodes with at least one such neighbour, share in the reference):"]
        for pat in p["over_represented_neighbours"]:
            c = pat["count"]
            lines.append(f"- {c['dir']} `{c['edge']}` to {c['neighbour']}: {pat['share_at_pole']:.0%} vs {pat['share_in_reference']:.0%}")
        lines.append("")
    lines += ["## Correlations over all nodes (fitting half)",
              "Pearson r between the unit and each feature; counts are log1p. `nodes_with_any` is how many fitting nodes have a nonzero value.", ""]
    for sign in ("positive", "negative"):
        lines.append(f"Most {sign}:")
        for c in d["correlations"][sign]:
            lines.append(f"- r = {c['r']:+.3f}: `{json.dumps(c['feature'])}` (nodes_with_any {c['nodes_with_any']})")
        lines.append("")
    lines += ["## Nodes from across the distribution", "Random nodes from each percentile band of the unit's values.", ""]
    for band, rows in d["middle"].items():
        lines.append(f"- **{band}**: " + "; ".join(f"{r['name'][:60]} ({r['type']}, {r['value']})" for r in rows))
    return "\n".join(lines) + "\n"


def check(ctx: Context, layer: int, channel: int, label: dict, examples: int = 8) -> dict:
    """How a label fits the unit on the fitting half, with its worst mistakes.

    Reports R^2 on the fitting half only: the held-out half is for scoring.
    """
    check_label(label)
    z = ctx.z(layer, channel)
    fit = ctx.fit
    prediction = predict(label, ctx.facts, z, fit)
    values = prediction.values
    residual = z[fit] - values[fit]
    total = z[fit] - z[fit].mean()
    out = {"fit_r2": 1.0 - float(residual @ residual) / float(total @ total), "coefficients": prediction.coefficients, "poles": {}}
    fit_nodes = np.flatnonzero(fit)
    for pole, sign in (("positive", 1), ("negative", -1)):
        if not label.get(pole):
            continue
        rule = evaluate(label[pole]["rule"], ctx.facts)
        strongest = fit_nodes[np.argsort(-sign * z[fit_nodes])[:TOP]]
        flagged = fit_nodes[rule[fit_nodes] > 0]
        strong = sign * z[fit_nodes] >= np.quantile(sign * z[fit_nodes], 0.99)
        out["poles"][pole] = {
            "share_of_top_200_the_rule_covers": float((rule[strongest] > 0).mean()),
            "nodes_the_rule_flags": int(len(flagged)),
            "share_of_flagged_in_top_1pct": float(strong[rule[fit_nodes] > 0].mean()) if len(flagged) else 0.0,
            "missed": [_node_row(ctx, n, z[n]) for n in strongest[rule[strongest] <= 0][:examples]],
            "false_alarms": [_node_row(ctx, n, z[n]) for n in flagged[np.argsort(sign * z[flagged])[:examples]]],
        }
    return out


def sample_units(seed: int, per_layer: int, layers: int = 3, channels: int = 256) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    return [(layer, int(c)) for layer in range(1, layers + 1) for c in sorted(rng.choice(channels, per_layer, replace=False))]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Unit dossiers, and a check for labels")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("write", "check"):
        p = sub.add_parser(name)
        p.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
        p.add_argument("--activations-dir", type=Path, required=True)
        p.add_argument("--replacement-dir", type=Path, default=None)
        p.add_argument("--run", required=True)
    write = sub.choices["write"]
    write.add_argument("--out-dir", type=Path, required=True)
    write.add_argument("--units", nargs="*", default=[], help="layer:channel")
    write.add_argument("--sample-per-layer", type=int, default=0)
    write.add_argument("--seed", type=int, default=0)
    chk = sub.choices["check"]
    chk.add_argument("--unit", required=True, help="layer:channel")
    chk.add_argument("--label", type=Path, required=True, help="a label JSON file")
    args = parser.parse_args(argv)

    ctx = load_context(args.inputs_dir, args.activations_dir, args.replacement_dir)
    if args.command == "check":
        layer, channel = (int(x) for x in args.unit.split(":"))
        try:
            result = check(ctx, layer, channel, json.loads(args.label.read_text()))
        except RuleError as error:
            raise SystemExit(f"label rejected: {error}") from error
        print(json.dumps(result, indent=1))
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
