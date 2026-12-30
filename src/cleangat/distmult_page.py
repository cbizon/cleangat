"""The result files and figures of docs/pilot/distmult.md.

``collect`` runs where the runs are (Hatteras) and writes one small JSON: for
every run directory under the given roots, its settings, its log by epoch and,
where the best epoch has been ranked on every validation edge, that score.

``figures`` runs anywhere and draws from the small files, all under
``data/distmult/``:

  - ``runs.json``                  ``collect``'s output
  - ``lookalikes_<graph>.json``    ``cleangat.graph_lookalikes`` over the rank files of the graph's runs
  - ``likeness.json``, ``relations.json``, ``direction.json``, ``lookup_<vectors>.json``   ``cleangat.distmult_probe``
  - ``interim_epochs.json``        for each ROBOKOP run ranked before it finished, the epoch that was ranked

The page's text is written by hand from the same files; ``numbers`` prints
the ones it quotes.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.synthesis import BLUE, GREEN, GREY, GRID, INK, MUTED, ORANGE, PURPLE, _save, _style, _title, midpoints

LOG_KEYS = ("epoch", "loss", "seconds")
SETTINGS = ("model", "dim", "learning_rate", "epochs", "batch_size", "num_negatives", "node_init", "layers", "scorer", "node_vectors", "node_vector_init", "features",
            "hidden", "seed", "inputs_dir")


def collect_run(run_dir: Path) -> dict:
    """One run: its settings, its log, its best epoch by the logged validation sample and its score on every validation edge if that was ranked."""
    # A run copied from elsewhere with only its log and checkpoint has no settings file; its settings are then left empty.
    config = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    log = [{key: row[key] for key in LOG_KEYS} | {"valid_mrr": row["valid"]["mrr"] if "valid" in row else None} for row in rows]
    validated = [row for row in log if row["valid_mrr"] is not None]
    out = {"settings": {key: config[key] for key in SETTINGS if key in config}, "epochs_run": len(rows), "log": log,
           "best": max(validated, key=lambda row: row["valid_mrr"]) if validated else None, "ranked": None}
    ranked = sorted(run_dir.glob("valid_ranks_*.json"))
    if ranked:
        saved = json.loads(ranked[-1].read_text())
        out["ranked"] = {key: saved[key] for key in ("epoch", "mrr", "hits_at_1", "hits_at_10", "num_triples")}
    return out


def collect(roots: dict[str, Path]) -> dict:
    """Every run under each named root, keyed ``<root name>/<path of the run below it>``."""
    out = {}
    for name, root in roots.items():
        found = sorted(root.rglob("metrics.jsonl"))
        if not found:
            raise FileNotFoundError(f"No run under {root}")
        for log in found:
            out[f"{name}/{log.parent.relative_to(root)}".removesuffix("/.")] = collect_run(log.parent)
    return out


def score_of(run: dict) -> float:
    """A run's validation MRR: over every validation edge when its best epoch was ranked, else the logged sample at its best epoch."""
    return run["ranked"]["mrr"] if run["ranked"] else run["best"]["valid_mrr"]


def figure_ladder(rows: list[tuple[str, str, float, float | None]], title: str, out: Path, xlabel: str) -> None:
    """Rows of (name, colour, MRR on every edge, MRR on edges with no twin or None), in the order given, top first."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.5, 0.42 * len(rows) + 1.4))
    for y, (name, colour, every, without) in enumerate(reversed(rows)):
        if without is not None:
            ax.plot([without, every], [y, y], color=GRID, linewidth=3, zorder=1)
            ax.scatter([without], [y], s=80, facecolor="white", edgecolor=colour, linewidth=2, zorder=3)
            ax.annotate(f"{without:.2f}", (without, y), xytext=(-7, 0), textcoords="offset points", fontsize=8.5, color=MUTED, va="center", ha="right")
        ax.scatter([every], [y], s=80, color=colour, zorder=3, edgecolor="white", linewidth=1)
        ax.annotate(f"{every:.2f}", (every, y), xytext=(7, 0), textcoords="offset points", fontsize=8.5, color=INK, va="center")
    ax.set_yticks(range(len(rows)), [name for name, *_ in reversed(rows)], fontsize=9, color=INK)
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.set_xlim(0, max(every for _, _, every, _ in rows) + 0.08)
    _title(ax, title)
    _style(ax, "x")
    _save(fig, out)


def figure_curves(scores: dict, lines: list[tuple[str, str, str, str]], title: str, out: Path, min_edges: int = 50) -> None:
    """MRR against best stand-in overlap and against degree (edges with no twin) for lines of (key in the scores, name, colour, dash)."""
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5))
    for key, name, colour, dash in lines:
        curve = [b for b in scores[key]["by_overlap"] if b["edges"] >= min_edges]
        left.plot(midpoints(curve), [b["mrr"] for b in curve], color=colour, linestyle=dash, linewidth=2, label=name)
        bins = [b for b in scores[key]["by_degree"]["lower"] if b["low"] > 0 and b["edges"] - b["edges_with_twin"] >= min_edges]
        right.plot([np.sqrt(b["low"] * b["high"]) for b in bins], [b["mrr_without_twin"] for b in bins], color=colour, linestyle=dash, linewidth=2, label=name)
    left.set_xlabel("Best stand-in overlap of the edge", fontsize=9, color=MUTED)
    left.set_ylabel("MRR, validation edges", fontsize=9, color=MUTED)
    left.set_xticks(np.arange(0, 1.01, 0.1))
    left.legend(frameon=False, fontsize=8.5, loc="upper left")
    right.set_xscale("log")
    right.set_xlabel("Training edges of the edge's less connected node (edges with no twin only)", fontsize=9, color=MUTED)
    _title(left, title)
    _title(right, "The same predictors by degree, on edges with no twin")
    for ax in (left, right):
        _style(ax)
    _save(fig, out)


def figure_grid(cells: dict[str, dict[tuple[str, str, int], float]], out: Path) -> None:
    """Validation MRR by number of message-passing layers; one panel per graph, one line per (start of the vectors, scorer)."""
    import matplotlib.pyplot as plt

    looks = {("xavier", "distmult"): ("Small start, DistMult score", ORANGE, "-"), ("xavier", "mlp"): ("Small start, MLP scorer", BLUE, "-"),
             ("normal", "distmult"): ("Large start, DistMult score", ORANGE, ":"), ("normal", "mlp"): ("Large start, MLP scorer", BLUE, ":")}
    fig, axes = plt.subplots(1, len(cells), figsize=(6.2 * len(cells), 4.6), squeeze=False)
    for ax, (graph, values) in zip(axes[0], cells.items()):
        for (start, scorer), (name, colour, dash) in looks.items():
            layers = sorted(l for (s, sc, l) in values if (s, sc) == (start, scorer))
            if layers:
                ax.plot(layers, [values[(start, scorer, l)] for l in layers], color=colour, linestyle=dash, linewidth=2, marker="o", markersize=6, label=name)
        ax.set_xticks([0, 1, 3])
        ax.set_xlabel("Layers of message passing over the free vectors", fontsize=9, color=MUTED)
        ax.set_ylabel("Validation MRR", fontsize=9, color=MUTED)
        ax.set_ylim(0, None)
        _title(ax, graph)
        _style(ax)
    axes[0][0].legend(frameon=False, fontsize=8.5, loc="lower left")
    _save(fig, out)


def figure_sizes(by_graph: dict[str, dict], out: Path) -> None:
    """DistMult's validation MRR against vector size, with the GAT and the lookup as lines; ``by_graph[name] = {"sizes": {dim: mrr}, "gat": mrr, "lookup": mrr}``."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(by_graph), figsize=(6.2 * len(by_graph), 4.4), squeeze=False)
    for ax, (graph, values) in zip(axes[0], by_graph.items()):
        dims = sorted(values["sizes"])
        ax.plot(dims, [values["sizes"][d] for d in dims], color=ORANGE, linewidth=2, marker="o", markersize=6, label="DistMult")
        for d in dims:
            ax.annotate(f"{values['sizes'][d]:.2f}", (d, values["sizes"][d]), xytext=(0, 7), textcoords="offset points", fontsize=8.5, color=INK, ha="center")
        ax.axhline(values["gat"], color=BLUE, linewidth=1.6, linestyle="--", label="GAT, 256 channels")
        ax.axhline(values["lookup"], color=INK, linewidth=1.6, linestyle=":", label="Similarity lookup")
        ax.set_xscale("log", base=2)
        ax.set_xticks(dims, [str(d) for d in dims])
        ax.set_xlabel("Numbers in each node's vector", fontsize=9, color=MUTED)
        ax.set_ylabel("Validation MRR", fontsize=9, color=MUTED)
        ax.set_ylim(0, None)
        _title(ax, graph)
        _style(ax)
    axes[0][0].legend(frameon=False, fontsize=8.5, loc="lower right")
    _save(fig, out)


def figure_training(runs: list[tuple[str, str, str, list[dict]]], out: Path) -> None:
    """Training loss and validation MRR by epoch for runs of (name, colour, dash, log)."""
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8))
    for name, colour, dash, log in runs:
        left.plot([row["epoch"] for row in log], [row["loss"] for row in log], color=colour, linestyle=dash, linewidth=2, label=name)
        scored = [row for row in log if row["valid_mrr"] is not None]
        right.plot([row["epoch"] for row in scored], [row["valid_mrr"] for row in scored], color=colour, linestyle=dash, linewidth=2, label=name)
    left.set_yscale("log")
    left.set_ylabel("Training loss (cross-entropy over true and false edges)", fontsize=9, color=MUTED)
    right.set_ylabel("Validation MRR (20,000 sampled edges)", fontsize=9, color=MUTED)
    for ax in (left, right):
        ax.set_xlabel("Epoch", fontsize=9, color=MUTED)
        _style(ax)
    right.legend(frameon=False, fontsize=8.5, loc="lower right")
    _title(left, "How closely each model fits its training edges")
    _title(right, "And how well it then ranks held-out ones")
    _save(fig, out)


def figure_likeness(likeness: dict, lines: list[tuple[str, str, str, str]], out: Path) -> None:
    """Cosine of two nodes' vectors against the overlap of their neighbourhoods: the median pair and the middle half, per set of vectors."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.5, 5))
    for key, name, colour, dash in lines:
        rows = [row for row in likeness["vectors"][key]["by_overlap"] if row["pairs"]]
        x = [-0.05 if row["high"] == 0 else (row["low"] + row["high"]) / 2 for row in rows]
        ax.plot(x, [row["median"] for row in rows], color=colour, linestyle=dash, linewidth=2, marker="o", markersize=4, label=name)
        ax.fill_between(x, [row["q25"] for row in rows], [row["q75"] for row in rows], color=colour, alpha=0.08, linewidth=0)
    ax.set_xticks([-0.05] + list(np.arange(0.05, 1.0, 0.1)), ["nothing\nshared"] + [f"{low:.1f} to {low + 0.1:.1f}" for low in np.arange(0, 1.0, 0.1)], fontsize=8)
    ax.set_xlabel("Overlap of the two nodes' training neighbourhoods", fontsize=9, color=MUTED)
    ax.set_ylabel("Cosine of the two nodes' vectors", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _title(ax, "Nodes with more edges in common have closer vectors, in every model")
    _style(ax)
    _save(fig, out)


def figure_relations(relations: dict, out: Path, first: str = "distmult", others: tuple[tuple[str, str, str], ...] = (("rotate", "RotatE", PURPLE), ("gat", "GAT", BLUE)),
                     shown: int = 30) -> None:
    """Per relation, DistMult's MRR minus each other model's, largest relations first, with what kind of relation each is."""
    import matplotlib.pyplot as plt

    rows = sorted(relations["relations"], key=lambda row: -row["held_out_edges"])[:shown]
    rows = sorted(rows, key=lambda row: row["mrr"][first] - row["mrr"][others[-1][0]])
    fig, ax = plt.subplots(figsize=(11, 0.3 * len(rows) + 1.6))
    for y, row in enumerate(rows):
        for offset, (key, _, colour) in zip((0.17, -0.17), others):
            ax.barh(y + offset, row["mrr"][first] - row["mrr"][key], height=0.32, color=colour)
        kind = "both ways" if row["both_ways"] >= 0.9 else "same kind of node at both ends" if row["pool_overlap"] >= 0.15 else ""
        ax.annotate(kind, (1.0, y), xycoords=("axes fraction", "data"), xytext=(6, 0), textcoords="offset points", fontsize=8, color=MUTED, va="center")
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_yticks(range(len(rows)), [f"{row['name'][:38]}  ({row['held_out_edges']:,})" for row in rows], fontsize=8.5, color=INK)
    ax.set_xlabel("DistMult's validation MRR minus the other model's.  Right of the line: DistMult is ahead.", fontsize=9, color=MUTED)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colour) for _, _, colour in others], labels=[f"against {name}" for _, name, _ in others], frameon=False, fontsize=9, loc="lower right")
    _title(ax, f"The {len(rows)} largest relations: where DistMult is ahead and where it is behind")
    _style(ax, "x")
    fig.subplots_adjust(right=0.8)
    _save(fig, out)


# What each ROBOKOP predictor is, for the figures: key in lookalikes_robokop.json's scores, name, colour, and the run whose log says how far it got.
# Orange: a free vector per node and no message passing. Blue: message passing. Grey: neither. Black: no model.
# The learning rate is in every name: free vectors alone were trained at two rates, everything else at 0.001 only.
ROBOKOP_LADDER = (
    ("vectors_xavier_text_L0_distmult", "Free + text, small start, product, no layers, 0.001", ORANGE, "here/robokop/vectors_xavier_text_L0_distmult"),
    ("vectors_text_L0_distmult", "Free + text, large start, product, no layers, 0.001", ORANGE, "here/robokop/vectors_text_L0_distmult"),
    ("distmult", "Free, small start, product, 0.001 (DistMult)", ORANGE, "models/distmult_lr0.001"),
    ("distmult_lr0.01", "Free, small start, product, 0.01", ORANGE, "models/distmult_lr0.01"),
    ("distmult_normal", "Free, large start, product, 0.001", ORANGE, "here/robokop/distmult_normal"),
    ("mlp_xavier_lr0.001", "Free, small start, MLP, 0.001", ORANGE, "here/robokop/mlp_xavier_lr0.001"),
    ("mlp_xavier_lr0.01", "Free, small start, MLP, 0.01", ORANGE, "here/robokop/mlp_xavier_lr0.01"),
    ("mlp_lr0.001", "Free, large start, MLP, 0.001", ORANGE, "models/mlp_lr0.001"),
    ("mlp", "Free, large start, MLP, 0.01", ORANGE, "models/mlp_lr0.01"),
    ("gat_vectors_xavier_text_distmult", "GAT over free + text, small start, product, 0.001", BLUE, "here/robokop/gat_vectors_xavier_text_distmult"),
    ("gat_node_vectors_and_text", "GAT over free + text, large start, MLP, 0.001", BLUE, "vectors/gat_node_vectors_and_text"),
    ("gat_node_vectors", "GAT over free, large start, MLP, 0.001", BLUE, "vectors/gat_node_vectors"),
    ("gat_distmult", "GAT over text, product, 0.001", BLUE, "here/robokop/gat_distmult"),
    ("gat", "GAT over text, MLP, 0.001 (the GAT of every earlier page)", BLUE, None),
    ("features_mlp", "Text, MLP, no layers, 0.001", GREY, None),
    ("similarity", "Similarity lookup, no model", INK, None),
)
GRAPH_TITLES = {"fb15k237": "FB15k-237", "hetionet": "Hetionet", "robokop": "ROBOKOP"}


def epochs_note(runs: dict, key: str | None, interim: dict[str, int]) -> str:
    """How far a run got, for a figure label: empty when it ran every epoch asked for.

    ``interim`` gives, for a run ranked before it finished, the epoch whose
    checkpoint was ranked, by the run's directory name.
    """
    if key is None or key not in runs or not runs[key]["settings"]:
        return ""
    run = runs[key]
    asked = run["settings"]["epochs"]
    if run["epochs_run"] >= asked:
        return ""
    return f" [epoch {interim[key.rsplit('/', 1)[-1]]} of {asked}]"


def grid_cells(runs: dict, graph: str) -> dict[tuple[str, str, int], float]:
    """The free-vector runs of ``cleangat.train`` on one graph, by (start of the vectors, scorer, layers)."""
    cells = {}
    for key, run in runs.items():
        settings = run["settings"]
        if key.startswith(f"here/{graph}/vectors_") and run["best"] is not None:
            # A run from before the start could be chosen used the standard normal one.
            cells[(settings.get("node_vector_init", "normal"), settings["scorer"], settings["layers"])] = score_of(run)
    return cells


def figures(data_dir: Path, out_dir: Path) -> list[str]:
    """Draw every figure of the page from the files in ``data_dir``; returns what was left out because its run has no ranks yet."""
    read = lambda name: json.loads((data_dir / name).read_text())
    runs, robokop, interim = read("runs.json"), read("lookalikes_robokop.json")["scores"], read("interim_epochs.json")
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = [key for key, *_ in ROBOKOP_LADDER if key not in robokop]
    present = [row for row in ROBOKOP_LADDER if row[0] in robokop]

    ladder = sorted(((name + epochs_note(runs, run, interim), colour, robokop[key]["mrr"], robokop[key]["mrr_without_twin"]) for key, name, colour, run in present), key=lambda row: -row[2])
    figure_ladder(ladder, "ROBOKOP: vector, start, score and learning rate", out_dir / "distmult-ladder.png",
                  "Validation MRR.  Filled: every edge.  Hollow: sampled edges with no twin.")

    figure_grid({GRAPH_TITLES["fb15k237"]: grid_cells(runs, "fb15k237")}, out_dir / "distmult-grid.png")

    logs = [("DistMult", ORANGE, "-", "models/distmult_lr0.001"), ("Free vectors + text, DistMult score, no layers", ORANGE, "--", "here/robokop/vectors_xavier_text_L0_distmult"),
            ("Free vectors, MLP scorer (rate 0.01)", ORANGE, ":", "models/mlp_lr0.01"), ("GAT over text, MLP scorer", BLUE, "-", "models/residual_layernorm"),
            ("GAT over text, DistMult score", BLUE, "--", "here/robokop/gat_distmult"), ("GAT over free vectors + text, MLP scorer", PURPLE, "-", "vectors/gat_node_vectors_and_text"),
            ("GAT over free vectors + text, small start, DistMult score", PURPLE, "--", "here/robokop/gat_vectors_xavier_text_distmult")]
    missing += [key for *_, key in logs if key not in runs]
    figure_training([(name, colour, dash, runs[key]["log"]) for name, colour, dash, key in logs if key in runs], out_dir / "distmult-training.png")

    models = [("distmult", "DistMult", ORANGE, "-"), ("vectors_xavier_text_L0_distmult", "Free vectors + text, DistMult score, no layers", ORANGE, "--"),
              ("mlp", "Free vectors, MLP scorer (rate 0.01)", ORANGE, ":"), ("gat_vectors_xavier_text_distmult", "GAT over free vectors + text, DistMult score", PURPLE, "--"),
              ("gat_node_vectors_and_text", "GAT over free vectors + text, MLP scorer", PURPLE, "-"), ("gat_distmult", "GAT over text, DistMult score", BLUE, "--"),
              ("gat", "GAT over text, MLP scorer", BLUE, "-"), ("similarity", "Similarity lookup", INK, "-")]
    figure_curves(robokop, [line for line in models if line[0] in robokop], "ROBOKOP: the models by best stand-in overlap", out_dir / "distmult-curves.png")

    lookups = [("distmult", "DistMult", ORANGE, "-"), ("lookup_distmult", "Lookup by DistMult's vectors", ORANGE, "--"), ("gat", "GAT", BLUE, "-"),
               ("lookup_gat", "Lookup by the GAT's vectors", BLUE, "--"), ("similarity", "Lookup by neighbourhood overlap", INK, "-"),
               ("lookup_svd", "Lookup by untrained factorisation (SVD) vectors", GREY, "--")]
    missing += [key for key, *_ in lookups if key not in robokop]
    figure_curves(robokop, [line for line in lookups if line[0] in robokop], "ROBOKOP: each model beside a lookup that uses its vectors as likeness", out_dir / "distmult-lookups.png")

    figure_likeness(read("likeness.json"), [("distmult", "DistMult", ORANGE, "-"), ("gat", "GAT (final layer)", BLUE, "-"), ("mlp", "Free vectors, MLP scorer (rate 0.01)", ORANGE, ":"),
                                            ("rotate", "RotatE", PURPLE, "-"), ("svd", "Untrained factorisation (SVD)", GREY, "--")], out_dir / "distmult-likeness.png")

    sizes = {}
    for graph, reference in (("robokop", "models/distmult_lr0.001"), ("fb15k237", "vectors/kge/fb15k237/distmult_lr0.001")):
        scores = read(f"lookalikes_{graph}.json")["scores"]
        by_dim = {run["settings"]["dim"]: score_of(run) for key, run in runs.items() if key.startswith(f"here/{graph}/distmult_dim") and run["best"] is not None}
        sizes[GRAPH_TITLES[graph]] = {"sizes": by_dim | {256: score_of(runs[reference])}, "gat": scores["gat"]["mrr"], "lookup": scores["similarity"]["mrr"]}
    figure_sizes(sizes, out_dir / "distmult-sizes.png")

    figure_relations(read("relations.json"), out_dir / "distmult-relations.png")
    return missing


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="The result files and figures of docs/pilot/distmult.md")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("collect", help="every run under the given roots, into one small file")
    one.add_argument("--roots", nargs="+", required=True, metavar="NAME=DIR", help="directories to search for runs (a run has metrics.jsonl)")
    one.add_argument("--output", type=Path, required=True)
    one = commands.add_parser("figures", help="draw the page's figures from the small files")
    one.add_argument("--data-dir", type=Path, default=Path("data/distmult"))
    one.add_argument("--output-dir", type=Path, default=Path("docs/pilot/figures"))
    args = parser.parse_args(argv)
    if args.command == "figures":
        missing = figures(args.data_dir, args.output_dir)
        print(f"Left out, not ranked or collected yet: {missing}" if missing else "Every figure is complete", flush=True)
        return
    roots = {}
    for item in args.roots:
        name, _, path = item.partition("=")
        if not name or not path:
            raise ValueError(f"--roots takes NAME=DIR, got {item!r}")
        roots[name] = Path(path)
    result = collect(roots)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result) + "\n")
    print(json.dumps({name: {"epochs_run": run["epochs_run"], "score": score_of(run) if run["best"] else None} for name, run in result.items()}, indent=1), flush=True)


if __name__ == "__main__":
    main()
