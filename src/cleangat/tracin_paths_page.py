"""Summary numbers and figures for docs/pilot/tracin-paths.md, from the outputs of ``cleangat.tracin_paths``.

Intervals are 95% bootstrap intervals over predictions. A prediction's two ends
are averaged first, so that each prediction counts once.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cleangat.middle_edge import CONTROLS
from cleangat.middle_edge_page import bootstrap_mean
from cleangat.tracin_paths import ARMS, GROUPS

PREFERENCES = ("auc", "auc_relation", "auc_degree", "auc_both")


def load_measures(folder: Path, shards: int) -> list[dict]:
    """The measured predictions in the order of chosen.npz, from which shard i took every ``shards``-th."""
    parts = [json.loads((folder / f"measure-{i}.json").read_text()) for i in range(shards)]
    rows = [None] * sum(len(p) for p in parts)
    for i, part in enumerate(parts):
        rows[i::shards] = part
    return rows


def both_ends(row: dict, measure: str, name: str) -> float:
    """The mean of a measure over the ends of the prediction where it exists, else NaN."""
    values = [row[f"{measure}_{end}"][name] for end in "so" if row[f"{measure}_{end}"][name] is not None]
    return float(np.mean(values)) if values else np.nan


def flat(row: dict) -> dict[str, float]:
    """One prediction's measures as plain numbers; NaN where a measure does not apply."""
    joins, k = row["joins"], row["k"]
    out = {
        "two_step_exists": float(row["two_step"] > 0), "two_step_count": float(row["two_step"]), "least_connected": float(min(row["degree_s"], row["degree_o"])),
        "most_connected": float(max(row["degree_s"], row["degree_o"])), "measured": float(joins is not None), "k": float(k) if k else np.nan,
        "others_two_step": row["other_objects"]["two_step"] if row["other_objects"] else np.nan,
    }
    out |= {f"prefer_{name}": both_ends(row, "prefer", name) for name in (*PREFERENCES, "credit_share", "node_share")}
    half = [(d["half"], d["edges"], d["top_share"]) for d in (row["diffuse"]["s"], row["diffuse"]["o"]) if d["half"] is not None]
    out["half"] = float(np.mean([h for h, _, _ in half])) if half else np.nan
    out["half_share"] = float(np.mean([h / n for h, n, _ in half])) if half else np.nan
    out["top_share"] = float(np.mean([t for _, _, t in half])) if half else np.nan
    out["edges"] = float(np.mean([row["diffuse"][end]["edges"] for end in "so"]))
    out["relation_half"] = float(row["diffuse"]["relation"]["half"] or np.nan)
    credit = [row["diffuse"][part]["credit"] for part in ("s", "o", "relation")]
    out["relation_credit_share"] = credit[2] / sum(credit)
    for kind in ("top", *CONTROLS):
        # paths made only of top nodes, as a count, and the share of top pairs joined by a hidden edge
        out[f"{kind}_paths"] = joins[kind]["same"] * k * k if joins else np.nan
        out[f"{kind}_linked"] = joins[kind]["linked"] if joins else np.nan
    out["returned"] = float(joins["top"]["same"] > 0) if joins else np.nan
    for kind in CONTROLS:
        out[f"paths_above_{kind}"] = out["top_paths"] - out[f"{kind}_paths"]
        out[f"linked_above_{kind}"] = out["top_linked"] - out[f"{kind}_linked"]
    return out


def columns(rows: list[dict]) -> dict[str, np.ndarray]:
    flats = [flat(r) for r in rows]
    return {name: np.array([f[name] for f in flats]) for name in flats[0]}


def describe(table: dict[str, np.ndarray], index: np.ndarray, rng: np.random.Generator) -> dict:
    """Mean with its interval, and the median, of every measure over the given predictions, leaving out those it does not apply to."""
    out = {}
    for name, values in table.items():
        kept = values[index][~np.isnan(values[index])]
        out[name] = bootstrap_mean(kept, rng) | {"median": float(np.median(kept)) if len(kept) else None}
    return out


def paired(table: dict[str, np.ndarray], a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> dict:
    """The mean difference a - b of every measure over the pairs in which both have it."""
    out = {}
    for name, values in table.items():
        gap = values[a] - values[b]
        out[name] = bootstrap_mean(gap[~np.isnan(gap)], rng)
    return out


def summarise(rows: list[dict], samples: dict, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    table = columns(rows)
    exists = np.flatnonzero(table["two_step_exists"] > 0)
    out = {"groups": {}, "groups_with_path": {}, "matched": {}}
    for name, index in samples["group"].items():
        index = np.array(index)
        out["groups"][name] = describe(table, index, rng)
        out["groups_with_path"][name] = describe(table, np.intersect1d(index, exists), rng)
    for name, (a, b) in samples["matched"].items():
        a, b = np.array(a), np.array(b)
        out["matched"][name] = {"under": describe(table, a, rng), "other": describe(table, b, rng), "difference": paired(table, a, b, rng)}
    return out


# --------------------------------------------------------------------------- retraining


def retraining(folder: Path, seeds: tuple[int, ...] = (1, 2, 3), seed: int = 0) -> dict:
    """Per group and arm: the change in reciprocal rank and in RotatE's score against the models trained on every edge, averaged over seeds."""
    rng = np.random.default_rng(seed)
    plan = json.loads((folder / "plan.json").read_text())
    runs = {}
    for arm in ("full", *ARMS):
        loaded = [dict(np.load(folder / f"ranks-{arm}-{s}.npz")) for s in seeds]
        if any((z["index"] != [p["index"] for p in plan]).any() for z in loaded):
            raise ValueError(f"The ranks of {arm} are not in the order of the plan")
        runs[arm] = {"mrr": np.array([(1 / z["ranks"]).mean(axis=1) for z in loaded]), "score": np.array([z["score"] for z in loaded])}
    group = np.array([p["group"] for p in plan])
    out = {}
    for name in GROUPS:
        m = group == name
        entry = {"n": int(m.sum()), "neighbours_cut": float(np.median([p["neighbours_cut"] for p in plan if p["group"] == name])),
                 "share_cut": float(np.median([p["edges_cut"]["path10"] / (p["edges_s"] + p["edges_o"]) for p in plan if p["group"] == name])),
                 "full_mrr": bootstrap_mean(runs["full"]["mrr"].mean(axis=0)[m], rng), "arms": {}}
        for measure in ("mrr", "score"):
            change = {arm: runs[arm][measure].mean(axis=0) - runs["full"][measure].mean(axis=0) for arm in ARMS}
            for arm in ARMS:
                entry["arms"].setdefault(arm, {})[measure] = bootstrap_mean(change[arm][m], rng)
            for a, b in (("path1", "other1"), ("path10", "other10"), ("path10", "random10")):
                entry.setdefault("gaps", {}).setdefault(f"{a}-{b}", {})[measure] = bootstrap_mean((change[a] - change[b])[m], rng)
        # the change between two full trainings that differ only in their seed
        entry["seed_noise_mrr"] = float(np.abs(runs["full"]["mrr"][0] - runs["full"]["mrr"][1])[m].mean())
        out[name] = entry
    return out
