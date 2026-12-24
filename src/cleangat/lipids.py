"""Why the lipids stand out: volume, or a pattern in the graph?

Lipid pathway series and lipid chemicals are the largest principal directions of
every layer of every model, trained or not, with text or without. This module
looks at the graph for the reason. It needs no model except for one section
that reads stored activations.

The block, as node sets
  - **series pathways**: SMPDB pathways whose name starts with one of four
    stems (``SERIES``). Each series is one pathway template written out once
    per combination of acyl chains.
  - **hub genes**: genes with at least ``HUB_MIN_EDGES`` edges of the two
    relations in ``HUB_RELATIONS``. There is a wide gap in that count (30
    genes at 13,600 or more, the next at 2,500), so the threshold is not
    delicate.
  - **cofactors**: participants found in at least half the pathways of a
    series (water, NADH, coenzyme A, ...).
  - **lipid chemicals**: chemical nodes (individual lipid molecules) that take part in a series pathway and
    are not cofactors, or that have at least ``CHEMICALS_MIN_HUB_EDGES`` edges
    from hub genes.

The definition is structural on purpose. Names are used only to find the four
series, and afterwards as a check (``NAME_PATTERN``).

Likeness between nodes
  A node's neighbourhood is its set of (relation, direction, neighbour)
  triples. Two nodes are *exact duplicates* when the sets are equal, and
  *twins* when their Jaccard overlap is at least ``TWIN_OVERLAP``, the
  threshold the training-balance work uses for held-out edges.
"""

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import orjson
from scipy import sparse

from cleangat.families import name_key
from cleangat.features import NodeTable, load_node_table, load_relation_names
from cleangat.graph_data import KnownTriples, Triples, load_inputs
from cleangat.robokop_filter import read_lines

SERIES = (
    "Cardiolipin Biosynthesis CL",
    "De Novo Triacylglycerol Biosynthesis TG",
    "Phosphatidylcholine Biosynthesis PC",
    "Phosphatidylethanolamine Biosynthesis PE",
)
SERIES_PREFIX = "SMPDB"
PARTICIPANT = "has_participant"
HUB_RELATIONS = ("affects:abundance", "affects:transport:increased")
LIPID_RELATIONS = (PARTICIPANT, *HUB_RELATIONS)
HUB_MIN_EDGES = 10_000
COFACTOR_SHARE = 0.5
CHEMICALS_MIN_HUB_EDGES = 6
CHEMICAL_TYPES = ("SmallMolecule", "Drug", "MolecularMixture", "ChemicalEntity", "ChemicalMixture", "ComplexMolecularMixture")
TWIN_OVERLAP = 0.5
MANY_TWINS = 1_000
# Lipid shorthand such as "TG(16:0/18:1(9Z)/18:0)", and the spelled-out acylglycerol form. Only a check on the structural sets.
NAME_PATTERN = re.compile(
    r"^(TG|DG|MG|PA|PC|PE|PS|PG|PGP|PI|PIP|CL|CDP-DG|LysoPA|LysoPC|LysoPE|LPA|LPC|SM|Cer|CE|GlcCer|LacCer)\(|^1-.+-2-.+-glycerol", re.IGNORECASE
)
PATHWAYS, CHEMICALS = "Lipid pathway series", "Lipid chemicals"
MIN_FAMILY = 2_500
HELD_OUT_MINIMUM = 50  # a relation's validation edges on one side of the block are reported only if there are this many
TWIN_BINS = ((0, "no twin"), (1, "1 to 9 twins"), (10, "10 to 99 twins"), (100, "100 to 999 twins"), (MANY_TWINS, "1,000 or more twins"))
OTHER = "Everything else"
VARIANTS = {
    "plain, trained": ("plain", "checkpoint_epoch_0005"),
    "plain, untrained": ("plain", "random_init_seed_0"),
    "plain, trained, no text": ("plain_random_text", "checkpoint_epoch_0003"),
    "residual, trained": ("residual_layernorm", "checkpoint_epoch_0012"),
}


# --------------------------------------------------------------------------- the block as node sets


@dataclass(frozen=True)
class LipidSets:
    series: np.ndarray  # int8 (N,): index into SERIES, or -1
    hubs: np.ndarray  # bool (N,)
    cofactors: np.ndarray  # bool (N,)
    chemicals: np.ndarray  # bool (N,)
    hub_edges: np.ndarray  # int64 (N,): edges a node receives from hub genes through HUB_RELATIONS

    @property
    def pathways(self) -> np.ndarray:
        return self.series >= 0

    @property
    def block(self) -> np.ndarray:
        """Series pathways and lipid chemicals. Hubs and cofactors are what they attach to, not members."""
        return self.pathways | self.chemicals


def series_stem(name: str) -> str:
    """A pathway name up to its first bracket: the part that does not change across a series."""
    return name.split("(", 1)[0].strip()


def acyl_chains(name: str) -> tuple[str, ...]:
    """The chains inside the first bracket of a series pathway's name, e.g. ("16:0", "18:1(9Z)", "18:0")."""
    start = name.find("(")
    if start < 0:
        raise ValueError(f"No bracket in {name!r}")
    depth, chains, current = 0, [], ""
    for char in name[start:]:
        if char == "(":
            depth += 1
            if depth == 1:
                continue
        elif char == ")":
            depth -= 1
            if depth == 0:
                return (*chains, current)
        elif char == "/" and depth == 1:
            chains.append(current)
            current = ""
            continue
        current += char
    raise ValueError(f"Unbalanced brackets in {name!r}")


def all_triples(parts: dict[str, Triples]) -> Triples:
    return Triples(*(np.concatenate([getattr(t, field) for t in parts.values()]) for field in ("src", "rel", "dst")))


def lipid_sets(nodes: NodeTable, edges: Triples, relation_names: list[str], hub_min_edges: int = HUB_MIN_EDGES,
               chemicals_min_hub_edges: int = CHEMICALS_MIN_HUB_EDGES) -> LipidSets:
    n = nodes.num_nodes
    stems = {stem: i for i, stem in enumerate(SERIES)}
    series = np.array([stems.get(series_stem(name), -1) if prefix == SERIES_PREFIX else -1 for name, prefix in zip(nodes.names, nodes.prefixes)], dtype=np.int8)
    if not (series >= 0).any():
        raise ValueError("No series pathways found")

    hub_relation = np.isin(edges.rel, [relation_names.index(r) for r in HUB_RELATIONS])
    hubs = np.bincount(edges.src[hub_relation], minlength=n) >= hub_min_edges
    hub_edges = np.bincount(edges.dst[hub_relation & hubs[edges.src]], minlength=n)

    participant = (edges.rel == relation_names.index(PARTICIPANT)) & (series[edges.src] >= 0)
    cofactors = np.zeros(n, dtype=bool)
    for i in range(len(SERIES)):
        in_series = participant & (series[edges.src] == i)
        cofactors |= np.bincount(edges.dst[in_series], minlength=n) >= max(COFACTOR_SHARE * (series == i).sum(), 1)
    participants = np.zeros(n, dtype=bool)
    participants[edges.dst[participant]] = True

    chemical = np.isin(nodes.primary_type, [nodes.type_names.index(t) for t in CHEMICAL_TYPES if t in nodes.type_names])
    chemicals = chemical & ~cofactors & (participants | (hub_edges >= chemicals_min_hub_edges))
    return LipidSets(series=series, hubs=hubs, cofactors=cofactors, chemicals=chemicals, hub_edges=hub_edges)


def families(nodes: NodeTable, sets: LipidSets, min_size: int = MIN_FAMILY) -> tuple[np.ndarray, list[str]]:
    """Every node in exactly one family: the two lipid families, then each (primary type, source) with ``min_size`` nodes, then the rest.

    Returns the family index per node and the family names, lipid families first and the others largest first.
    """
    keys = np.array([f"{nodes.type_names[t]}, {p}" for t, p in zip(nodes.primary_type, nodes.prefixes)], dtype=object)
    keys[sets.chemicals] = CHEMICALS
    keys[sets.pathways] = PATHWAYS
    counts = Counter(keys.tolist())
    names = [f for f in (PATHWAYS, CHEMICALS) if f in counts]
    names += [f for f, c in counts.most_common() if c >= min_size and f not in names]
    index = {f: i for i, f in enumerate(names)}
    label = np.array([index.get(k, len(names)) for k in keys], dtype=np.int32)
    return label, [*names, OTHER]


# --------------------------------------------------------------------------- volume


def volume(edges: Triples, member: np.ndarray, relation_names: list[str]) -> dict:
    """How much of the graph a node set is: its share of nodes, of edges, and of each relation's edges."""
    touching = member[edges.src] | member[edges.dst]
    total = np.bincount(edges.rel, minlength=len(relation_names))
    inside = np.bincount(edges.rel[touching], minlength=len(relation_names))
    return {
        "nodes": int(member.sum()), "node_share": float(member.mean()),
        "edges": int(touching.sum()), "edge_share": float(touching.mean()),
        "relations": [{"name": relation_names[r], "edges": int(total[r]), "touching": int(inside[r])} for r in np.argsort(-total) if total[r]],
    }


def type_shares(nodes: NodeTable, sets: LipidSets) -> list[dict]:
    """For each primary type with a block member: its nodes, and how many are series pathways or lipid chemicals."""
    out = []
    for t in np.argsort(-np.bincount(nodes.primary_type, minlength=len(nodes.type_names))):
        of_type = nodes.primary_type == t
        if (of_type & sets.block).any():
            out.append({"type": nodes.type_names[t], "nodes": int(of_type.sum()), "pathways": int((of_type & sets.pathways).sum()), "chemicals": int((of_type & sets.chemicals).sum())})
    return out


def collapsed_size(edges: Triples, classes: np.ndarray, within: np.ndarray) -> dict:
    """Nodes and edges left if every set of exact duplicates inside ``within`` became one node."""
    merged = np.where(within, classes + len(classes), np.arange(len(classes)))  # class ids moved clear of node ids
    _, merged = np.unique(merged, return_inverse=True)
    num_nodes, num_relations = int(merged.max()) + 1, int(edges.rel.max()) + 1
    keys = np.unique((merged[edges.src] * num_relations + edges.rel) * num_nodes + merged[edges.dst])
    return {"nodes": num_nodes, "edges": int(len(keys))}


def family_volume(edges: Triples, label: np.ndarray, num_families: int) -> list[dict]:
    """Per family: nodes, edges touching it, and its nodes' median degree."""
    degree = np.bincount(edges.src, minlength=len(label)) + np.bincount(edges.dst, minlength=len(label))
    out = []
    for f in range(num_families):
        member = label == f
        out.append({"nodes": int(member.sum()), "edges": int((member[edges.src] | member[edges.dst]).sum()),
                    "median_degree": float(np.median(degree[member])) if member.any() else 0.0})
    return out


# --------------------------------------------------------------------------- neighbourhoods and twins


def neighbourhood_matrix(edges: Triples, num_nodes: int, num_relations: int) -> tuple[sparse.csr_matrix, np.ndarray]:
    """One row per node, one column per distinct (relation, direction, neighbour); 1 where the node has it.

    Also returns each column's code, ``(2 * relation + direction) * num_nodes + neighbour``, with direction 0 when the
    row's node is the subject.
    """
    code = np.concatenate([(2 * edges.rel) * num_nodes + edges.dst, (2 * edges.rel + 1) * num_nodes + edges.src])
    owner = np.concatenate([edges.src, edges.dst])
    pairs = np.unique(owner * (2 * num_relations * num_nodes) + code)
    owner, code = np.divmod(pairs, 2 * num_relations * num_nodes)
    columns, column = np.unique(code, return_inverse=True)
    matrix = sparse.csr_matrix((np.ones(len(owner), dtype=np.float32), (owner, column)), shape=(num_nodes, len(columns)))
    matrix.sort_indices()
    return matrix, columns


def duplicate_classes(matrix: sparse.csr_matrix) -> np.ndarray:
    """A class id per node; two nodes share one exactly when their rows are equal. A node with an empty row is alone."""
    n = matrix.shape[0]
    degree = np.diff(matrix.indptr)
    filled = np.flatnonzero(degree > 0)
    rng = np.random.default_rng(0)
    digest = np.zeros((n, 2), dtype=np.uint64)
    for k in range(2):
        weights = rng.integers(0, np.iinfo(np.uint64).max, size=matrix.shape[1], dtype=np.uint64, endpoint=True)
        digest[filled, k] = np.add.reduceat(weights[matrix.indices], matrix.indptr[:-1][filled])
    digest[degree == 0, 0] = np.arange(n, dtype=np.uint64)[degree == 0]  # keep empty rows apart
    keyed = np.column_stack([digest, degree.astype(np.uint64), (degree == 0).astype(np.uint64)])
    _, first, classes = np.unique(keyed, axis=0, return_index=True, return_inverse=True)
    classes = classes.ravel()
    # the digests are a shortcut; check every node against its class's first member
    representative = first[classes]
    for node in np.flatnonzero(representative != np.arange(n)):
        own = matrix.indices[matrix.indptr[node] : matrix.indptr[node + 1]]
        other = matrix.indices[matrix.indptr[representative[node]] : matrix.indptr[representative[node] + 1]]
        if not np.array_equal(own, other):
            raise RuntimeError(f"Digest collision between nodes {node} and {representative[node]}")
    return classes


def twins(matrix: sparse.csr_matrix, rows: np.ndarray, threshold: float = TWIN_OVERLAP, chunk: int = 256) -> dict[str, np.ndarray]:
    """For each node in ``rows``, compared with every other node: the largest Jaccard overlap, who has it, and how many reach ``threshold``."""
    degree = np.diff(matrix.indptr).astype(np.float64)
    transposed = matrix.T.tocsr()
    best = np.zeros(len(rows))
    partner = np.full(len(rows), -1, dtype=np.int64)
    count = np.zeros(len(rows), dtype=np.int64)
    for start in range(0, len(rows), chunk):
        block = rows[start : start + chunk]
        shared = (matrix[block] @ transposed).tocsr()
        for i, node in enumerate(block):
            others = shared.indices[shared.indptr[i] : shared.indptr[i + 1]]
            common = shared.data[shared.indptr[i] : shared.indptr[i + 1]].astype(np.float64)
            keep = others != node
            others, common = others[keep], common[keep]
            if not len(others):
                continue
            overlap = common / (degree[node] + degree[others] - common)
            top = int(np.argmax(overlap))
            best[start + i], partner[start + i], count[start + i] = overlap[top], others[top], int((overlap >= threshold).sum())
    return {"best": best, "partner": partner, "count": count}


def edge_twins(matrix: sparse.csr_matrix, known: KnownTriples, held_out: Triples, threshold: float = TWIN_OVERLAP, chunk: int = 256) -> dict[str, np.ndarray]:
    """For each held-out edge (s, r, o): the nodes that could stand in for s or for o.

    A stand-in for s is another node s' with (s', r, o) among the ``known``
    (training) edges; likewise o' with (s, r, o'). ``matrix`` holds training
    neighbourhoods. ``best`` is the largest overlap between a stand-in and the
    node it stands in for, 0 when there is no stand-in; ``count`` is how many
    stand-ins reach ``threshold``. Every candidate is compared, none sampled.
    """
    degree = np.diff(matrix.indptr).astype(np.float64)
    transposed = matrix.T.tocsr()
    best = np.zeros(len(held_out))
    count = np.zeros(len(held_out), dtype=np.int64)
    for start in range(0, len(held_out), chunk):
        s, r, o = (a[start : start + chunk] for a in (held_out.src, held_out.rel, held_out.dst))
        shared_s = (matrix[s] @ transposed).tocsr()
        shared_o = (matrix[o] @ transposed).tocsr()
        for i in range(len(s)):
            for shared, node, as_subject in ((shared_s, s[i], True), (shared_o, o[i], False)):
                others = shared.indices[shared.indptr[i] : shared.indptr[i + 1]].astype(np.int64)
                common = shared.data[shared.indptr[i] : shared.indptr[i + 1]].astype(np.float64)
                keep = others != node
                others, common = others[keep], common[keep]
                if not len(others):
                    continue
                relation = np.full(len(others), r[i])
                has_edge = known.contains(others, relation, np.full(len(others), o[i])) if as_subject else known.contains(np.full(len(others), s[i]), relation, others)
                if not has_edge.any():
                    continue
                overlap = (common / (degree[node] + degree[others] - common))[has_edge]
                best[start + i] = max(best[start + i], overlap.max())
                count[start + i] += int((overlap >= threshold).sum())
    return {"best": best, "count": count}


def redundancy(classes: np.ndarray, found: dict[str, np.ndarray], label: np.ndarray, family_names: list[str], many: int = MANY_TWINS) -> list[dict]:
    """Per family, over all its nodes: how many are exact duplicates of another node, how many have a twin, and how many twins."""
    class_size = np.bincount(classes)[classes]
    out = []
    for f, name in enumerate(family_names):
        member = label == f
        twinned = member & (found["best"] >= TWIN_OVERLAP)
        out.append({
            "family": name, "nodes": int(member.sum()),
            "duplicated": float((class_size[member] > 1).mean()),
            "distinct_neighbourhoods": int(len(np.unique(classes[member]))),
            "largest_class": int(class_size[member].max()),
            "median_best_overlap": float(np.median(found["best"][member])),
            "with_twin": float(twinned.sum() / member.sum()),
            "median_twins": float(np.median(found["count"][member])),
            "with_many_twins": float((found["count"][member] >= many).mean()),
            "twin_in_family": float((label[found["partner"][twinned]] == f).mean()) if twinned.any() else float("nan"),
        })
    return out


def largest_classes(classes: np.ndarray, found: dict[str, np.ndarray], matrix: sparse.csr_matrix, codes: np.ndarray, nodes: NodeTable, relation_names: list[str],
                    label: np.ndarray, family_names: list[str], listed: int = 12, shown: int = 4) -> list[dict]:
    """The largest sets of nodes with identical neighbourhoods: what they are and the edges they all have."""
    n = nodes.num_nodes
    size = np.bincount(classes)
    out = []
    for c in np.argsort(-size, kind="stable")[:listed]:
        members = np.flatnonzero(classes == c)
        first = int(members[0])
        columns = codes[matrix.indices[matrix.indptr[first] : matrix.indptr[first + 1]]]
        shared = [f"{relation_names[k // 2]} {'to' if k % 2 == 0 else 'from'} {nodes.names[v]}" for k, v in zip((columns // n).tolist(), (columns % n).tolist())]
        family, count = Counter(label[members].tolist()).most_common(1)[0]
        out.append({"size": int(size[c]), "family": family_names[family], "family_share": count / len(members), "degree": len(columns),
                    "median_twins": float(np.median(found["count"][members])), "shared": shared[:shown],
                    "examples": [str(nodes.names[members[i]])[:60] for i in (0, len(members) // 2, len(members) - 1)]})
    return out


def held_out_twins(inputs_triples: dict[str, Triples], block: np.ndarray, relation_names: list[str], num_nodes: int, rng: np.random.Generator,
                   relations: int = 20, per_cell: int = 400, minimum: int | None = None) -> list[dict]:
    """For the commonest relations, and separately for validation edges that touch the block and those that do not: the share with a twin in training."""
    train, valid = inputs_triples["train"], inputs_triples["valid"]
    num_relations = len(relation_names)
    matrix, _ = neighbourhood_matrix(train, num_nodes, num_relations)
    known = KnownTriples.from_triples([train], num_nodes, num_relations)
    minimum = HELD_OUT_MINIMUM if minimum is None else minimum
    touching = block[valid.src] | block[valid.dst]
    counts = np.bincount(valid.rel, minlength=num_relations)
    out = []
    for r in np.argsort(-counts)[:relations]:
        for in_block in (True, False):
            edges = np.flatnonzero((valid.rel == r) & (touching == in_block))
            if len(edges) < max(minimum, 1):
                continue
            picked = valid.take(rng.choice(edges, size=min(per_cell, len(edges)), replace=False))
            found = edge_twins(matrix, known, picked)
            out.append({
                "relation": relation_names[r], "touches_block": in_block, "valid_edges": int(len(edges)), "sampled": len(picked),
                "with_twin": float((found["best"] >= TWIN_OVERLAP).mean()),
                "no_stand_in": float((found["best"] == 0).mean()), "median_twins": float(np.median(found["count"])),
            })
    return out


# --------------------------------------------------------------------------- the shape of the block


def series_shape(nodes: NodeTable, edges: Triples, sets: LipidSets, relation_names: list[str], matrix: sparse.csr_matrix, found: dict[str, np.ndarray],
                 rng: np.random.Generator, sample: int = 500) -> list[dict]:
    """Per series: how many pathways, how few distinct participants, and how much of a pathway is shared with the others."""
    n = nodes.num_nodes
    participant = (edges.rel == relation_names.index(PARTICIPANT)) & sets.pathways[edges.src]
    out = []
    for i, name in enumerate(SERIES):
        member = sets.series == i
        if not member.any():
            continue
        mine = participant & member[edges.src]
        size = np.bincount(edges.src[mine], minlength=n)[member]
        used = np.bincount(edges.dst[mine], minlength=n)
        shared_everywhere = sets.cofactors & (used >= COFACTOR_SHARE * member.sum())
        cofactor_edges = np.bincount(edges.src[mine & shared_everywhere[edges.dst]], minlength=n)[member]
        chains = [acyl_chains(nodes.names[p]) for p in np.flatnonzero(member)]
        picked = rng.choice(np.flatnonzero(member), size=min(sample, int(member.sum())), replace=False)
        differing = np.array([len(np.setxor1d(matrix.indices[matrix.indptr[a] : matrix.indptr[a + 1]], matrix.indices[matrix.indptr[b] : matrix.indptr[b + 1]]))
                              for a, b in zip(picked, found["partner"][picked])])
        out.append({
            "series": name, "pathways": int(member.sum()), "edges": int(mine.sum()),
            "participants": int((used > 0).sum()), "cofactors": int(shared_everywhere.sum()),
            "median_size": float(np.median(size)), "median_cofactors": float(np.median(cofactor_edges)),
            "chains_per_pathway": int(np.median([len(c) for c in chains])), "distinct_chains": len({c for cs in chains for c in cs}),
            "median_best_overlap": float(np.median(found["best"][member])), "median_differing": float(np.median(differing)),
            "median_twins": float(np.median(found["count"][member])),
        })
    return out


def chemicals_shape(edges: Triples, sets: LipidSets, relation_names: list[str], classes: np.ndarray) -> dict:
    """The gene side of the block: how complete the chemicals-by-hub-gene grid is."""
    hub_relation = np.isin(edges.rel, [relation_names.index(r) for r in HUB_RELATIONS])
    full = sets.chemicals & (sets.hub_edges == sets.hub_edges.max())
    inside = hub_relation & sets.hubs[edges.src] & sets.chemicals[edges.dst]
    class_size = np.bincount(classes)[classes]
    by_relation = {r: int((edges.rel[inside] == relation_names.index(r)).sum()) for r in HUB_RELATIONS}
    return {
        "hubs": int(sets.hubs.sum()), "chemicals": int(sets.chemicals.sum()), "hub_edges": int(inside.sum()), "by_relation": by_relation,
        "max_hub_edges": int(sets.hub_edges.max()), "chemicals_with_all": int(full.sum()),
        "hub_edge_counts": sorted(Counter(sets.hub_edges[sets.chemicals].tolist()).items()),
        "largest_duplicate_class": int(class_size[sets.chemicals].max()),
        "chemicals_in_pathways": int((sets.chemicals & participants_of(edges, sets, relation_names)).sum()),
    }


def participants_of(edges: Triples, sets: LipidSets, relation_names: list[str]) -> np.ndarray:
    out = np.zeros(len(sets.series), dtype=bool)
    out[edges.dst[(edges.rel == relation_names.index(PARTICIPANT)) & sets.pathways[edges.src]]] = True
    return out


def worked_example(nodes: NodeTable, edges: Triples, sets: LipidSets, relation_names: list[str], found: dict[str, np.ndarray], classes: np.ndarray) -> dict:
    """One pathway with its participants and nearest sibling, and one chemical with its genes."""
    n = nodes.num_nodes
    participant = (edges.rel == relation_names.index(PARTICIPANT)) & sets.pathways[edges.src]
    used = np.bincount(edges.dst[participant], minlength=n)
    series = int(np.argmax(np.bincount(sets.series[sets.pathways])))
    pathway = int(np.flatnonzero(sets.series == series)[0])
    sibling = int(found["partner"][pathway])

    def members(p: int) -> np.ndarray:
        return edges.dst[participant & (edges.src == p)]

    own, theirs = members(pathway), members(sibling)
    rows = [{"name": str(nodes.names[m]), "id": str(nodes.ids[m]), "pathways": int(used[m]), "cofactor": bool(sets.cofactors[m]), "in_sibling": bool(m in set(theirs.tolist()))}
            for m in own[np.argsort(-used[own])]]
    largest = np.argmax(np.bincount(classes[sets.chemicals]))  # the commonest neighbourhood among the chemicals
    one = int(np.flatnonzero(sets.chemicals & (classes == largest))[0])
    incoming = edges.dst == one
    return {
        "pathway": {"name": str(nodes.names[pathway]), "id": str(nodes.ids[pathway]), "participants": rows,
                    "sibling": str(nodes.names[sibling]), "sibling_only": [str(nodes.names[m]) for m in np.setdiff1d(theirs, own)]},
        "chemicals": {"name": str(nodes.names[one]), "id": str(nodes.ids[one]),
                    "edges": [{"relation": relation_names[r], "genes": sorted(str(nodes.names[g]) for g in edges.src[incoming & (edges.rel == r)])}
                              for r in np.unique(edges.rel[incoming])],
                    "other_edges": int((edges.src == one).sum()), "identical_nodes": int((classes == classes[one]).sum())},
    }


def twin_bins(count: np.ndarray, sets: LipidSets) -> tuple[np.ndarray, list[str]]:
    """Every node in one group: the two lipid families, and the rest by how many twins they have."""
    label = np.searchsorted([low for low, _ in TWIN_BINS], count, side="right") - 1
    names = [f"Outside the block, {name}" for _, name in TWIN_BINS]
    label[sets.pathways], label[sets.chemicals] = len(names), len(names) + 1
    return label.astype(np.int32), [*names, PATHWAYS, CHEMICALS]


def grid_samples(nodes: NodeTable, edges: Triples, sets: LipidSets, relation_names: list[str], rng: np.random.Generator, rows: int = 120, columns: int = 70) -> dict:
    """Two small pieces of the block as 0/1 grids, for drawing: chemicals by the genes that act on them, pathways by their participants."""

    def grid(picked: np.ndarray, own: np.ndarray, other: np.ndarray) -> dict:
        position = {int(node): i for i, node in enumerate(picked)}
        inside = np.isin(own, picked)
        ranked = [node for node, _ in Counter(other[inside].tolist()).most_common(columns)]
        if not ranked:
            raise ValueError("The sampled rows have no edges to draw")
        column = {node: j for j, node in enumerate(ranked)}
        cells = np.zeros((len(picked), len(ranked)), dtype=np.uint8)
        for a, b in zip(own[inside].tolist(), other[inside].tolist()):
            if b in column:
                cells[position[a], column[b]] = 1
        order = np.lexsort(cells.T[::-1])[::-1]
        return {"cells": cells[order].tolist(), "columns": [str(nodes.names[c]) for c in ranked]}

    hub_relation = np.isin(edges.rel, [relation_names.index(r) for r in HUB_RELATIONS])
    participant = edges.rel == relation_names.index(PARTICIPANT)
    chemicals = np.sort(rng.choice(np.flatnonzero(sets.chemicals), size=min(rows, int(sets.chemicals.sum())), replace=False))
    pathways = np.sort(rng.choice(np.flatnonzero(sets.pathways), size=min(rows, int(sets.pathways.sum())), replace=False))
    return {"chemicals": grid(chemicals, edges.dst[hub_relation], edges.src[hub_relation]),
            "pathways": grid(pathways, edges.src[participant], edges.dst[participant])}


# --------------------------------------------------------------------------- text


def text_likeness(text: np.ndarray, names: np.ndarray, label: np.ndarray, family_names: list[str], rng: np.random.Generator, sample: int = 2000) -> list[dict]:
    """Per family, on a sample: how alike the SapBERT embeddings and the names are."""
    out = []
    for f, name in enumerate(family_names):
        members = np.flatnonzero(label == f)
        picked = np.sort(rng.choice(members, size=min(sample, len(members)), replace=False))
        vectors = np.asarray(text[picked], dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors /= np.where(norms > 0, norms, 1.0)
        cosine = vectors @ vectors.T
        np.fill_diagonal(cosine, -np.inf)
        nearest = cosine.max(axis=1)
        np.fill_diagonal(cosine, 0.0)
        keys = Counter(name_key(str(x)) for x in names[picked])
        out.append({
            "family": name, "sampled": len(picked),
            "mean_cosine": float(cosine.sum() / (len(picked) * (len(picked) - 1))),
            "median_nearest_cosine": float(np.median(nearest)),
            "distinct_name_keys": len(keys), "largest_name_key": keys.most_common(1)[0][1] / len(picked),
        })
    return out


# --------------------------------------------------------------------------- sources


def edge_sources(graph_dir: Path, ids: np.ndarray, block: np.ndarray) -> dict:
    """Primary knowledge source of every edge record in the filtered graph, split by whether it touches the block."""
    index = {str(node_id): i for i, node_id in enumerate(ids)}
    counts: Counter = Counter()
    originals: Counter = Counter()
    for line in read_lines(graph_dir / "edges.jsonl.gz"):
        edge = orjson.loads(line)
        touches = bool(block[index[edge["subject"]]] or block[index[edge["object"]]])
        counts[(edge.get("primary_knowledge_source", "none"), touches)] += 1
        if touches:
            for side in ("subject", "object"):
                if block[index[edge[side]]]:
                    originals[(edge[side].split(":")[0], str(edge.get(f"original_{side}", edge[side])).split(":")[0])] += 1
    sources = sorted({s for s, _ in counts}, key=lambda s: -(counts[(s, True)] + counts[(s, False)]))
    return {
        "sources": [{"source": s, "touching": counts[(s, True)], "other": counts[(s, False)]} for s in sources],
        "original_prefixes": [{"prefix": p, "original": o, "edge_ends": c} for (p, o), c in originals.most_common()],
    }


def series_before_filter(raw_dir: Path, nodes: NodeTable, sets: LipidSets) -> list[dict]:
    """Per series, in the unfiltered graph: its pathways and their participants, and how many of each the filter kept.

    Streams the raw KGX files, parsing only lines that mention the series' source vocabulary.
    """
    marker = f'"{SERIES_PREFIX}:'.encode()
    stems = {stem: i for i, stem in enumerate(SERIES)}
    raw_series: dict[str, int] = {}
    for line in read_lines(raw_dir / "nodes.jsonl.gz"):
        if marker in line:
            node = orjson.loads(line)
            if node["id"].startswith(SERIES_PREFIX + ":") and series_stem(node.get("name") or "") in stems:
                raw_series[node["id"]] = stems[series_stem(node["name"])]
    members: dict[str, set[str]] = {p: set() for p in raw_series}
    predicates: Counter = Counter()
    for line in read_lines(raw_dir / "edges.jsonl.gz"):
        if marker in line:
            edge = orjson.loads(line)
            for pathway, other in ((edge["subject"], edge["object"]), (edge["object"], edge["subject"])):
                if pathway in members:
                    members[pathway].add(other)
                    predicates[(edge["predicate"], other.split(":")[0])] += 1
    kept = {str(i) for i in nodes.ids}
    out = []
    for i, name in enumerate(SERIES):
        mine = [p for p, s in raw_series.items() if s == i]
        participants = set().union(*(members[p] for p in mine)) if mine else set()
        out.append({
            "series": name, "raw_pathways": len(mine), "kept_pathways": int((sets.series == i).sum()),
            "raw_participants": len(participants), "kept_participants": len(participants & kept),
            "raw_median_size": float(np.median([len(members[p]) for p in mine])) if mine else 0.0,
            "kept_median_size": float(np.median([len(members[p] & kept) for p in mine if p in kept])) if mine else 0.0,
        })
    return [{"predicates": [{"predicate": p, "other_prefix": o, "edges": c} for (p, o), c in predicates.most_common(8)]}, *out]


# --------------------------------------------------------------------------- activations


def standardise(values: np.ndarray) -> np.ndarray:
    """(channels, nodes) with every channel at mean 0 and standard deviation 1 over all nodes."""
    z = np.asarray(values, dtype=np.float32).copy()
    z -= z.mean(axis=1, keepdims=True)
    std = z.std(axis=1, keepdims=True)
    if (std == 0).any():
        raise ValueError(f"{int((std == 0).sum())} channels never vary")
    return z / std


def participation_ratio(eigenvalues: np.ndarray) -> float:
    return float(eigenvalues.sum() ** 2 / (eigenvalues**2).sum())


def principal(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (largest first) and eigenvectors (columns) of the covariance of ``z``'s channels about their own mean."""
    centred = z - z.mean(axis=1, keepdims=True)
    values, vectors = np.linalg.eigh((centred @ centred.T).astype(np.float64) / z.shape[1])
    return values[::-1], vectors[:, ::-1]


def layer_geometry(values: np.ndarray, label: np.ndarray, family_names: list[str], leading: int = 16) -> dict:
    """Where each family sits in a layer and how much of the layer's variation it accounts for.

    With channels standardised, a layer's total variation is its number of
    channels per node. For each family: ``variation_share`` is its nodes'
    share of that total, and ``leading_share`` their share of the variation
    along the layer's ``leading`` largest directions. Both would equal the
    family's share of nodes if it were placed like any other set of nodes.
    ``offset`` is the squared distance of the family's centre from the layer's
    centre, and ``spread`` the mean squared distance of its nodes from its own
    centre, both in units of the layer's mean (so 1 is typical).
    ``own_directions`` is how many directions the family's own spread covers.
    """
    z = standardise(values)
    channels, n = z.shape
    eigenvalues, eigenvectors = principal(z)
    scores = eigenvectors[:, :leading].astype(np.float32).T @ z
    out = []
    for f, name in enumerate(family_names):
        member = label == f
        if not member.any():
            continue
        own = z[:, member]
        centre = own.mean(axis=1, keepdims=True)
        out.append({
            "family": name, "node_share": float(member.mean()),
            "variation_share": float((own**2).sum() / (channels * n)),
            "leading_share": float((scores[:, member] ** 2).sum() / (scores**2).sum()),
            "offset": float((centre**2).sum() / channels), "spread": float(((own - centre) ** 2).sum() / (channels * member.sum())),
            "own_directions": participation_ratio(principal(own)[0]) if member.sum() > 1 else 0.0,
        })
    return {"effective_directions": participation_ratio(eigenvalues), "leading_share_of_layer": float(eigenvalues[:leading].sum() / eigenvalues.sum()), "families": out}


def leading_without(values: np.ndarray, keep: np.ndarray, label: np.ndarray, family_names: list[str], nodes: NodeTable, twin_count: np.ndarray,
                    leading: int = 5, ends: int = 2000) -> dict:
    """The layer's largest directions recomputed over the nodes in ``keep`` only.

    Each end is described by its commonest family, the median number of twins of its nodes, and the share named like lipids.
    """
    z = standardise(np.asarray(values)[:, keep])
    eigenvalues, eigenvectors = principal(z)
    kept = np.flatnonzero(keep)
    described = []
    for k in range(leading):
        unit = eigenvectors[:, k].astype(np.float32) @ z
        order = np.argsort(-unit)
        row = {"share": float(eigenvalues[k] / eigenvalues.sum())}
        for end, top in (("high", order[:ends]), ("low", order[::-1][:ends])):
            family, count = Counter(label[kept[top]].tolist()).most_common(1)[0]
            row[end] = {"family": family_names[family], "share": count / len(top), "median_twins": float(np.median(twin_count[kept[top]])),
                        "named_like_lipids": float(np.mean([bool(NAME_PATTERN.search(str(x))) for x in nodes.names[kept[top]]])),
                        "examples": [str(nodes.names[kept[top[i]]])[:60] for i in (0, len(top) // 3, 2 * len(top) // 3)]}
        described.append(row)
    return {"effective_directions": participation_ratio(eigenvalues), "leading": described}


def activations(activations_dir: Path, sets: LipidSets, label: np.ndarray, family_names: list[str], nodes: NodeTable, twin_count: np.ndarray,
                layers: tuple[int, ...] = (1, 2, 3)) -> dict:
    """For each stored model and layer: where the families sit, the same by number of twins, and what leads once the block is left out."""
    bins, bin_names = twin_bins(twin_count, sets)
    out: dict = {}
    for variant, (run, sub) in VARIANTS.items():
        for layer in layers:
            values = np.load(activations_dir / run / sub / f"layer_{layer}.npy")
            out.setdefault(variant, {})[str(layer)] = {
                "all": layer_geometry(values, label, family_names), "by_twins": layer_geometry(values, bins, bin_names)["families"],
                "without_block": leading_without(values, ~sets.block, label, family_names, nodes, twin_count)}
            print(f"{variant}, layer {layer}", flush=True)
    return out


# --------------------------------------------------------------------------- everything


def compute(inputs_dir: Path, graph_dir: Path, activations_dir: Path, raw_dir: Path | None = None, seed: int = 0,
            hub_min_edges: int = HUB_MIN_EDGES, chemicals_min_hub_edges: int = CHEMICALS_MIN_HUB_EDGES, min_family: int = MIN_FAMILY) -> dict:
    inputs = load_inputs(inputs_dir)
    nodes = load_node_table(inputs_dir)
    relation_names = load_relation_names(inputs_dir)
    edges = all_triples(inputs.triples)
    n, rng = nodes.num_nodes, np.random.default_rng(seed)
    sets = lipid_sets(nodes, edges, relation_names, hub_min_edges, chemicals_min_hub_edges)
    label, family_names = families(nodes, sets, min_family)
    matrix, codes = neighbourhood_matrix(edges, n, len(relation_names))
    classes = duplicate_classes(matrix)
    named = np.array([bool(NAME_PATTERN.search(str(x))) for x in nodes.names])
    chemical = np.isin(nodes.primary_type, [nodes.type_names.index(t) for t in CHEMICAL_TYPES if t in nodes.type_names])
    result = {
        "nodes": n, "edges": len(edges), "family_names": family_names,
        "sets": {"pathways": int(sets.pathways.sum()), "chemicals": int(sets.chemicals.sum()), "hubs": sorted(str(x) for x in nodes.names[sets.hubs]),
                 "cofactors": sorted(str(x) for x in nodes.names[sets.cofactors]),
                 "chemicals_by_source": Counter(nodes.prefixes[sets.chemicals].tolist()).most_common(),
                 "chemicals_named_like_lipids": float(named[sets.chemicals].mean()),
                 "named_like_lipids_outside": int((named & chemical & ~sets.chemicals).sum()), "types": type_shares(nodes, sets)},
        "volume": {"block": volume(edges, sets.block, relation_names), "pathways": volume(edges, sets.pathways, relation_names),
                   "chemicals": volume(edges, sets.chemicals, relation_names)},
        "family_volume": family_volume(edges, label, len(family_names)),
        "collapsed": {"block": collapsed_size(edges, classes, sets.block), "everywhere": collapsed_size(edges, classes, np.ones(n, dtype=bool))},
    }
    print("sets and volume done", flush=True)
    found = twins(matrix, np.arange(n), chunk=512)  # every node against every other: about six minutes
    result["redundancy"] = redundancy(classes, found, label, family_names)
    result["largest_classes"] = largest_classes(classes, found, matrix, codes, nodes, relation_names, label, family_names)
    print("redundancy done", flush=True)
    result["series"] = series_shape(nodes, edges, sets, relation_names, matrix, found, rng)
    result["chemicals_grid"] = chemicals_shape(edges, sets, relation_names, classes)
    result["example"] = worked_example(nodes, edges, sets, relation_names, found, classes)
    result["grids"] = grid_samples(nodes, edges, sets, relation_names, rng)
    print("shape done", flush=True)
    result["held_out"] = held_out_twins(inputs.triples, sets.block, relation_names, n, rng)
    print("held-out twins done", flush=True)
    result["text"] = text_likeness(inputs.text, nodes.names, label, family_names, rng)
    result["sources"] = edge_sources(graph_dir, nodes.ids, sets.block)
    print("text and sources done", flush=True)
    result["activations"] = activations(activations_dir, sets, label, family_names, nodes, found["count"])
    result["before_filter"] = series_before_filter(raw_dir, nodes, sets) if raw_dir is not None else None
    return result


# --------------------------------------------------------------------------- figures and page

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
PLAIN, UNTRAINED, NO_TEXT, RESIDUAL = "plain, trained", "plain, untrained", "plain, trained, no text", "residual, trained"


def figure_grid(result: dict, out: Path) -> None:
    """The two shapes in the block, drawn as grids: a filled cell is an edge."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    panels = [("chemicals", "Lipid chemicals (rows) by the genes that act on them (columns)", "genes, commonest first"),
              ("pathways", "Series pathways (rows) by their participants (columns)", "participants, commonest first")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, (key, title, xlabel) in zip(axes, panels):
        cells = np.array(result["grids"][key]["cells"])
        ax.imshow(cells, aspect="auto", cmap=ListedColormap(["white", BLUE]), interpolation="nearest", vmin=0, vmax=1)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_xlabel(f"{cells.shape[1]} {xlabel}", fontsize=9, color=MUTED)
        ax.set_ylabel(f"{cells.shape[0]} drawn at random", fontsize=9, color=MUTED)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color(GRID)
    fig.suptitle("A filled cell is an edge. Solid columns are neighbours that every row has.", fontsize=11, color=MUTED, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def figure_variation(result: dict, out: Path, layer: str = "3") -> None:
    """Per model: each group's share of nodes beside its share of the variation in the layer's 16 largest directions."""
    import matplotlib.pyplot as plt

    variants = [v for v in VARIANTS if v in result["activations"]]
    fig, axes = plt.subplots(1, len(variants), figsize=(3.4 * len(variants) + 3.0, 4.8), sharey=True, squeeze=False)
    for ax, variant in zip(axes[0], variants):
        groups = result["activations"][variant][layer]["by_twins"]
        y = np.arange(len(groups))[::-1]
        ax.barh(y + 0.2, [g["node_share"] for g in groups], height=0.38, color=GRID, label="share of nodes")
        ax.barh(y - 0.2, [g["leading_share"] for g in groups], height=0.38, color=ORANGE, label="share of variation in the 16 largest directions")
        ax.set_yticks(y, [g["family"] for g in groups], fontsize=9, color=INK)
        ax.set_title(f"{variant.capitalize()}, layer {layer}", fontsize=10, color=INK, loc="left")
        ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0][0].legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2)
    fig.subplots_adjust(left=3.0 / fig.get_figwidth() * 0.9, right=0.99, top=0.82, bottom=0.08, wspace=0.1)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *("| " + " | ".join(row) + " |" for row in rows), ""]


def _clean(text: str) -> str:
    return str(text).replace("|", "/")


def page(result: dict) -> str:
    n, total_edges = result["nodes"], result["edges"]
    names = result["family_names"]
    sets, block = result["sets"], result["volume"]["block"]
    red = {r["family"]: r for r in result["redundancy"]}
    vol = dict(zip(names, result["family_volume"]))
    acts = result["activations"]
    layers = sorted(acts[PLAIN])
    last = layers[-1]

    def geometry(variant: str, layer: str, family: str, key: str = "all") -> dict:
        rows = acts[variant][layer][key]["families"] if key == "all" else acts[variant][layer][key]
        return next(r for r in rows if r["family"] == family)

    def both(variant: str, layer: str, field: str) -> float:
        return sum(geometry(variant, layer, f)[field] for f in (PATHWAYS, CHEMICALS))

    def both_twins(variant: str, layer: str) -> float:
        return sum(geometry(variant, layer, f, "by_twins")["leading_share"] for f in (PATHWAYS, CHEMICALS))

    grid, example, series = result["chemicals_grid"], result["example"], result["series"]
    biggest = max(result["family_volume"], key=lambda r: r["edges"])
    biggest_name = names[result["family_volume"].index(biggest)]
    outside = [c for c in result["largest_classes"] if c["family"] not in (PATHWAYS, CHEMICALS)]
    hmdb = next((r for r in result["sources"]["sources"] if r["source"] == "infores:hmdb"), {"touching": 0, "other": 0})
    touching_records = sum(r["touching"] for r in result["sources"]["sources"])
    collapsed = result["collapsed"]

    lines = [
        "# Why the lipids stand out", "",
        "*Generated by `python -m cleangat.lipids`. Supplement to [where-we-are.md](../where-we-are.md), sections 9.2b to 9.2f.",
        "Everything here is read from the graph, except section 7, which reads stored activations. No model was trained or run.*", "",
        "## The short answer", "",
        "**It is a pattern, not volume.** The lipid block is a very large set of nodes that the graph cannot tell apart.", "",
        f"- **Volume is ordinary.** The block is {block['node_share']:.0%} of nodes and touches {block['edge_share']:.0%} of edges. `{biggest_name}` nodes touch",
        f"  {biggest['edges'] / total_edges:.0%} of edges and hold {geometry(PLAIN, last, biggest_name)['variation_share']:.0%} of the plain model's layer-{last} variation.",
        f"  The block holds {both(PLAIN, last, 'variation_share'):.0%}.",
        f"- **The members are interchangeable.** {grid['largest_duplicate_class']:,} lipid chemicals have exactly the same edges as each other: the same",
        f"  {grid['max_hub_edges']} genes, through the same relations, and nothing else that differs. A typical lipid chemical has {red[CHEMICALS]['median_twins']:,.0f}",
        f"  *twins* (other nodes sharing at least half its edges) and a typical series pathway {red[PATHWAYS]['median_twins']:,.0f}.",
        "  A typical gene, disease or GO term has none.",
        "- **The shape is two grids.** Chemicals by genes: every chemical linked to the same genes. Pathways by participants: every",
        f"  pathway of a series lists the same {series[0]['median_cofactors']:.0f} cofactors and differs from its nearest sibling by about",
        f"  {series[0]['median_differing']:.0f} participant in {series[0]['median_size']:.0f}.",
        f"- **It comes from one source.** {hmdb['touching'] / max(touching_records, 1):.1%} of the block's edge records are from HMDB (which carries the SMPDB",
        "  pathways). HMDB writes out one pathway per combination of acyl chains and gives every member of a lipid class the same list of genes.",
        "  The redundancy is how the source enumerates the biology. Our filter did not create it, and makes it slightly worse.",
        "- **Text agrees but is not needed.** Lipid names and embeddings are far more alike than any other family's, which is why the models with",
        "  text see the same thing. The graph alone already makes the nodes identical.",
        "- **Others have the pattern at a smaller scale.** Drug-like compound series (hundreds to a few thousand compounds sharing the same three or",
        "  four target genes) and lipid chemicals outside the block. They lead the layers when the block is left out.", "",
        "## 1. What \"the lipids\" means here", "",
        "The block is defined from the graph's structure. Names are used only to find the pathway series.", "",
        f"- **Series pathways** ({sets['pathways']:,}): SMPDB pathways whose name, up to its first bracket, is one of: " + "; ".join(f"`{s}`" for s in SERIES) + ".",
        f"- **Hub genes** ({len(sets['hubs'])}): genes with at least {HUB_MIN_EDGES:,} edges of `affects:abundance` or `affects:transport:increased`. There is a wide gap",
        "  below them, so the threshold is not delicate. They are: " + ", ".join(sets["hubs"]) + ".",
        f"- **Cofactors** ({len(sets['cofactors'])}): participants found in at least half the pathways of a series: " + ", ".join(sets["cofactors"]) + ".",
        f"- **Lipid chemicals** ({sets['chemicals']:,}): chemical nodes (individual lipid molecules, mostly typed SmallMolecule) that take part in a series pathway and are not cofactors, or that have at least",
        f"  {CHEMICALS_MIN_HUB_EDGES} edges from hub genes. By source: " + ", ".join(f"{p} {c:,}" for p, c in sets["chemicals_by_source"]) + ".",
        "- **The block** is the series pathways plus the lipid chemicals. Hub genes and cofactors are what the block attaches to. They stay in their",
        "  own families below.", "",
        f"Check against names: {sets['chemicals_named_like_lipids']:.0%} of the lipid chemicals have a lipid shorthand name such as `TG(16:0/18:1(9Z)/18:0)` or the",
        f"spelled-out acylglycerol form. Another {sets['named_like_lipids_outside']:,} chemical nodes have such a name and are outside the block, mostly",
        "phosphatidylcholines and phosphatidylethanolamines that different genes act on. They come back in section 8.", "",
        "The other families are every (node type, source vocabulary) pair with at least " f"{MIN_FAMILY:,} nodes, without the block's members.", "",
        "## 2. Volume", "",
        "Share of nodes and of edges by family, and beside them the family's share of a layer's variation (channels standardised, so a layer's",
        f"variation is the same amount per node on average). Variation is for layer {last} of the plain model, trained and untrained.", "",
    ]
    rows = []
    for f in names:
        v = vol[f]
        rows.append([f, f"{v['nodes']:,}", f"{v['nodes'] / n:.1%}", f"{v['edges']:,}", f"{v['edges'] / total_edges:.1%}", f"{v['median_degree']:.0f}",
                     f"{geometry(PLAIN, last, f)['variation_share']:.1%}", f"{geometry(UNTRAINED, last, f)['variation_share']:.1%}"])
    lines += _table(["Family", "Nodes", "Share of nodes", "Edges touching it", "Share of edges", "Median degree",
                     f"Share of layer-{last} variation, trained", "Untrained"], rows)
    lines += [
        "- Edges touching a family add up to more than 100% because an edge touches two families.",
        f"- The two lipid families are {block['node_share']:.1%} of nodes together and hold {both(PLAIN, last, 'variation_share'):.0%} of the trained layer's variation",
        f"  ({both(UNTRAINED, last, 'variation_share'):.0%} untrained). No other family holds much more than its share of nodes.",
        "- Families of similar or larger size do not dominate. Size does not predict it, and neither does the number of edges.", "",
        "**The block's share of each relation.** Relations with at least 1% of their edges, and at least 100 edges, touching the block:", "",
    ]
    lines += _table(["Relation", "Edges", "Touching the block", "Share"],
                    [[f"`{r['name']}`", f"{r['edges']:,}", f"{r['touching']:,}", f"{r['touching'] / r['edges']:.0%}"] for r in block["relations"] if r["touching"] >= 0.01 * r["edges"] and r["touching"] >= 100])
    lines += ["**By node type.** Types that have a block member:", ""]
    lines += _table(["Node type", "Nodes", "Series pathways", "Lipid chemicals", "Block's share of the type"],
                    [[t["type"], f"{t['nodes']:,}", f"{t['pathways']:,}", f"{t['chemicals']:,}", f"{(t['pathways'] + t['chemicals']) / t['nodes']:.0%}"] for t in sets["types"]])
    lines += [
        "## 3. Redundancy", "",
        "A node's *neighbourhood* is its set of (relation, direction, neighbour) triples, over all edges. Two nodes are *exact duplicates* when",
        f"their neighbourhoods are equal, and *twins* when they share at least {TWIN_OVERLAP:.0%} (shared triples over triples either has). Every node was",
        "compared with every other node.", "",
    ]
    lines += _table(["Family", "Nodes", "Exact duplicate of another node", "Has a twin", "Median number of twins", f"Has {MANY_TWINS:,} or more twins",
                     "Largest set of identical nodes", "Distinct neighbourhoods"],
                    [[f, f"{red[f]['nodes']:,}", f"{red[f]['duplicated']:.0%}", f"{red[f]['with_twin']:.0%}", f"{red[f]['median_twins']:,.0f}", f"{red[f]['with_many_twins']:.0%}",
                      f"{red[f]['largest_class']:,}", f"{red[f]['distinct_neighbourhoods']:,}"] for f in names])
    lines += [
        "- **Having a twin is common.** More than half of all nodes have one. Other small molecules and the PANTHER gene families have twins about",
        "  as often as the lipids do.",
        "- **What sets the lipids apart is how many.** Thousands of twins each, against hundreds for other PubChem compounds, tens for PANTHER",
        "  families, and none for a typical gene, disease, phenotype or GO term.",
        f"- **Lipid chemicals are exact copies.** {red[CHEMICALS]['nodes']:,} chemicals have {red[CHEMICALS]['distinct_neighbourhoods']:,} distinct neighbourhoods, and one of those is",
        f"  shared by {red[CHEMICALS]['largest_class']:,} of them.",
        f"- **Series pathways are near copies.** Only {red[PATHWAYS]['duplicated']:.0%} are exact duplicates, because most keep one or two participants of their own,",
        f"  but the median overlap with the nearest other pathway is {red[PATHWAYS]['median_best_overlap']:.0%}.", "",
        "**Held-out edges.** The training-balance work found that a relation's score follows the share of its held-out edges that have a twin in",
        "training. Here that is checked per edge, with every candidate compared and none sampled. For a validation edge (s, r, o), a stand-in is",
        "another node with the same edge in training, in place of s or of o. The edge has a twin when a stand-in shares at least half its training",
        "neighbourhood with the node it replaces. Up to 400 validation edges per cell; the 20 commonest relations.", "",
    ]
    held: dict[str, dict] = {}
    for r in result["held_out"]:
        held.setdefault(r["relation"], {})[r["touches_block"]] = r

    def cell(relation: str, in_block: bool, field: str, form: str) -> str:
        return format(held[relation][in_block][field], form) if in_block in held[relation] else "–"

    lines += _table(["Relation", "Validation edges: block", "Other", "With a twin: block", "Other", "Median number of twins: block", "Other"],
                    [[f"`{r}`", cell(r, True, "valid_edges", ","), cell(r, False, "valid_edges", ","), cell(r, True, "with_twin", ".0%"), cell(r, False, "with_twin", ".0%"),
                      cell(r, True, "median_twins", ",.0f"), cell(r, False, "median_twins", ",.0f")] for r in held])
    lines += [
        "- Nearly every held-out edge that touches the block has a twin in training, and usually hundreds or thousands of them. The model has",
        "  seen the same edge on a near-identical node many times over.",
        "- The lipids are the extreme case of something general. Outside the block, relations range from most edges having a twin",
        "  (`expressed_in`, `affects:activity:decreased`) to almost none (`has_phenotype`, `regulates`).",
        "- Some shares here are higher than those on the training-balance page (`relation-scores.md`, on that work's branch), which compares 20",
        "  sampled stand-ins per edge. Comparing all of them finds twins that a sample can miss.",
        "- This is per edge in the graph, not per edge against the model. Whether an edge with a twin is ranked better than one without, inside",
        "  a relation, needs per-edge ranks from a model and is not done here.", "",
        "## 4. The shape of the block", "",
        "Two grids, joined by the chemicals that appear in both.", "",
        "![The two grids](figures/lipids-grid.png)", "",
        "**Chemicals by genes.**", "",
        f"- {grid['hubs']} hub genes: lipases, acyltransferases, lipid transfer proteins, apolipoproteins.",
        f"- {grid['chemicals_with_all']:,} chemicals have an edge from all {grid['max_hub_edges']} of them. Together the hub genes send {grid['hub_edges']:,} edges to lipid chemicals: "
        + ", ".join(f"{c:,} `{r}`" for r, c in grid["by_relation"].items()) + ".",
        "- Lipid chemicals by how many hub genes act on them (genes: chemicals): " + ", ".join(f"{k}: {c:,}" for k, c in grid["hub_edge_counts"]) + ".",
        "  The smaller counts are diacylglycerols, acyl-CoAs and pathway intermediates, each group with its own fixed gene list.",
        "- So there is no information in *which* triglyceride a gene acts on: every hub gene acts on every one.", "",
        "**Pathways by participants.** One pathway template, written out once per combination of acyl chains.", "",
    ]
    before = {r["series"]: r for r in (result["before_filter"] or [])[1:]}
    header = ["Series", "Pathways", "Chains per pathway", "Distinct chains", "Participants per pathway", "Of which cofactors shared by the series", "Distinct participants",
              "Overlap with the nearest pathway", "Participants not shared with it", "Median number of twins"]
    rows = [[s["series"], f"{s['pathways']:,}", f"{s['chains_per_pathway']}", f"{s['distinct_chains']}", f"{s['median_size']:.0f}", f"{s['median_cofactors']:.0f}",
             f"{s['participants']:,}", f"{s['median_best_overlap']:.0%}", f"{s['median_differing']:.0f}", f"{s['median_twins']:,.0f}"] for s in series]
    if before:
        header += ["Distinct participants before filtering", "Participants per pathway before filtering"]
        rows = [[*row, f"{before[s['series']]['raw_participants']:,}", f"{before[s['series']]['raw_median_size']:.0f}"] for row, s in zip(rows, series)]
    lines += _table(header, rows)
    lines += [
        f"- {sum(s['pathways'] for s in series):,} pathways are built from {sum(s['distinct_chains'] for s in series[:1])} to {max(s['distinct_chains'] for s in series)} chain names per series.",
        "  The count of pathways is the count of chain combinations, not of distinct processes.",
        "- Most of a pathway is the cofactor list, which is the same for the whole series. The rest are intermediates (acyl-CoA, lysophosphatidic",
        "  acid, phosphatidic acid, diacylglycerol) that depend on one or two of the chains and so are shared with every pathway using those chains.",
        "- Series pathways have no gene participants in this graph, before or after filtering. They connect only to chemicals.", "",
        "**A worked example.**", "",
        f"`{_clean(example['pathway']['name'])}` ({example['pathway']['id']}) has {len(example['pathway']['participants'])} participants:", "",
    ]
    lines += _table(["Participant", "Series pathways it is in", "Cofactor", "Also in the nearest sibling"],
                    [[_clean(m["name"]), f"{m['pathways']:,}", "yes" if m["cofactor"] else "", "yes" if m["in_sibling"] else "no"] for m in example["pathway"]["participants"]])
    extra = example["pathway"]["sibling_only"]
    lines += [
        f"Its nearest sibling is `{_clean(example['pathway']['sibling'])}`, which has "
        + ("no participant this one lacks." if not extra else "these participants this one lacks: " + ", ".join(_clean(x) for x in extra) + "."),
        "The only thing that tells the two apart is the end product, and for most pathways the end product is not in the graph at all (section 6).", "",
        f"`{_clean(example['chemicals']['name'])}` ({example['chemicals']['id']}) has these edges and {example['chemicals']['other_edges']} others:", "",
    ]
    lines += [f"- `{e['relation']}` from {len(e['genes'])} genes: " + ", ".join(e["genes"]) + "." for e in example["chemicals"]["edges"]]
    lines += ["", f"{example['chemicals']['identical_nodes']:,} nodes have exactly this neighbourhood.", "",
              "## 5. Text", "",
              "For 2,000 nodes drawn from each family: the mean cosine between the SapBERT embeddings of two of them, the median cosine to the nearest",
              "other one, and how many distinct names are left after dropping bracketed parts, digits and punctuation (which is where lipid variants differ).", ""]
    lines += _table(["Family", "Mean cosine between two members", "Median cosine to the nearest member", "Distinct name patterns per 2,000", "Share with the commonest pattern"],
                    [[t["family"], f"{t['mean_cosine']:.2f}", f"{t['median_nearest_cosine']:.3f}", f"{t['distinct_name_keys'] * 2000 / t['sampled']:,.0f}", f"{t['largest_name_key']:.0%}"]
                     for t in result["text"]])
    text = {t["family"]: t for t in result["text"]}
    lines += [
        f"- The lipid families are the most alike in text by a wide margin. {text[PATHWAYS]['distinct_name_keys']} name patterns cover the sampled series pathways.",
        "- So text and graph say the same thing about these nodes, and a model given both gets the signal twice.",
        "- Text is not the cause. The untrained models and the models trained with random vectors in place of text have the same leading",
        "  directions (9.2f). Section 7 puts numbers on that: the block's share of a layer is no smaller without text.", "",
        "## 6. Where it comes from", "",
        "Primary knowledge source of the edge records in the filtered graph, by whether the record touches the block. The ten largest sources:", "",
    ]
    lines += _table(["Source", "Records touching the block", "Other records"], [[f"`{r['source']}`", f"{r['touching']:,}", f"{r['other']:,}"] for r in result["sources"]["sources"][:10]])
    lines += [
        f"- {hmdb['touching'] / max(touching_records, 1):.1%} of the block's records come from HMDB. HMDB supplies {hmdb['touching'] / max(hmdb['touching'] + hmdb['other'], 1):.0%} of its records to the block.",
        "- Identifiers at the block's end of those records, as the graph has them and as the source wrote them: "
        + "; ".join(f"{r['prefix']} from {r['original']} ({r['edge_ends']:,})" for r in result["sources"]["original_prefixes"][:4]) + ".",
        "  The chemicals are HMDB metabolites that Babel mapped to PubChem or ChEBI identifiers.", "",
        "**Biology, source, or our build?**", "",
        "- *Biology* supplies the fact that a lipid class is a family of molecules differing in their acyl chains, handled by the same enzymes.",
        "- *The source* turns that into redundancy. SMPDB has one pathway record per chain combination. HMDB lists the expected members of a class",
        "  one by one and attaches the class's enzyme and transporter list to each. A statement about a class is stored as thousands of identical",
        "  statements about its members.",
        "- *Our build* neither adds nor removes it. `multi_filter_1` has no rule that touches these nodes, and every series pathway survives.",
    ]
    if before:
        cl = before[SERIES[0]]
        lines += [
            f"- *The 3-core step makes it slightly worse.* Before filtering, the {cl['raw_pathways']:,} cardiolipin pathways had {cl['raw_participants']:,} distinct participants:",
            f"  nearly every pathway had an end product of its own. A product that appears in one pathway and little else has fewer than three neighbours",
            f"  and is pruned. {cl['kept_participants']:,} participants remain, and the one node that told a pathway from its siblings is gone.",
        ]
    else:
        lines += ["- The unfiltered graph was not read for this run, so the effect of the 3-core step on the series is not reported."]
    lines += [
        "- *The split matters too.* Validation and test edges are drawn by node pair. A held-out (gene, chemical) edge leaves thousands of identical",
        "  chemicals in training with the same edge, so the lipid relations score 0.93 to 0.98 for a reason that has nothing to do with learning biology.", "",
        "## 7. Why this makes them the largest directions in a model", "",
        "A GAT layer computes a node's value from its neighbours and its own input. Nodes with the same neighbours get nearly the same value. So a",
        "set of thousands of interchangeable nodes lands on one spot, or on a thin streak, far from where the other nodes are. Principal directions",
        "are the directions of greatest variation over nodes, and a heavy lump far from the centre is exactly that.", "",
        f"Nodes outside the block grouped by how many twins they have, then the two lipid families. Each cell is the group's share of the variation",
        f"along a layer's 16 largest directions, for layers {' / '.join(layers)}. A group placed like any other set of nodes would match its share of nodes.", "",
    ]
    variants = [v for v in VARIANTS if v in acts]
    groups = [g["family"] for g in acts[PLAIN][last]["by_twins"]]
    lines += _table(["Group", "Share of nodes", *(v.capitalize() for v in variants)],
                    [[g, f"{geometry(PLAIN, last, g, 'by_twins')['node_share']:.1%}",
                      *(" / ".join(f"{geometry(v, layer, g, 'by_twins')['leading_share']:.0%}" for layer in layers) for v in variants)] for g in groups])
    lines += ["![Share of nodes against share of the leading directions](figures/lipids-variation.png)", "",
              f"Where the families sit, at layer {last} of the plain model. *Distance* is how far the family's centre is from the layer's centre and *spread* how far",
              "its nodes are from their own centre, both squared and in units of the layer's average (1 is typical). *Own directions* is how many",
              "directions the family's spread covers. Each cell is untrained / trained / trained without text.", ""]
    trio = (UNTRAINED, PLAIN, NO_TEXT)
    lines += _table(["Family", "Distance from the centre", "Spread", "Own directions"],
                    [[f, *(" / ".join(f"{geometry(v, last, f)[field]:.2f}" if field != "own_directions" else f"{geometry(v, last, f)[field]:.0f}" for v in trio)
                           for field in ("offset", "spread", "own_directions"))] for f in names])
    lines += [
        "- The lipid families sit furthest from the centre in every model, and their own variation covers fewer directions than most other",
        "  families' does.",
        f"- Untrained, the series pathways are close to a single point (spread {geometry(UNTRAINED, last, PATHWAYS)['spread']:.2f}). Training pulls them apart along a few",
        "  directions, which is the model learning to tell chain combinations apart because it is scored on them.",
        "- Outside the block the same rule holds in a weaker form: nodes with 1,000 or more twins mostly hold more than their share of the",
        "  leading directions, and nodes with no twin hold less.",
        f"- The block's share of the 16 largest directions, layers {' / '.join(layers)}: " + "; ".join(
            f"{v} " + " / ".join(f"{both_twins(v, layer):.0%}" for layer in layers) for v in variants) + f". Its share of nodes is {block['node_share']:.0%}.",
        "- Leaving the text out does not shrink the block's share. The residual model is the least affected.", "",
        "## 8. Other families with the same pattern", "",
        "**The largest sets of nodes with identical neighbourhoods.**", "",
    ]
    lines += _table(["Nodes in the set", "Family", "Edges each has", "Median number of twins", "What they all have", "Examples"],
                    [[f"{c['size']:,}", c["family"], f"{c['degree']}", f"{c['median_twins']:,.0f}", "; ".join(_clean(x) for x in c["shared"]) + (" ..." if c["degree"] > len(c["shared"]) else ""),
                      "; ".join(_clean(x) for x in c["examples"][:2])] for c in result["largest_classes"]])
    lines += [
        "- After the lipids, the largest sets are drug-like compounds with three or four edges, all to the same genes: carbonic anhydrase",
        "  inhibitors, PIM, FGFR and JAK kinase inhibitor series, many named as patent examples. Three neighbours is the least a node can have and",
        "  survive the 3-core step, so these are compounds tested against one small panel of targets and nothing else.",
        "- A second kind is ChEBI molecules whose only edges are `subclass_of` to the same three broad classes.",
        f"- They are the same pattern at a tenth of the size and a tenth of the degree: sets of about {outside[0]['size']:,} nodes with {outside[0]['degree']} edges, against"
        if outside else "- No set outside the block is listed.",
        f"  {grid['largest_duplicate_class']:,} with {result['largest_classes'][0]['degree']}." if outside else "", "",
        "**What leads a layer when the block is left out.** The principal directions recomputed over the nodes outside the block. Each end of a",
        f"direction is described by its 2,000 furthest nodes. Layer {last}.", "",
    ]
    rows = []
    for variant in (PLAIN, NO_TEXT, UNTRAINED):
        for k, d in enumerate(acts[variant][last]["without_block"]["leading"][:4], 1):
            for end in ("high", "low"):
                e = d[end]
                rows.append([variant.capitalize(), f"{k}", f"{d['share']:.0%}", end, f"{e['family']} {e['share']:.0%}", f"{e['median_twins']:,.0f}", f"{e['named_like_lipids']:.0%}",
                             "; ".join(_clean(x) for x in e["examples"][:2])])
    lines += _table(["Model", "Direction", "Share of variation", "End", "Mostly", "Median number of twins", "Named like lipids", "Examples"], rows)
    lines += ["Effective directions of each layer (how many equally important directions its variation is worth), with all nodes and with the block left out,",
              f"layers {' / '.join(layers)}:", ""]
    lines += _table(["Model", "All nodes", "Block left out"],
                    [[v.capitalize(), " / ".join(f"{acts[v][layer]['all']['effective_directions']:.0f}" for layer in layers),
                      " / ".join(f"{acts[v][layer]['without_block']['effective_directions']:.0f}" for layer in layers)] for v in variants])
    lines += [
        "- In the trained models, one end of most of the new leading directions is a set of nodes with hundreds to thousands of twins: lipid",
        "  chemicals outside the block (phosphatidylethanolamines and phosphatidylcholines) and the compound series. The other end is often",
        "  anatomy or disease terms with no twins.",
        "- A typical node has no twin, so the leading directions are still picking out interchangeable sets, only smaller ones.",
        "- The layers stay low-dimensional. Leaving the block out adds a few effective directions, not many. The lipids are the largest case of",
        "  the cause, not the whole of it.", "",
        "## 9. What this implies for the data", "",
        "**Collapsing exact duplicates** (one node per distinct neighbourhood):", "",
    ]
    lines += _table(["Where", "Nodes", "Edges"],
                    [["As built", f"{n:,}", f"{total_edges:,}"],
                     ["Exact duplicates merged inside the block", f"{collapsed['block']['nodes']:,}", f"{collapsed['block']['edges']:,}"],
                     ["Exact duplicates merged everywhere", f"{collapsed['everywhere']['nodes']:,}", f"{collapsed['everywhere']['edges']:,}"]])
    lines += [
        f"- It would take the lipid chemicals from {red[CHEMICALS]['nodes']:,} to {red[CHEMICALS]['distinct_neighbourhoods']:,} nodes and remove most of the chemicals-by-gene grid.",
        "  Nothing is lost that a graph model could use: merged nodes had the same edges, so only their names differed.",
        f"- It would barely touch the series pathways ({red[PATHWAYS]['nodes']:,} to {red[PATHWAYS]['distinct_neighbourhoods']:,}), because most differ from a sibling by one",
        "  participant. They need a rule for near-duplicates: for example one node per series, or one per pair of intermediates. That loses the",
        "  chain combinations, which is all the pathways in a series differ by.",
        "- Merged everywhere, it also removes the compound series and the `subclass_of`-only molecules.", "",
        "**What collapsing would remove:**", "",
        "- The lumps that make the lipid families the leading directions of every layer.",
        "- The easy held-out edges. With one node per neighbourhood, a held-out edge no longer has thousands of identical copies in training, so",
        "  the lipid relations would stop scoring 0.93 to 0.98 for free and the headline MRR would fall.",
        "- About an eighth of the nodes and edges, and with them training time spent on repeats.", "",
        "**What it would not remove:**", "",
        "- The low dimensionality of the layers. They stay low-dimensional with the block left out.",
        "- The pattern itself. Smaller interchangeable sets take over the leading directions. Merging exact duplicates everywhere deals with the",
        "  exact ones; near-duplicates (PANTHER families, pathway series) remain unless a near-duplicate rule is used.",
        "- The link between twins and score outside the lipids. `expressed_in` and `affects:activity:decreased` edges mostly have twins too.",
        "- The biology. Which genes act on triglycerides is kept, stated once.", "",
        "**Things to decide,** none of them done here:", "",
        "- Whether to merge at all, or keep the graph and report scores with the block set aside, as the training-balance page already does.",
        "- If merging: exact duplicates only (lossless, leaves the pathways), or a near-duplicate rule (needs a threshold and loses detail).",
        "- Whether to prune again afterwards. Merging lowers some degrees below three.",
        "- Whether the split should hold out whole sets of twins together, which would address the easy held-out edges without changing the graph.", "",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Why the lipids stand out: volume and redundancy of the lipid block")
    parser.add_argument("--inputs-dir", type=Path, default=Path("data/gat_inputs_mf1_subclass_reduced"))
    parser.add_argument("--graph-dir", type=Path, default=Path("data/robokop_baseline_1.0.5_mf1_subclass_reduced"))
    parser.add_argument("--activations-dir", type=Path, default=Path("data/activations"))
    parser.add_argument("--raw-graph-dir", type=Path, default=None, help="the unfiltered ROBOKOP graph; adds what the filter did to the series")
    parser.add_argument("--output", type=Path, default=Path("data/lipids.json"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs/pilot"))
    parser.add_argument("--hub-min-edges", type=int, default=HUB_MIN_EDGES)
    parser.add_argument("--chemicals-min-hub-edges", type=int, default=CHEMICALS_MIN_HUB_EDGES)
    parser.add_argument("--min-family", type=int, default=MIN_FAMILY)
    args = parser.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")  # files only; no window

    if args.output.exists():
        result = json.loads(args.output.read_text())
    else:
        result = compute(args.inputs_dir, args.graph_dir, args.activations_dir, args.raw_graph_dir, hub_min_edges=args.hub_min_edges,
                         chemicals_min_hub_edges=args.chemicals_min_hub_edges, min_family=args.min_family)
        args.output.write_text(json.dumps(result) + "\n")
    figures = args.docs_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    figure_grid(result, figures / "lipids-grid.png")
    figure_variation(result, figures / "lipids-variation.png")
    (args.docs_dir / "lipids.md").write_text(page(result))
    print(f"wrote {args.docs_dir / 'lipids.md'}", flush=True)


if __name__ == "__main__":
    main()
