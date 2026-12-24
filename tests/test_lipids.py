import gzip
import json

import numpy as np
import pytest

from cleangat import lipids
from cleangat.features import NodeTable, load_node_table, load_relation_names
from cleangat.graph_data import KnownTriples, Triples, load_inputs
from cleangat.lipids import (
    PATHWAYS,
    CHEMICALS,
    acyl_chains,
    all_triples,
    collapsed_size,
    duplicate_classes,
    edge_sources,
    edge_twins,
    families,
    family_volume,
    grid_samples,
    held_out_twins,
    largest_classes,
    layer_geometry,
    leading_without,
    lipid_sets,
    main,
    neighbourhood_matrix,
    page,
    participation_ratio,
    principal,
    redundancy,
    series_before_filter,
    series_shape,
    series_stem,
    chemicals_shape,
    standardise,
    text_likeness,
    twin_bins,
    twins,
    type_shares,
    volume,
    worked_example,
)

RELATIONS = ["has_participant", "affects:abundance", "affects:transport:increased", "interacts_with"]
HUB_MIN = 8  # the toy block's hub genes have 10 edges each; no other gene has any of these relations
CHEMICALS_MIN = 3  # and each toy chemicals has an edge from all 3 of them
CHAINS = ["16:0", "18:0", "18:1(9Z)", "20:4(5Z,8Z,11Z,14Z)", "22:0"]


def toy_block():
    """A small graph with the lipid block's two shapes in it, and some unrelated nodes.

    20 pathways of one series (10 chain pairs, each written twice), each with the same 3 cofactors and 2 of 5 intermediates; 10 chemicals that 3 hub genes
    all act on (2 relations); 20 other genes joined in a ring with chords, none alike.
    """
    names, types, prefixes = [], [], []

    def add(name, node_type, prefix):
        names.append(name)
        types.append(node_type)
        prefixes.append(prefix)
        return len(names) - 1

    pairs = [(a, b) for a in range(5) for b in range(5) if a < b]
    pathways = [add(f"Cardiolipin Biosynthesis CL({CHAINS[a]}/{CHAINS[a]}/{CHAINS[b]}/{CHAINS[b]}),Metabolic", "Pathway", "SMPDB")
                for a, b in pairs + pairs]
    other_pathway = add("Histidine Metabolism,Metabolic", "Pathway", "SMPDB")
    cofactors = [add(n, "SmallMolecule", "CHEBI") for n in ("Water", "NADH", "Coenzyme A")]
    intermediates = [add(f"PA({c}/{c})", "SmallMolecule", "CHEBI") for c in CHAINS]
    chemicals = [add(f"TG({CHAINS[i % 5]}/{CHAINS[(i // 5) % 5]}/1{i}:0)", "SmallMolecule", "PUBCHEM.COMPOUND") for i in range(10)]
    hubs = [add(f"HUB{i}", "Gene", "NCBIGene") for i in range(3)]
    genes = [add(f"GENE{i}", "Gene", "NCBIGene") for i in range(20)]

    triples = []
    for p, (a, b) in zip(pathways, pairs + pairs):
        triples += [(p, 0, c) for c in cofactors] + [(p, 0, intermediates[a]), (p, 0, intermediates[b])]
    triples += [(other_pathway, 0, cofactors[0]), (other_pathway, 0, genes[0])]
    for s in chemicals:
        triples += [(hubs[0], 1, s), (hubs[1], 1, s), (hubs[2], 2, s)]
    for i, g in enumerate(genes):
        triples += [(g, 3, genes[(i + 1) % 20]), (g, 3, genes[(i * 7 + 3) % 20])]
    triples = sorted({t for t in triples if t[0] != t[2]})
    src, rel, dst = (np.array(x, dtype=np.int64) for x in zip(*triples))
    type_names = ["Gene", "Pathway", "SmallMolecule"]
    nodes = NodeTable(ids=np.array([f"{p}:{i}" for i, p in enumerate(prefixes)], dtype=object), names=np.array(names, dtype=object),
                      primary_type=np.array([type_names.index(t) for t in types], dtype=np.int16), type_names=type_names,
                      categories=np.ones((len(names), 1), dtype=np.uint8), category_names=["biolink:NamedThing"], prefixes=np.array(prefixes, dtype=object))
    parts = {"pathways": pathways, "cofactors": cofactors, "intermediates": intermediates, "chemicals": chemicals, "hubs": hubs, "genes": genes}
    return nodes, Triples(src, rel, dst), {k: np.array(v) for k, v in parts.items()}


@pytest.fixture
def toy():
    nodes, edges, parts = toy_block()
    sets = lipid_sets(nodes, edges, RELATIONS, hub_min_edges=HUB_MIN, chemicals_min_hub_edges=CHEMICALS_MIN)
    matrix, codes = neighbourhood_matrix(edges, nodes.num_nodes, len(RELATIONS))
    return {"nodes": nodes, "edges": edges, "parts": parts, "sets": sets, "matrix": matrix, "codes": codes,
            "classes": duplicate_classes(matrix), "found": twins(matrix, np.arange(nodes.num_nodes), chunk=7)}


def jaccard(matrix, a, b):
    x, y = set(matrix[a].indices.tolist()), set(matrix[b].indices.tolist())
    return len(x & y) / len(x | y) if x | y else 0.0


# --------------------------------------------------------------------------- names and sets


def test_series_stem_stops_at_the_first_bracket():
    assert series_stem("Cardiolipin Biosynthesis CL(16:0/18:1(9Z)/16:0/16:0),Metabolic") == "Cardiolipin Biosynthesis CL"
    assert series_stem("Histidine Metabolism,Metabolic") == "Histidine Metabolism,Metabolic"


def test_acyl_chains_splits_only_at_the_top_level():
    assert acyl_chains("De Novo Triacylglycerol Biosynthesis TG(14:1(9Z)/18:1(9Z)/16:0),Metabolic") == ("14:1(9Z)", "18:1(9Z)", "16:0")
    assert acyl_chains("X CL(a-13:0/i-14:0/i-16:0/a-13:0)") == ("a-13:0", "i-14:0", "i-16:0", "a-13:0")
    with pytest.raises(ValueError, match="No bracket"):
        acyl_chains("Histidine Metabolism")
    with pytest.raises(ValueError, match="Unbalanced"):
        acyl_chains("TG(16:0/18:1(9Z)")


def test_lipid_sets_finds_each_part_of_the_block(toy):
    sets, parts = toy["sets"], toy["parts"]
    assert np.flatnonzero(sets.pathways).tolist() == parts["pathways"].tolist()  # the histidine pathway is not in a series
    assert np.flatnonzero(sets.hubs).tolist() == parts["hubs"].tolist()
    assert np.flatnonzero(sets.cofactors).tolist() == parts["cofactors"].tolist()
    assert np.flatnonzero(sets.chemicals).tolist() == sorted(parts["intermediates"].tolist() + parts["chemicals"].tolist())
    assert sets.hub_edges[parts["chemicals"]].tolist() == [3] * 10 and sets.hub_edges[parts["genes"]].sum() == 0
    assert (sets.block == (sets.pathways | sets.chemicals)).all() and not sets.block[parts["cofactors"]].any()


def test_lipid_sets_needs_a_series(toy):
    nodes = toy["nodes"]
    renamed = NodeTable(nodes.ids, np.array(["x"] * nodes.num_nodes, dtype=object), nodes.primary_type, nodes.type_names, nodes.categories,
                        nodes.category_names, nodes.prefixes)
    with pytest.raises(ValueError, match="No series pathways"):
        lipid_sets(renamed, toy["edges"], RELATIONS)


def test_chemicals_need_enough_hub_edges(toy):
    strict = lipid_sets(toy["nodes"], toy["edges"], RELATIONS, hub_min_edges=HUB_MIN, chemicals_min_hub_edges=4)
    assert np.flatnonzero(strict.chemicals).tolist() == toy["parts"]["intermediates"].tolist()


def test_families_put_every_node_in_one_family_lipids_first(toy):
    label, names = families(toy["nodes"], toy["sets"], min_size=5)
    assert names == [PATHWAYS, CHEMICALS, "Gene, NCBIGene", lipids.OTHER]
    assert (label[toy["parts"]["pathways"]] == 0).all() and (label[toy["parts"]["chemicals"]] == 1).all()
    assert (label[toy["parts"]["hubs"]] == 2).all() and (label[toy["parts"]["cofactors"]] == 3).all()
    assert np.bincount(label).sum() == toy["nodes"].num_nodes


def test_type_shares_count_block_members_by_type(toy):
    rows = {r["type"]: r for r in type_shares(toy["nodes"], toy["sets"])}
    assert rows["Pathway"] == {"type": "Pathway", "nodes": 21, "pathways": 20, "chemicals": 0}
    assert rows["SmallMolecule"] == {"type": "SmallMolecule", "nodes": 18, "pathways": 0, "chemicals": 15}
    assert "Gene" not in rows


# --------------------------------------------------------------------------- volume


def test_volume_counts_edges_touching_the_set(toy):
    edges, sets = toy["edges"], toy["sets"]
    v = volume(edges, sets.block, RELATIONS)
    assert v["nodes"] == 35 and v["node_share"] == pytest.approx(35 / toy["nodes"].num_nodes)
    by_name = {r["name"]: r for r in v["relations"]}
    assert by_name["has_participant"] == {"name": "has_participant", "edges": 102, "touching": 100}
    assert by_name["affects:abundance"]["touching"] == 20 and by_name["interacts_with"]["touching"] == 0
    assert v["edges"] == 130 and v["edge_share"] == pytest.approx(130 / len(edges))


def test_family_volume_reports_nodes_edges_and_degree(toy):
    label, names = families(toy["nodes"], toy["sets"], min_size=5)
    rows = family_volume(toy["edges"], label, len(names))
    assert [r["nodes"] for r in rows] == [20, 15, 23, 4]
    assert rows[0]["edges"] == 100 and rows[0]["median_degree"] == 5.0


def test_collapsed_size_merges_exact_duplicates_only_where_asked(toy):
    edges, classes, sets = toy["edges"], toy["classes"], toy["sets"]
    nowhere = collapsed_size(edges, classes, np.zeros(len(classes), dtype=bool))
    assert nowhere == {"nodes": len(classes), "edges": len(edges)}
    block = collapsed_size(edges, classes, sets.block)
    # 10 identical chemicals become 1; 20 pathways are 10 pairs; the 5 intermediates differ
    assert block["nodes"] == len(classes) - 9 - 10
    assert block["edges"] == len(edges) - 27 - 50


# --------------------------------------------------------------------------- neighbourhoods and twins


def test_neighbourhood_matrix_keeps_relation_and_direction_apart():
    edges = Triples(np.array([0, 0, 1, 2]), np.array([0, 1, 0, 0]), np.array([2, 2, 2, 0]))
    matrix, codes = neighbourhood_matrix(edges, 3, 2)
    assert matrix.shape[0] == 3 and matrix.nnz == 8 and (matrix.data == 1).all()
    # node 0: relation 0 to 2, relation 1 to 2, relation 0 from 2
    assert sorted(codes[matrix[0].indices].tolist()) == [0 * 3 + 2, 1 * 3 + 2, 2 * 3 + 2]
    assert sorted(codes[matrix[1].indices].tolist()) == [0 * 3 + 2]
    assert len(set(matrix[0].indices) & set(matrix[1].indices)) == 1


def test_duplicate_classes_group_equal_rows_and_leave_empty_rows_alone(toy):
    classes, parts = toy["classes"], toy["parts"]
    assert len(set(classes[parts["chemicals"]].tolist())) == 1
    assert len(set(classes[parts["pathways"]].tolist())) == 10 and (np.bincount(classes[parts["pathways"]])[classes[parts["pathways"]]] == 2).all()
    assert len(set(classes[parts["genes"]].tolist())) == 20
    edges = Triples(np.array([0, 1]), np.array([0, 0]), np.array([4, 4]))
    matrix, _ = neighbourhood_matrix(edges, 5, 1)
    alone = duplicate_classes(matrix)
    assert alone[0] == alone[1] and len({alone[2], alone[3], alone[0], alone[4]}) == 4


def test_duplicate_classes_reports_a_digest_collision(monkeypatch, toy):
    class Constant:
        def integers(self, low, high, size, dtype, endpoint):
            return np.zeros(size, dtype=dtype)

    monkeypatch.setattr(np.random, "default_rng", lambda seed: Constant())
    with pytest.raises(RuntimeError, match="Digest collision"):
        duplicate_classes(toy["matrix"])


def test_twins_match_a_brute_force_comparison(toy):
    matrix, found, n = toy["matrix"], toy["found"], toy["nodes"].num_nodes
    for node in range(n):
        overlaps = np.array([jaccard(matrix, node, other) if other != node else -1.0 for other in range(n)])
        assert found["best"][node] == pytest.approx(max(overlaps.max(), 0.0))
        assert found["count"][node] == int((overlaps >= 0.5).sum())
        if found["best"][node] > 0:
            assert overlaps[found["partner"][node]] == pytest.approx(found["best"][node])
    chemicals = toy["parts"]["chemicals"]
    assert (found["best"][chemicals] == 1.0).all() and (found["count"][chemicals] == 9).all()
    assert (found["best"][toy["parts"]["genes"]] < 0.5).all()


def test_twins_of_an_isolated_node_are_none():
    matrix, _ = neighbourhood_matrix(Triples(np.array([0]), np.array([0]), np.array([1])), 3, 1)
    found = twins(matrix, np.array([2, 0]))
    assert found["best"].tolist() == [0.0, 0.0] and found["partner"].tolist() == [-1, -1] and found["count"].tolist() == [0, 0]


def test_edge_twins_finds_stand_ins_that_have_the_edge():
    # nodes 0, 1, 2 all point at 5 and 6; 0 and 1 also point at 7. Held out: 2 -> 7.
    train = Triples(np.array([0, 0, 0, 1, 1, 1, 2, 2, 3]), np.zeros(9, dtype=np.int64), np.array([5, 6, 7, 5, 6, 7, 5, 6, 8]))
    matrix, _ = neighbourhood_matrix(train, 9, 1)
    known = KnownTriples.from_triples([train], 9, 1)
    held = Triples(np.array([2, 3, 4]), np.zeros(3, dtype=np.int64), np.array([7, 5, 8]))
    found = edge_twins(matrix, known, held, chunk=2)
    assert found["best"][0] == pytest.approx(2 / 3) and found["count"][0] == 4  # 0 and 1 stand in for 2; 5 and 6 stand in for 7
    # 3 -> 5: every subject of 5 shares nothing with 3; the objects 3 does have (8) share nothing with 5
    assert found["best"][1] == 0.0 and found["count"][1] == 0
    # 4 has no training edges at all; 3 has the edge to 8 but shares nothing with 4
    assert found["best"][2] == 0.0 and found["count"][2] == 0


def test_edge_twins_also_looks_for_a_stand_in_for_the_object():
    # objects 5 and 6 have the same subjects 0 and 1; held out: 2 -> 5, and 2 -> 6 is in training
    train = Triples(np.array([0, 0, 1, 1, 2]), np.zeros(5, dtype=np.int64), np.array([5, 6, 5, 6, 6]))
    matrix, _ = neighbourhood_matrix(train, 7, 1)
    found = edge_twins(matrix, KnownTriples.from_triples([train], 7, 1), Triples(np.array([2]), np.array([0]), np.array([5])))
    assert found["best"][0] == pytest.approx(2 / 3) and found["count"][0] == 3  # 6 for the object; 0 and 1, at one half, for the subject


def test_redundancy_separates_the_block_from_the_ring(toy):
    label, names = families(toy["nodes"], toy["sets"], min_size=5)
    rows = {r["family"]: r for r in redundancy(toy["classes"], toy["found"], label, names, many=5)}
    assert rows[PATHWAYS]["duplicated"] == 1.0 and rows[PATHWAYS]["distinct_neighbourhoods"] == 10 and rows[PATHWAYS]["with_twin"] == 1.0
    assert rows[PATHWAYS]["twin_in_family"] == 1.0 and rows[PATHWAYS]["median_twins"] >= 1
    assert rows[CHEMICALS]["largest_class"] == 10 and rows[CHEMICALS]["with_many_twins"] == pytest.approx(10 / 15)
    genes = rows["Gene, NCBIGene"]
    assert genes["duplicated"] == pytest.approx(2 / 23) and genes["largest_class"] == 2  # two hubs act through the same relation
    assert genes["with_twin"] < 0.2 and genes["median_twins"] == 0


def test_largest_classes_name_what_the_members_share(toy):
    label, names = families(toy["nodes"], toy["sets"], min_size=5)
    rows = largest_classes(toy["classes"], toy["found"], toy["matrix"], toy["codes"], toy["nodes"], RELATIONS, label, names, listed=2)
    assert rows[0]["size"] == 10 and rows[0]["family"] == CHEMICALS and rows[0]["family_share"] == 1.0 and rows[0]["degree"] == 3
    assert sorted(rows[0]["shared"]) == ["affects:abundance from HUB0", "affects:abundance from HUB1", "affects:transport:increased from HUB2"]
    assert rows[0]["median_twins"] == 9 and len(rows[0]["examples"]) == 3 and rows[1]["size"] == 2


def test_held_out_twins_reports_block_and_other_edges_apart():
    nodes, edges, _ = toy_block()
    sets = lipid_sets(nodes, edges, RELATIONS, hub_min_edges=HUB_MIN, chemicals_min_hub_edges=CHEMICALS_MIN)
    rng = np.random.default_rng(0)
    held = np.zeros(len(edges), dtype=bool)
    held[rng.choice(len(edges), size=24, replace=False)] = True
    parts = {"train": edges.take(np.flatnonzero(~held)), "valid": edges.take(np.flatnonzero(held)), "test": edges.take(np.array([], dtype=np.int64))}
    rows = held_out_twins(parts, sets.block, RELATIONS, nodes.num_nodes, rng, minimum=1)
    assert sum(r["valid_edges"] for r in rows) == 24 and all(r["sampled"] == r["valid_edges"] for r in rows)
    block = [r for r in rows if r["touches_block"]]
    ring = [r for r in rows if not r["touches_block"] and r["relation"] == "interacts_with"]
    assert block and min(r["with_twin"] for r in block) >= 0.5
    assert ring and ring[0]["with_twin"] == 0.0 and ring[0]["median_twins"] == 0
    assert held_out_twins(parts, sets.block, RELATIONS, nodes.num_nodes, rng, minimum=100) == []


# --------------------------------------------------------------------------- shape


def test_series_shape_counts_what_pathways_share(toy):
    rows = series_shape(toy["nodes"], toy["edges"], toy["sets"], RELATIONS, toy["matrix"], toy["found"], np.random.default_rng(0))
    assert len(rows) == 1
    row = rows[0]
    assert row["series"] == "Cardiolipin Biosynthesis CL" and row["pathways"] == 20 and row["edges"] == 100
    assert row["participants"] == 8 and row["cofactors"] == 3 and row["median_size"] == 5 and row["median_cofactors"] == 3
    assert row["chains_per_pathway"] == 4 and row["distinct_chains"] == 5
    assert row["median_best_overlap"] == 1.0 and row["median_differing"] == 0 and row["median_twins"] >= 1


def test_chemicals_shape_describes_the_grid(toy):
    grid = chemicals_shape(toy["edges"], toy["sets"], RELATIONS, toy["classes"])
    assert grid["hubs"] == 3 and grid["chemicals"] == 15 and grid["hub_edges"] == 30
    assert grid["by_relation"] == {"affects:abundance": 20, "affects:transport:increased": 10}
    assert grid["max_hub_edges"] == 3 and grid["chemicals_with_all"] == 10 and grid["largest_duplicate_class"] == 10
    assert grid["hub_edge_counts"] == [(0, 5), (3, 10)] and grid["chemicals_in_pathways"] == 5


def test_worked_example_lists_real_nodes(toy):
    example = worked_example(toy["nodes"], toy["edges"], toy["sets"], RELATIONS, toy["found"], toy["classes"])
    pathway = example["pathway"]
    assert pathway["name"].startswith("Cardiolipin Biosynthesis CL(") and len(pathway["participants"]) == 5
    assert [p["name"] for p in pathway["participants"][:3]] == ["Water", "NADH", "Coenzyme A"] or {p["name"] for p in pathway["participants"] if p["cofactor"]} == {"Water", "NADH", "Coenzyme A"}
    assert pathway["participants"][0]["pathways"] == 20 and all(p["in_sibling"] for p in pathway["participants"]) and pathway["sibling_only"] == []
    chemicals = example["chemicals"]
    assert chemicals["name"].startswith("TG(") and chemicals["identical_nodes"] == 10 and chemicals["other_edges"] == 0
    assert {e["relation"]: e["genes"] for e in chemicals["edges"]} == {"affects:abundance": ["HUB0", "HUB1"], "affects:transport:increased": ["HUB2"]}


def test_grid_samples_are_dense_where_the_block_is(toy):
    grids = grid_samples(toy["nodes"], toy["edges"], toy["sets"], RELATIONS, np.random.default_rng(0), rows=8, columns=5)
    chemicals, pathways = np.array(grids["chemicals"]["cells"]), np.array(grids["pathways"]["cells"])
    assert chemicals.shape == (8, 3) and set(grids["chemicals"]["columns"]) == {"HUB0", "HUB1", "HUB2"}
    assert pathways.shape == (8, 5) and grids["pathways"]["columns"][:3] == ["Water", "NADH", "Coenzyme A"] or set(grids["pathways"]["columns"][:3]) == {"Water", "NADH", "Coenzyme A"}
    assert pathways[:, :3].all() and pathways.sum() <= 8 * 5


def test_twin_bins_keep_the_block_apart():
    sets = lipids.LipidSets(series=np.array([0, -1, -1, -1, -1, -1], dtype=np.int8), hubs=np.zeros(6, dtype=bool), cofactors=np.zeros(6, dtype=bool),
                            chemicals=np.array([False, True, False, False, False, False]), hub_edges=np.zeros(6, dtype=np.int64))
    label, names = twin_bins(np.array([5000, 5000, 0, 9, 10, 1000]), sets)
    assert names[-2:] == [PATHWAYS, CHEMICALS] and len(names) == 7
    assert label.tolist() == [5, 6, 0, 1, 2, 4]


# --------------------------------------------------------------------------- text and sources


def test_text_likeness_tells_copies_from_unrelated_names():
    rng = np.random.default_rng(0)
    base = rng.standard_normal(16)
    text = np.vstack([np.tile(base, (30, 1)) + 0.01 * rng.standard_normal((30, 16)), rng.standard_normal((30, 16))]).astype(np.float16)
    names = np.array([f"TG(16:0/18:{i}/18:0)" for i in range(30)] + [f"thing {chr(97 + i % 26)}{chr(97 + i // 26)}" for i in range(30)], dtype=object)
    label = np.repeat([0, 1], 30)
    copies, others = text_likeness(text, names, label, ["copies", "others"], rng, sample=20)
    assert copies["sampled"] == 20 and copies["mean_cosine"] > 0.99 and copies["median_nearest_cosine"] > 0.99
    assert copies["distinct_name_keys"] == 1 and copies["largest_name_key"] == 1.0
    assert others["mean_cosine"] < 0.3 and others["distinct_name_keys"] > 15


def write_kgx(path, records):
    with gzip.open(path, "wb") as handle:
        for record in records:
            handle.write(json.dumps(record).encode() + b"\n")


def test_edge_sources_split_records_by_whether_they_touch_the_block(tmp_path):
    ids = np.array(["SMPDB:1", "CHEBI:2", "NCBIGene:3", "NCBIGene:4"], dtype=object)
    block = np.array([True, True, False, False])
    write_kgx(tmp_path / "edges.jsonl.gz", [
        {"subject": "SMPDB:1", "object": "CHEBI:2", "primary_knowledge_source": "infores:hmdb", "original_object": "HMDB:9"},
        {"subject": "NCBIGene:3", "object": "CHEBI:2", "primary_knowledge_source": "infores:hmdb", "original_object": "HMDB:9"},
        {"subject": "NCBIGene:3", "object": "NCBIGene:4", "primary_knowledge_source": "infores:intact"},
        {"subject": "NCBIGene:4", "object": "NCBIGene:3"},
    ])
    out = edge_sources(tmp_path, ids, block)
    assert out["sources"][0] == {"source": "infores:hmdb", "touching": 2, "other": 0}
    assert {"source": "infores:intact", "touching": 0, "other": 1} in out["sources"] and {"source": "none", "touching": 0, "other": 1} in out["sources"]
    assert out["original_prefixes"] == [{"prefix": "CHEBI", "original": "HMDB", "edge_ends": 2}, {"prefix": "SMPDB", "original": "SMPDB", "edge_ends": 1}]


def test_series_before_filter_compares_the_raw_graph_with_what_was_kept(tmp_path, toy):
    nodes, sets = toy["nodes"], toy["sets"]
    kept = [str(i) for i in nodes.ids[toy["parts"]["pathways"]]]
    raw_nodes = [{"id": i, "name": str(n)} for i, n in zip(nodes.ids, nodes.names)]
    raw_nodes += [{"id": "SMPDB:900", "name": "Cardiolipin Biosynthesis CL(1:0/1:0/1:0/1:0),Metabolic"}, {"id": "CHEBI:901", "name": "CL(1:0/1:0/1:0/1:0)"},
                  {"id": "SMPDB:902"}, {"id": "GO:1", "name": "not a pathway"}]
    write_kgx(tmp_path / "nodes.jsonl.gz", raw_nodes)
    raw_edges = [{"subject": str(nodes.ids[s]), "predicate": "biolink:has_participant", "object": str(nodes.ids[o])} for s, o in zip(toy["edges"].src, toy["edges"].dst)]
    raw_edges += [{"subject": kept[0], "predicate": "biolink:has_participant", "object": "CHEBI:901"},  # a product the filter dropped
                  {"subject": "SMPDB:900", "predicate": "biolink:has_participant", "object": "CHEBI:901"},
                  {"subject": "UniProtKB:7", "predicate": "biolink:participates_in", "object": kept[0]}]
    write_kgx(tmp_path / "edges.jsonl.gz", raw_edges)
    predicates, row = series_before_filter(tmp_path, nodes, sets)[:2]
    assert row["series"] == "Cardiolipin Biosynthesis CL" and row["raw_pathways"] == 21 and row["kept_pathways"] == 20
    assert row["raw_participants"] == 10 and row["kept_participants"] == 8 and row["raw_median_size"] == 5 and row["kept_median_size"] == 5
    assert predicates["predicates"][0] == {"predicate": "biolink:has_participant", "other_prefix": "CHEBI", "edges": 102}
    assert {"predicate": "biolink:participates_in", "other_prefix": "UniProtKB", "edges": 1} in predicates["predicates"]


# --------------------------------------------------------------------------- activations


def clustered_layer(n=600, channels=12, seed=0):
    """A layer where the first 60 nodes sit at one far point and the rest are spread about the origin."""
    rng = np.random.default_rng(seed)
    values = rng.standard_normal((channels, n)).astype(np.float32)
    values[:, :60] = 6.0 * rng.standard_normal((channels, 1)) + 0.01 * rng.standard_normal((channels, 60))
    return values, np.repeat([0, 1], [60, n - 60])


def test_standardise_and_principal():
    values, _ = clustered_layer()
    z = standardise(values)
    assert np.allclose(z.mean(axis=1), 0, atol=1e-5) and np.allclose(z.std(axis=1), 1, atol=1e-4)
    eigenvalues, eigenvectors = principal(z)
    assert np.all(np.diff(eigenvalues) <= 1e-9) and np.allclose(eigenvectors.T @ eigenvectors, np.eye(12), atol=1e-8)
    assert eigenvalues.sum() == pytest.approx(12, rel=1e-3)
    assert participation_ratio(np.ones(8)) == pytest.approx(8.0) and participation_ratio(np.array([3.0, 0.0])) == pytest.approx(1.0)
    values[3] = 1.0
    with pytest.raises(ValueError, match="never vary"):
        standardise(values)


def test_layer_geometry_shows_a_tight_far_cluster_holding_more_than_its_share():
    values, label = clustered_layer()
    out = layer_geometry(values, label, ["cluster", "rest", "absent"], leading=2)
    assert [f["family"] for f in out["families"]] == ["cluster", "rest"]
    cluster, rest = out["families"]
    assert cluster["node_share"] == pytest.approx(0.1) and cluster["variation_share"] > 0.3 and cluster["leading_share"] > cluster["variation_share"]
    assert cluster["offset"] > 3 and cluster["spread"] < 0.01 and rest["spread"] > 10 * cluster["spread"]
    assert rest["own_directions"] > 8 and out["effective_directions"] < 6 and 0 < out["leading_share_of_layer"] <= 1
    assert cluster["variation_share"] + rest["variation_share"] == pytest.approx(1.0, rel=1e-4)


def test_leading_without_describes_what_is_left(toy):
    nodes = toy["nodes"]
    n = nodes.num_nodes
    rng = np.random.default_rng(0)
    values = rng.standard_normal((6, n)).astype(np.float32)
    genes = toy["parts"]["genes"]
    values[0, genes[:10]] += 8.0  # among the kept nodes, ten genes stand apart
    label, names = families(nodes, toy["sets"], min_size=5)
    twin_count = np.zeros(n)
    twin_count[genes[:10]] = 40
    out = leading_without(values, ~toy["sets"].block, label, names, nodes, twin_count, leading=2, ends=10)
    first = out["leading"][0]
    far = first["high"] if first["high"]["median_twins"] == 40 else first["low"]
    assert far["family"] == "Gene, NCBIGene" and far["share"] >= 0.8 and far["median_twins"] == 40 and far["named_like_lipids"] == 0.0
    assert len(far["examples"]) == 3 and all(e.startswith("GENE") for e in far["examples"])
    assert out["effective_directions"] > 1 and first["share"] > out["leading"][1]["share"]


# --------------------------------------------------------------------------- end to end


def write_toy(tmp_path):
    nodes, edges, _ = toy_block()
    n = nodes.num_nodes
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    rng = np.random.default_rng(0)
    np.save(inputs / "text_embeddings.npy", rng.standard_normal((n, 8)).astype(np.float16))
    np.save(inputs / "node_categories.npy", np.ones((n, 1), dtype=np.uint8))
    split = np.zeros(len(edges), dtype=np.uint8)
    split[rng.choice(len(edges), size=30, replace=False)] = 1
    split[0] = 2
    np.savez(inputs / "edges.npz", src=edges.src.astype(np.int32), dst=edges.dst.astype(np.int32), edge_type=edges.rel.astype(np.int32), split=split)
    (inputs / "nodes.tsv").write_text("index\tid\tprimary_type\tname\n" + "".join(
        f"{i}\t{nodes.ids[i]}\t{nodes.type_names[nodes.primary_type[i]]}\t{nodes.names[i]}\n" for i in range(n)))
    (inputs / "categories.json").write_text(json.dumps(["biolink:NamedThing"]))
    (inputs / "edge_types.json").write_text(json.dumps([{"name": r, "count": 0} for r in RELATIONS]))
    graph = tmp_path / "graph"
    graph.mkdir()
    write_kgx(graph / "edges.jsonl.gz", [{"subject": str(nodes.ids[s]), "object": str(nodes.ids[o]), "primary_knowledge_source": "infores:hmdb" if r < 3 else "infores:intact"}
                                         for s, r, o in zip(edges.src, edges.rel, edges.dst)])
    raw = tmp_path / "raw"
    raw.mkdir()
    write_kgx(raw / "nodes.jsonl.gz", [{"id": str(i), "name": str(name)} for i, name in zip(nodes.ids, nodes.names)])
    write_kgx(raw / "edges.jsonl.gz", [{"subject": str(nodes.ids[s]), "predicate": "biolink:x", "object": str(nodes.ids[o])} for s, o in zip(edges.src, edges.dst)])
    activations = tmp_path / "activations"
    for run, sub in lipids.VARIANTS.values():
        (activations / run / sub).mkdir(parents=True)
        for layer in (1, 2, 3):
            np.save(activations / run / sub / f"layer_{layer}.npy", rng.standard_normal((6, n)).astype(np.float32))
    return inputs, graph, raw, activations


def test_toy_inputs_load_like_real_ones(tmp_path):
    inputs, *_ = write_toy(tmp_path)
    loaded, nodes = load_inputs(inputs), load_node_table(inputs)
    assert load_relation_names(inputs) == RELATIONS and loaded.num_nodes == nodes.num_nodes
    assert len(all_triples(loaded.triples)) == sum(len(t) for t in loaded.triples.values())


def test_main_writes_the_result_page_and_figures(tmp_path, monkeypatch):
    inputs, graph, raw, activations = write_toy(tmp_path)
    monkeypatch.setattr(lipids, "HELD_OUT_MINIMUM", 1)
    output, docs = tmp_path / "lipids.json", tmp_path / "docs"
    arguments = ["--inputs-dir", str(inputs), "--graph-dir", str(graph), "--activations-dir", str(activations), "--raw-graph-dir", str(raw),
                 "--output", str(output), "--docs-dir", str(docs), "--hub-min-edges", str(HUB_MIN), "--chemicals-min-hub-edges", str(CHEMICALS_MIN), "--min-family", "5"]
    main(arguments)
    result = json.loads(output.read_text())
    assert result["sets"]["pathways"] == 20 and result["sets"]["chemicals"] == 15 and result["sets"]["hubs"] == ["HUB0", "HUB1", "HUB2"]
    assert result["family_names"][:2] == [PATHWAYS, CHEMICALS] and len(result["redundancy"]) == len(result["family_names"])
    assert set(result["activations"]) == set(lipids.VARIANTS) and set(result["activations"]["plain, trained"]) == {"1", "2", "3"}
    assert result["before_filter"][1]["raw_pathways"] == 20 and result["collapsed"]["block"]["nodes"] == result["nodes"] - 19
    text = (docs / "lipids.md").read_text()
    assert text == page(result) and "## The short answer" in text and "Cardiolipin Biosynthesis CL(" in text and "HUB0" in text
    assert (docs / "figures" / "lipids-grid.png").stat().st_size > 0 and (docs / "figures" / "lipids-variation.png").stat().st_size > 0
    # a second call reuses the stored result instead of recomputing
    monkeypatch.setattr(lipids, "compute", lambda *a, **k: pytest.fail("recomputed"))
    main(arguments)


def test_page_leaves_out_the_raw_graph_section_when_it_was_not_read(tmp_path, monkeypatch):
    inputs, graph, _, activations = write_toy(tmp_path)
    monkeypatch.setattr(lipids, "HELD_OUT_MINIMUM", 1)
    result = lipids.compute(inputs, graph, activations, hub_min_edges=HUB_MIN, chemicals_min_hub_edges=CHEMICALS_MIN, min_family=5)
    assert result["before_filter"] is None
    assert "unfiltered graph was not read" in page(result)
