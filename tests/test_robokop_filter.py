import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from cleangat.robokop_filter import (
    build_graph,
    edge_exclusion_reason,
    main,
    node_exclusion_reason,
    prune_low_degree,
    read_lines,
    transitively_implied,
)

HUMAN = "NCBITaxon:9606"


def gene(node_id, taxon=HUMAN):
    node = {"id": node_id, "name": node_id, "category": ["biolink:Gene", "biolink:NamedThing"]}
    if taxon is not None:
        node["taxon"] = taxon
    return node


def chem(node_id):
    return {"id": node_id, "name": node_id, "category": ["biolink:SmallMolecule", "biolink:ChemicalEntity"]}


def edge(subject, obj, predicate="biolink:related_to", **extra):
    return {"subject": subject, "predicate": predicate, "object": obj, "agent_type": "manual_agent", **extra}


def write_jsonl_gz(path: Path, records):
    with gzip.open(path, "wt") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def read_jsonl_gz(path: Path):
    with gzip.open(path, "rt") as handle:
        return [json.loads(line) for line in handle]


# --- node rules ---------------------------------------------------------------


def test_human_gene_is_kept():
    assert node_exclusion_reason(gene("NCBIGene:1")) is None


def test_nonhuman_gene_is_excluded():
    assert node_exclusion_reason(gene("NCBIGene:2", taxon="NCBITaxon:10090")) == "nonhuman_gene_protein"


def test_gene_without_taxon_is_excluded():
    assert node_exclusion_reason(gene("HGNC:5541", taxon=None)) == "no_taxon_gene_protein"


def test_protein_without_taxon_is_excluded():
    node = {"id": "PR:000006147", "name": "x", "category": ["biolink:Protein"]}
    assert node_exclusion_reason(node) == "no_taxon_gene_protein"


def test_non_string_taxon_fails():
    with pytest.raises(ValueError, match="Unexpected taxon"):
        node_exclusion_reason(gene("NCBIGene:3", taxon=[HUMAN]))


def test_organism_taxon_is_excluded():
    node = {"id": "NCBITaxon:286", "name": "Pseudomonas", "category": ["biolink:OrganismTaxon"]}
    assert node_exclusion_reason(node) == "organism_taxon"


def test_reactome_pathways_by_species():
    human = {"id": "REACT:R-HSA-1", "name": "Signaling (Homo sapiens)", "category": ["biolink:Pathway"]}
    mouse = {"id": "REACT:R-MMU-1", "name": "Signaling (Mus musculus)", "category": ["biolink:Pathway"]}
    assert node_exclusion_reason(human) is None
    assert node_exclusion_reason(mouse) == "nonhuman_reactome"


def test_nonhuman_animal_disease_is_excluded():
    disease = {"id": "MONDO:1", "name": "d", "category": ["biolink:Disease"]}
    assert node_exclusion_reason(disease) is None
    disease["MONDO_SUPERCLASS_non_human_animal_disease"] = True
    assert node_exclusion_reason(disease) == "nonhuman_animal_disease"


def test_chemical_is_kept():
    assert node_exclusion_reason(chem("CHEBI:1")) is None


# --- edge rules ---------------------------------------------------------------


def test_text_mined_edge_is_excluded():
    assert edge_exclusion_reason(edge("A:1", "B:1", agent_type="text_mining_agent")) == "text_mined"


def bindingdb(affinity):
    return edge(
        "CHEBI:1",
        "NCBIGene:1",
        predicate="biolink:affects",
        primary_knowledge_source="infores:bindingdb",
        affinity=affinity,
    )


def test_low_affinity_bindingdb_is_excluded():
    assert edge_exclusion_reason(bindingdb(6.89)) == "low_affinity_bindingdb"


def test_bindingdb_at_threshold_is_kept():
    assert edge_exclusion_reason(bindingdb(7)) is None


def test_bindingdb_without_affinity_is_kept():
    record = bindingdb(1)
    del record["affinity"]
    assert edge_exclusion_reason(record) is None


def test_low_affinity_from_other_source_is_kept():
    record = bindingdb(5)
    record["primary_knowledge_source"] = "infores:chembl"
    assert edge_exclusion_reason(record) is None


def test_unparseable_affinity_fails():
    with pytest.raises(ValueError):
        edge_exclusion_reason(bindingdb("strong"))


def test_ncit_subclass_is_excluded_but_mixed_is_kept():
    assert edge_exclusion_reason(edge("NCIT:C1", "NCIT:C2", predicate="biolink:subclass_of")) == "ncit_subclass"
    assert edge_exclusion_reason(edge("NCIT:C1", "MONDO:2", predicate="biolink:subclass_of")) is None
    assert edge_exclusion_reason(edge("NCIT:C1", "NCIT:C2", predicate="biolink:related_to")) is None


# --- pruning ------------------------------------------------------------------


def prune(pairs, n_nodes, threshold=2):
    src = np.array([p[0] for p in pairs], dtype=np.int64)
    dst = np.array([p[1] for p in pairs], dtype=np.int64)
    return prune_low_degree(src, dst, n_nodes, threshold)


K4 = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def test_k4_survives():
    alive, rounds = prune(K4, 4)
    assert alive.tolist() == [True] * 4
    assert rounds == 0


def test_pendant_chain_is_peeled_in_rounds():
    # 4 hangs off the K4; 5 hangs off 4; 6 is isolated.
    alive, rounds = prune(K4 + [(3, 4), (4, 5)], 7)
    assert alive.tolist() == [True] * 4 + [False] * 3
    assert rounds == 1


def test_removal_cascades():
    # A triangle: every node has two neighbors, so all go.
    alive, rounds = prune([(0, 1), (1, 2), (2, 0)], 3)
    assert not alive.any()
    assert rounds == 1


def test_cascade_takes_several_rounds():
    # Node 4 joins 0, 1 and 5; node 5 joins 4 and 6; node 6 is a leaf.
    # Round 1 drops 5 and 6, leaving 4 with two neighbors; round 2 drops 4.
    alive, rounds = prune(K4 + [(4, 0), (4, 1), (4, 5), (5, 6)], 7)
    assert alive.tolist() == [True] * 4 + [False] * 3
    assert rounds == 2


def test_parallel_edges_and_self_loops_do_not_count():
    # Node 4 has three edges to node 0 and a self-loop: one distinct neighbor.
    alive, _ = prune(K4 + [(4, 0), (0, 4), (4, 0), (4, 4)], 5)
    assert alive.tolist() == [True] * 4 + [False]


def test_node_with_three_neighbors_survives():
    alive, _ = prune(K4 + [(4, 0), (4, 1), (4, 2)], 5)
    assert alive.all()


# --- subclass reduction -------------------------------------------------------


def implied(pairs):
    src = np.array([p[0] for p in pairs], dtype=np.int64)
    dst = np.array([p[1] for p in pairs], dtype=np.int64)
    mask, stats = transitively_implied(src, dst)
    return mask.tolist(), stats


def test_closure_edge_is_implied():
    mask, _ = implied([(0, 1), (1, 2), (0, 2)])
    assert mask == [False, False, True]


def test_long_path_implies_edge_without_intermediate_shortcuts():
    # 0 -> 1 -> 2 -> 3 -> 4 with only the skip 0 -> 4.
    mask, _ = implied([(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)])
    assert mask == [False] * 4 + [True]


def test_diamond_keeps_both_branches():
    mask, _ = implied([(0, 1), (0, 2), (1, 3), (2, 3), (0, 3)])
    assert mask == [False, False, False, False, True]


def test_full_closure_reduces_to_chain():
    chain = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    mask, _ = implied(chain)
    kept = [pair for pair, drop in zip(chain, mask) if not drop]
    assert kept == [(i, i + 1) for i in range(5)]


def test_sparse_node_ids():
    mask, _ = implied([(100, 5_000_000), (5_000_000, 7), (100, 7)])
    assert mask == [False, False, True]


def test_cycle_edges_are_kept_and_shared_parent_is_not_implied():
    # 0 and 1 are subclasses of each other (like an HP/MP pair); both point to 2.
    mask, stats = implied([(0, 1), (1, 0), (0, 2), (1, 2)])
    assert mask == [False] * 4
    assert stats["components_with_cycles"] == 1
    assert stats["nodes_in_cycles"] == 2


def test_path_through_a_cycle_implies_edge():
    # 0 -> {1 <-> 2} -> 3, plus the skip 0 -> 3.
    mask, _ = implied([(0, 1), (1, 2), (2, 1), (2, 3), (0, 3)])
    assert mask == [False, False, False, False, True]


def test_pure_cycle_and_self_loop_are_kept():
    mask, _ = implied([(0, 1), (1, 0), (2, 2)])
    assert mask == [False, False, False]


def test_no_edges():
    mask, stats = implied([])
    assert mask == []
    assert stats["closure_squarings"] == 0


# --- end to end ---------------------------------------------------------------


@pytest.fixture
def kgx_dir(tmp_path):
    core = ["NCBIGene:1", "NCBIGene:2", "CHEBI:1", "CHEBI:2"]
    nodes = [gene("NCBIGene:1"), gene("NCBIGene:2"), chem("CHEBI:1"), chem("CHEBI:2")]
    nodes += [
        gene("NCBIGene:9", taxon="NCBITaxon:10090"),
        {"id": "NCBITaxon:286", "name": "t", "category": ["biolink:OrganismTaxon"]},
        gene("PR:1", taxon=None),
        chem("CHEBI:3"),  # only reachable through dropped edges
        chem("CHEBI:4"),  # a leaf on a kept edge, pruned
    ]
    edges = [edge(a, b) for i, a in enumerate(core) for b in core[i + 1 :]]
    edges[0]["predicate"] = "biolink:interacts_with"
    edges.append(edge("CHEBI:1", "CHEBI:1"))  # self-loop on a surviving node, kept
    edges += [
        edge("NCBIGene:9", "CHEBI:1"),
        edge("NCBITaxon:286", "CHEBI:1"),
        edge("PR:1", "CHEBI:2"),
        edge("CHEBI:3", "CHEBI:1", agent_type="text_mining_agent"),
        edge("CHEBI:3", "CHEBI:2", agent_type="text_mining_agent"),
        edge("CHEBI:3", "NCBIGene:1", agent_type="text_mining_agent"),
        edge("CHEBI:4", "CHEBI:1"),
        # A subclass chain with its closure edge, which the reduction drops.
        edge("CHEBI:1", "CHEBI:2", predicate="biolink:subclass_of"),
        edge("CHEBI:2", "NCBIGene:1", predicate="biolink:subclass_of"),
        edge("CHEBI:1", "NCBIGene:1", predicate="biolink:subclass_of"),
    ]
    write_jsonl_gz(tmp_path / "nodes.jsonl.gz", nodes)
    write_jsonl_gz(tmp_path / "edges.jsonl.gz", edges)
    (tmp_path / "graph-metadata.json").write_text(json.dumps({"name": "ROBOKOP Baseline", "version": "1.0.5", "extra": 1}))
    return tmp_path


def test_build_graph(kgx_dir, tmp_path):
    out = tmp_path / "out"
    provenance = build_graph(kgx_dir, out)

    node_ids = [n["id"] for n in read_jsonl_gz(out / "nodes.jsonl.gz")]
    assert node_ids == ["NCBIGene:1", "NCBIGene:2", "CHEBI:1", "CHEBI:2"]
    out_edges = read_jsonl_gz(out / "edges.jsonl.gz")
    assert len(out_edges) == 9
    assert {(e["subject"], e["object"]) for e in out_edges} >= {("CHEBI:1", "CHEBI:1")}

    assert provenance["input_graph"] == {"name": "ROBOKOP Baseline", "version": "1.0.5"}
    assert provenance["nodes_excluded_by_rule"] == {
        "nonhuman_gene_protein": 1,
        "organism_taxon": 1,
        "no_taxon_gene_protein": 1,
    }
    assert provenance["no_taxon_gene_protein_by_prefix"] == {"PR": 1}
    assert provenance["edges_dropped_by_rule"] == {
        "edge:text_mined": 3,
        "node:nonhuman_gene_protein": 1,
        "node:organism_taxon": 1,
        "node:no_taxon_gene_protein": 1,
    }
    assert provenance["edges_after_rules"] == 11
    assert provenance["nodes_after_rules"] == 5
    assert provenance["subclass_edges_after_rules"] == 3
    assert provenance["subclass_edges_removed_as_implied"] == 1
    assert ("CHEBI:1", "NCBIGene:1") not in {(e["subject"], e["object"]) for e in out_edges}
    assert provenance["nodes_removed_by_pruning"] == 1
    assert provenance["edges_removed_by_pruning"] == 1
    assert provenance["output_nodes"] == 4
    assert provenance["output_edges"] == 9
    assert provenance["predicate_counts"] == {
        "biolink:related_to": 6,
        "biolink:subclass_of": 2,
        "biolink:interacts_with": 1,
    }
    assert json.loads((out / "provenance.json").read_text()) == provenance


def test_output_lines_are_copied_verbatim(kgx_dir, tmp_path):
    out = tmp_path / "out"
    build_graph(kgx_dir, out)
    with gzip.open(kgx_dir / "edges.jsonl.gz", "rb") as handle:
        source_lines = set(handle)
    with gzip.open(out / "edges.jsonl.gz", "rb") as handle:
        assert set(handle) <= source_lines


def test_unknown_node_in_edge_fails(kgx_dir, tmp_path):
    write_jsonl_gz(kgx_dir / "edges.jsonl.gz", [edge("NCBIGene:1", "MISSING:1")])
    with pytest.raises(ValueError, match="unknown node"):
        build_graph(kgx_dir, tmp_path / "out")


def test_duplicate_node_fails(kgx_dir, tmp_path):
    write_jsonl_gz(kgx_dir / "nodes.jsonl.gz", [chem("CHEBI:1"), chem("CHEBI:1")])
    with pytest.raises(ValueError, match="Duplicate node"):
        build_graph(kgx_dir, tmp_path / "out")


def test_existing_output_dir_fails(kgx_dir, tmp_path):
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        build_graph(kgx_dir, tmp_path / "out")


def test_corrupt_gzip_fails(tmp_path):
    bad = tmp_path / "bad.jsonl.gz"
    bad.write_bytes(b"not gzip")
    with pytest.raises(RuntimeError, match="gzip exited"):
        list(read_lines(bad))


def test_read_lines_plain_file(tmp_path):
    plain = tmp_path / "x.jsonl"
    plain.write_bytes(b'{"a": 1}\n{"a": 2}')
    assert list(read_lines(plain)) == [b'{"a": 1}\n', b'{"a": 2}']


def test_cli(kgx_dir, tmp_path, capsys):
    main(["--input-dir", str(kgx_dir), "--output-dir", str(tmp_path / "out")])
    assert "Wrote 4 nodes and 9 edges" in capsys.readouterr().out
