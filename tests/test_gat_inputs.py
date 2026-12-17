import gzip
import json

import numpy as np
import pytest

from cleangat.gat_inputs import (
    build_inputs,
    edge_type_name,
    load_biolink_classes,
    main,
    node_text,
    primary_type,
    split_by_pair,
)

BIOLINK_YAML = """
version: 4.4.6
classes:
  named thing: {}
  biological entity: {is_a: named thing}
  chemical entity: {is_a: named thing}
  molecular entity: {is_a: chemical entity}
  small molecule: {is_a: molecular entity}
  gene: {is_a: biological entity}
  polypeptide: {is_a: biological entity}
  protein: {is_a: polypeptide}
  disease or phenotypic feature: {is_a: biological entity}
  disease: {is_a: disease or phenotypic feature}
  phenotypic feature: {is_a: disease or phenotypic feature}
  gene product mixin: {mixin: true}
  ontology class: {mixin: true}
"""


def write_jsonl_gz(path, records):
    with gzip.open(path, "wt") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def test_edge_type_name_with_and_without_qualifiers():
    assert edge_type_name({"predicate": "biolink:treats"}) == "treats"
    edge = {
        "predicate": "biolink:affects",
        "object_aspect_qualifier": "activity",
        "object_direction_qualifier": "decreased",
    }
    assert edge_type_name(edge) == "affects:activity:decreased"
    assert edge_type_name({"predicate": "biolink:affects", "object_aspect_qualifier": "abundance"}) == "affects:abundance"


def test_node_text():
    assert node_text({"id": "X:1", "name": "aspirin"}) == "aspirin"
    assert node_text({"id": "X:1", "name": "aspirin", "description": " An NSAID. "}) == "aspirin. An NSAID."
    assert node_text({"id": "X:1"}) == "X:1"


@pytest.fixture
def biolink_model(tmp_path):
    path = tmp_path / "biolink-model.yaml"
    path.write_text(BIOLINK_YAML)
    return path


@pytest.fixture
def classes(biolink_model):
    return load_biolink_classes(biolink_model)[0]


def test_load_biolink_classes(biolink_model):
    classes, version = load_biolink_classes(biolink_model)
    assert version == "4.4.6"
    assert classes["biolink:SmallMolecule"] == ("biolink:MolecularEntity", False)
    assert classes["biolink:NamedThing"] == (None, False)
    assert classes["biolink:GeneProductMixin"] == (None, True)


def test_primary_type_is_deepest_class(classes):
    # SmallMolecule and MolecularEntity always co-occur, so only depth can separate them.
    categories = ["biolink:NamedThing", "biolink:MolecularEntity", "biolink:SmallMolecule", "biolink:OntologyClass"]
    assert primary_type(categories, classes) == ("biolink:SmallMolecule", False)


def test_mixins_are_never_primary(classes):
    assert primary_type(["biolink:Protein", "biolink:GeneProductMixin"], classes) == ("biolink:Protein", False)


def test_gene_wins_over_merged_protein(classes):
    categories = ["biolink:Gene", "biolink:Protein", "biolink:Polypeptide", "biolink:GeneProductMixin"]
    assert primary_type(categories, classes) == ("biolink:Gene", False)


def test_tie_is_broken_by_name_and_reported(classes):
    categories = ["biolink:PhenotypicFeature", "biolink:Disease"]
    assert primary_type(categories, classes) == ("biolink:Disease", True)


def test_unknown_category_fails(classes):
    with pytest.raises(ValueError, match="not in the biolink model"):
        primary_type(["biolink:Spaceship"], classes)


def test_only_mixins_fails(classes):
    with pytest.raises(ValueError, match="Only mixin"):
        primary_type(["biolink:OntologyClass"], classes)


def test_split_keeps_node_pairs_together():
    rng = np.random.default_rng(1)
    src = rng.integers(0, 50, 5000)
    dst = rng.integers(0, 50, 5000)
    split = split_by_pair(src, dst, 50, (0.1, 0.1), seed=3)
    by_pair = {}
    for s, d, part in zip(src, dst, split):
        assert by_pair.setdefault((min(s, d), max(s, d)), part) == part
    pairs = np.unique(np.minimum(src, dst) * 50 + np.maximum(src, dst))
    assert np.isclose((np.array(list(by_pair.values())) == 1).sum(), round(0.1 * len(pairs)))


def test_split_is_reproducible():
    src, dst = np.arange(100), np.arange(1, 101)
    first = split_by_pair(src, dst, 101, (0.2, 0.2), seed=7)
    assert (first == split_by_pair(src, dst, 101, (0.2, 0.2), seed=7)).all()
    assert not (first == split_by_pair(src, dst, 101, (0.2, 0.2), seed=8)).all()


@pytest.fixture
def graph_dir(tmp_path, biolink_model):
    nodes = [
        {"id": "CHEBI:1", "name": "aspirin", "category": ["biolink:NamedThing", "biolink:SmallMolecule"], "description": "An NSAID"},
        {"id": "NCBIGene:1", "name": "PTGS1\tgene", "category": ["biolink:NamedThing", "biolink:Gene"]},
        {"id": "MONDO:1", "name": "pain", "category": ["biolink:NamedThing", "biolink:Disease"]},
    ]
    edges = [
        {"subject": "CHEBI:1", "predicate": "biolink:affects", "object": "NCBIGene:1",
         "object_aspect_qualifier": "activity", "object_direction_qualifier": "decreased"},
        # Same triple from a second source collapses.
        {"subject": "CHEBI:1", "predicate": "biolink:affects", "object": "NCBIGene:1",
         "object_aspect_qualifier": "activity", "object_direction_qualifier": "decreased", "primary_knowledge_source": "x"},
        {"subject": "CHEBI:1", "predicate": "biolink:treats", "object": "MONDO:1"},
        {"subject": "NCBIGene:1", "predicate": "biolink:related_to", "object": "MONDO:1"},
    ]
    write_jsonl_gz(tmp_path / "nodes.jsonl.gz", nodes)
    write_jsonl_gz(tmp_path / "edges.jsonl.gz", edges)
    (tmp_path / "provenance.json").write_text(json.dumps({"input_graph": {"version": "1.0.5"}}))
    return tmp_path


def test_build_inputs(graph_dir, tmp_path):
    out = tmp_path / "out"
    provenance = build_inputs(graph_dir, out, graph_dir / "biolink-model.yaml", 0.0, 0.0, seed=0)

    lines = (out / "nodes.tsv").read_text().splitlines()
    assert lines[0] == "index\tid\tprimary_type\tname"
    assert lines[2] == "1\tNCBIGene:1\tGene\tPTGS1 gene"
    texts = [json.loads(line)["text"] for line in (out / "node_text.jsonl").read_text().splitlines()]
    assert texts == ["aspirin. An NSAID", "PTGS1\tgene", "pain"]

    categories = json.loads((out / "categories.json").read_text())
    multi_hot = np.load(out / "node_categories.npy")
    assert multi_hot.shape == (3, len(categories))
    assert multi_hot[:, categories.index("biolink:NamedThing")].tolist() == [1, 1, 1]

    edges = np.load(out / "edges.npz")
    types = [t["name"] for t in json.loads((out / "edge_types.json").read_text())]
    triples = {(int(s), types[t], int(d)) for s, t, d in zip(edges["src"], edges["edge_type"], edges["dst"])}
    assert triples == {(0, "affects:activity:decreased", 1), (0, "treats", 2), (1, "related_to", 2)}
    assert edges["split"].tolist() == [0, 0, 0]

    assert provenance["edge_records"] == 4
    assert provenance["edges"] == 3
    assert provenance["split_edges"] == {"train": 3, "valid": 0, "test": 0}
    assert provenance["graph_provenance"] == {"version": "1.0.5"}
    assert provenance["primary_type_counts"] == {"SmallMolecule": 1, "Gene": 1, "Disease": 1}
    assert provenance["primary_type_ties"] == {}
    assert provenance["biolink_model_version"] == "4.4.6"


def test_unknown_node_fails(graph_dir, tmp_path):
    write_jsonl_gz(graph_dir / "edges.jsonl.gz", [{"subject": "CHEBI:1", "predicate": "biolink:treats", "object": "X:9"}])
    with pytest.raises(ValueError, match="unknown node"):
        build_inputs(graph_dir, tmp_path / "out", graph_dir / "biolink-model.yaml", 0.05, 0.05, seed=0)


def test_node_without_category_fails(graph_dir, tmp_path):
    write_jsonl_gz(graph_dir / "nodes.jsonl.gz", [{"id": "X:1", "name": "x", "category": []}])
    with pytest.raises(ValueError, match="no category"):
        build_inputs(graph_dir, tmp_path / "out", graph_dir / "biolink-model.yaml", 0.05, 0.05, seed=0)


def test_duplicate_node_fails(graph_dir, tmp_path):
    node = {"id": "X:1", "name": "x", "category": ["biolink:NamedThing"]}
    write_jsonl_gz(graph_dir / "nodes.jsonl.gz", [node, node])
    with pytest.raises(ValueError, match="Duplicate"):
        build_inputs(graph_dir, tmp_path / "out", graph_dir / "biolink-model.yaml", 0.05, 0.05, seed=0)


def test_cli(graph_dir, tmp_path, capsys):
    main([
        "--graph-dir", str(graph_dir),
        "--output-dir", str(tmp_path / "out"),
        "--biolink-model", str(graph_dir / "biolink-model.yaml"),
    ])
    assert '"edges": 3' in capsys.readouterr().out
