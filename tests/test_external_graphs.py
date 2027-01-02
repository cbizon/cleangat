import gzip
import json
import pickle

import numpy as np
import pytest

from cleangat.external_graphs import (
    FEATURE_DIM,
    ROW_LENGTH,
    SOURCES,
    RawGraph,
    file_digests,
    main,
    random_vectors,
    read_fb15k237,
    read_hetionet,
    read_ogb_split,
    read_ogbl_biokg,
    read_optimuskg,
    read_primekg,
    unique_edges,
    write_inputs,
)
from cleangat.features import load_node_table, load_relation_names
from cleangat.graph_data import load_inputs


@pytest.fixture
def hetionet_dir(tmp_path):
    directory = tmp_path / "hetionet"
    directory.mkdir()
    (directory / "hetionet-v1.0-nodes.tsv").write_text(
        "id\tname\tkind\nGene::1\tA1BG\tGene\nGene::2\tA2M\tGene\nDisease::DOID:1\tasthma\tDisease\nCompound::DB1\taspirin\tCompound\n"
    )
    (directory / "metaedges.tsv").write_text(
        "metaedge\tabbreviation\tedges\nGene - interacts - Gene\tGiG\t1\nCompound - treats - Disease\tCtD\t1\nDisease - associates - Gene\tDaG\t2\n"
    )
    with gzip.open(directory / "hetionet-v1.0-edges.sif.gz", "wt") as handle:
        handle.write("source\tmetaedge\ttarget\nGene::1\tGiG\tGene::2\nCompound::DB1\tCtD\tDisease::DOID:1\nDisease::DOID:1\tDaG\tGene::1\nDisease::DOID:1\tDaG\tGene::2\n")
    return directory


PRIMEKG_HEADER = "relation,display_relation,x_index,x_id,x_type,x_name,x_source,y_index,y_id,y_type,y_name,y_source\n"


@pytest.fixture
def primekg_dir(tmp_path):
    directory = tmp_path / "primekg"
    directory.mkdir()
    rows = [
        # each edge twice, once per direction; node indices are not contiguous
        'protein_protein,ppi,0,9796,gene/protein,PHYHIP,NCBI,7,56992,gene/protein,KIF15,NCBI',
        'protein_protein,ppi,7,56992,gene/protein,KIF15,NCBI,0,9796,gene/protein,PHYHIP,NCBI',
        'indication,indication,20,DB1,drug,"aspirin, plain",DrugBank,30,5044,disease,pain,MONDO',
        'indication,indication,30,5044,disease,pain,MONDO,20,DB1,drug,"aspirin, plain",DrugBank',
        'disease_protein,associated with,30,5044,disease,pain,MONDO,7,56992,gene/protein,KIF15,NCBI',
        'disease_protein,associated with,7,56992,gene/protein,KIF15,NCBI,30,5044,disease,pain,MONDO',
    ]
    (directory / "kg.csv").write_text(PRIMEKG_HEADER + "\n".join(rows) + "\n")
    return directory


@pytest.fixture
def fb_dir(tmp_path):
    directory = tmp_path / "fb"
    directory.mkdir()
    (directory / "train.txt").write_text("/m/a\t/people/born\t/m/b\n/m/b\t/location/contains\t/m/c\n/m/a\t/people/lives\t/m/c\n")
    (directory / "valid.txt").write_text("/m/c\t/people/born\t/m/b\n")
    (directory / "test.txt").write_text("/m/a\t/location/contains\t/m/c\n")
    (directory / "entity2text.txt").write_text("/m/a\tAda\n/m/b\tBath\n")
    return directory


def test_read_hetionet(hetionet_dir):
    graph = read_hetionet(hetionet_dir)
    assert graph.node_ids == ["Gene::1", "Gene::2", "Disease::DOID:1", "Compound::DB1"]
    assert graph.node_types == ["Gene", "Gene", "Disease", "Compound"]
    assert graph.relation_names == ["GiG (Gene - interacts - Gene)", "CtD (Compound - treats - Disease)", "DaG (Disease - associates - Gene)"]
    assert list(zip(graph.src.tolist(), graph.rel.tolist(), graph.dst.tolist())) == [(0, 0, 1), (3, 1, 2), (2, 2, 0), (2, 2, 1)]
    assert graph.split is None


def test_read_hetionet_rejects_duplicate_nodes(hetionet_dir):
    with open(hetionet_dir / "hetionet-v1.0-nodes.tsv", "a") as handle:
        handle.write("Gene::1\tagain\tGene\n")
    with pytest.raises(ValueError, match="Duplicate"):
        read_hetionet(hetionet_dir)


def test_read_primekg_folds_the_two_directions(primekg_dir):
    graph = read_primekg(primekg_dir)
    assert graph.node_ids == ["NCBI:9796", "NCBI:56992", "DrugBank:DB1", "MONDO:5044"]
    assert graph.node_names[2] == "aspirin, plain"
    assert graph.node_types == ["gene/protein", "gene/protein", "drug", "disease"]
    assert graph.notes["edge_rows"] == 6
    src, rel, dst, split = unique_edges(graph)
    assert split is None
    edges = {(graph.node_names[s], graph.relation_names[r], graph.node_names[o]) for s, r, o in zip(src, rel, dst)}
    # one edge per pair of rows; "disease" sorts before "drug" and before "gene/protein", so those relations point from the disease
    assert edges == {("PHYHIP", "protein_protein", "KIF15"), ("pain", "indication", "aspirin, plain"), ("pain", "disease_protein", "KIF15")}


def write_gz(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as handle:
        handle.write(text)


@pytest.fixture
def biokg_dir(tmp_path):
    directory = tmp_path / "ogb"
    raw, mapping = directory / "biokg" / "raw", directory / "biokg" / "mapping"
    write_gz(raw / "num-node-dict.csv.gz", "drug,protein\n2,3\n")
    write_gz(raw / "triplet-type-list.csv.gz", "drug,drug-protein,protein\nprotein,protein-protein_reaction,protein\n")
    write_gz(mapping / "drug_entidx2name.csv.gz", "ent idx,ent name\n0,CID1\n1,CID2\n")
    write_gz(mapping / "protein_entidx2name.csv.gz", "ent idx,ent name\n0,10\n1,20\n2,30\n")
    write_gz(raw / "relations" / "drug___drug-protein___protein" / "edge.csv.gz", "0,2\n1,0\n")
    write_gz(raw / "relations" / "protein___protein-protein_reaction___protein" / "edge.csv.gz", "0,1\n")
    write_gz(mapping / "relidx2relname.csv.gz", "rel idx,rel name\n0,drug-protein\n1,protein-protein_reaction\n")
    for name in ("valid", "test"):
        write_ogb_split(directory, name, [])
    return directory


def write_ogb_split(directory, name, rows):
    """Hidden edges (head type, head, relation, tail type, tail), in the four pickles of PyTorch's old file format."""
    path = directory / "biokg" / "split" / "random" / f"{name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    column = lambda i: [row[i] for row in rows]
    contents = {"head_type": column(0), "head": np.array(column(1), dtype=np.int64), "relation": np.array(column(2), dtype=np.int64),
                "tail_type": column(3), "tail": np.array(column(4), dtype=np.int64)}
    with open(path, "wb") as handle:
        for part in (119547037146038801333356, 1001, {"little_endian": True}, contents):
            pickle.dump(part, handle, protocol=2)


def test_read_ogbl_biokg_lays_node_types_end_to_end(biokg_dir):
    graph = read_ogbl_biokg(biokg_dir)
    assert graph.node_ids == ["drug:CID1", "drug:CID2", "protein:10", "protein:20", "protein:30"]
    assert graph.node_types == ["drug", "drug", "protein", "protein", "protein"] and graph.node_names[2] == "10"
    assert graph.relation_names == ["drug-protein", "protein-protein_reaction"]
    # drug 0 -> protein 2 is node 0 -> node 4; protein 0 -> protein 1 is node 2 -> node 3
    assert list(zip(graph.src.tolist(), graph.rel.tolist(), graph.dst.tolist())) == [(0, 0, 4), (1, 0, 2), (2, 1, 3)]
    assert graph.split is None and graph.notes["edge_rows"] == 3


def test_read_ogbl_biokg_rejects_bad_numbering_and_endpoints(biokg_dir):
    write_gz(biokg_dir / "biokg" / "raw" / "relations" / "drug___drug-protein___protein" / "edge.csv.gz", "0,3\n")
    with pytest.raises(ValueError, match="beyond its node type"):
        read_ogbl_biokg(biokg_dir)
    write_gz(biokg_dir / "biokg" / "mapping" / "drug_entidx2name.csv.gz", "ent idx,ent name\n0,CID1\n2,CID2\n")
    with pytest.raises(ValueError, match="does not number"):
        read_ogbl_biokg(biokg_dir)


def test_read_ogbl_biokg_adds_the_edges_its_own_split_hides(biokg_dir):
    write_gz(biokg_dir / "biokg" / "raw" / "relations" / "protein___protein-protein_reaction___protein" / "edge.csv.gz", "0,1\n1,0\n")
    write_ogb_split(biokg_dir, "valid", [("drug", 0, 0, "protein", 1), ("protein", 2, 1, "protein", 0)])
    write_ogb_split(biokg_dir, "test", [("protein", 1, 1, "protein", 2)])
    graph = read_ogbl_biokg(biokg_dir)
    edges = set(zip(graph.src.tolist(), graph.rel.tolist(), graph.dst.tolist()))
    # the drug edge comes back as it is; an edge of the relation listed both ways comes back both ways
    assert edges == {(0, 0, 4), (1, 0, 2), (2, 1, 3), (3, 1, 2), (0, 0, 3), (4, 1, 2), (2, 1, 4), (3, 1, 4), (4, 1, 3)}
    assert graph.split is None and graph.notes["edge_rows"] == 9 and graph.notes["raw_rows"] == 4
    assert graph.notes["valid_split_rows"] == 2 and graph.notes["test_split_rows"] == 1


def test_read_ogbl_biokg_rejects_a_split_that_does_not_fit_the_raw_files(biokg_dir):
    write_ogb_split(biokg_dir, "valid", [("drug", 0, 0, "protein", 2)])
    with pytest.raises(ValueError, match="already hold"):
        read_ogbl_biokg(biokg_dir)
    write_ogb_split(biokg_dir, "valid", [("protein", 0, 0, "protein", 1)])
    with pytest.raises(ValueError, match="another head type"):
        read_ogbl_biokg(biokg_dir)


def test_read_ogb_split_refuses_anything_but_arrays(tmp_path):
    with open(tmp_path / "bad.pt", "wb") as handle:
        for part in (1, 2, {}, print):
            pickle.dump(part, handle, protocol=2)
    with pytest.raises(pickle.UnpicklingError, match="Refusing"):
        read_ogb_split(tmp_path / "bad.pt")


@pytest.fixture
def optimuskg_dir(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    directory = tmp_path / "optimuskg"
    directory.mkdir()
    pq.write_table(pa.table({
        "id": ["NCBI:1", "NCBI:2", "MONDO:5", "CHEMBL:9"],
        "label": ["gene", "gene", "disease", "drug"],
        "properties": [json.dumps({"name": "A1BG", "x": 1}), json.dumps({"name": "A2M"}), json.dumps({"name": "pain"}), None],
    }), directory / "nodes.parquet")
    pq.write_table(pa.table({
        # an undirected pair listed both ways, an undirected edge listed once against the type order, and two directed edges
        "from": ["NCBI:1", "NCBI:2", "NCBI:2", "CHEMBL:9", "NCBI:1"],
        "to": ["NCBI:2", "NCBI:1", "MONDO:5", "MONDO:5", "MONDO:5"],
        "label": ["gene_gene", "gene_gene", "disease_gene", "drug_disease", "gene_disease"],
        "relation": ["interacts_with", "interacts_with", "associated_with", "treats", "causes"],
        "undirected": [True, True, True, False, False],
        "properties": ["{}"] * 5,
    }), directory / "edges.parquet")
    return directory


def test_read_optimuskg_folds_undirected_edges_and_keeps_directed_ones(optimuskg_dir):
    graph = read_optimuskg(optimuskg_dir)
    assert graph.node_ids == ["NCBI:1", "NCBI:2", "MONDO:5", "CHEMBL:9"] and graph.node_names == ["A1BG", "A2M", "pain", ""]
    assert graph.node_types == ["gene", "gene", "disease", "drug"]
    assert graph.notes["edge_rows"] == 5 and graph.notes["undirected_rows"] == 3 and graph.notes["edge_labels"] == 4
    src, rel, dst, _ = unique_edges(graph)
    edges = {(graph.node_ids[s], graph.relation_names[r], graph.node_ids[o]) for s, r, o in zip(src, rel, dst)}
    assert edges == {
        ("NCBI:1", "interacts_with", "NCBI:2"),  # one edge for the pair listed both ways
        ("MONDO:5", "associated_with", "NCBI:2"),  # undirected: turned to point from the disease, which sorts first
        ("CHEMBL:9", "treats", "MONDO:5"),  # directed: left as it is, although the disease sorts first
        ("NCBI:1", "causes", "MONDO:5"),
    }


def test_read_optimuskg_rejects_unknown_endpoints_and_duplicate_nodes(optimuskg_dir):
    import pyarrow as pa
    import pyarrow.parquet as pq

    edges = pq.read_table(optimuskg_dir / "edges.parquet").to_pydict()
    edges["to"][0] = "NCBI:404"
    pq.write_table(pa.table(edges), optimuskg_dir / "edges.parquet")
    with pytest.raises(ValueError, match="not in the node table"):
        read_optimuskg(optimuskg_dir)
    pq.write_table(pa.table({"id": ["a", "a"], "label": ["gene", "gene"], "properties": [None, None]}), optimuskg_dir / "nodes.parquet")
    with pytest.raises(ValueError, match="Duplicate"):
        read_optimuskg(optimuskg_dir)


def test_read_fb15k237(fb_dir):
    graph = read_fb15k237(fb_dir)
    assert graph.node_ids == ["/m/a", "/m/b", "/m/c"]
    assert graph.node_names == ["Ada", "Bath", ""]
    assert graph.notes["entities_without_a_name"] == 1
    assert graph.relation_names == ["/location/contains", "/people/born", "/people/lives"]
    assert graph.split.tolist() == [0, 0, 0, 1, 2]
    assert (graph.src[3], graph.rel[3], graph.dst[3]) == (2, 1, 1)


def test_unique_edges_rejects_a_triple_in_two_splits():
    graph = RawGraph(["a", "b"], ["a", "b"], ["T", "T"], np.array([0, 0]), np.array([0, 0]), np.array([1, 1]), ["r"], split=np.array([0, 1], dtype=np.uint8))
    with pytest.raises(ValueError, match="more than one split"):
        unique_edges(graph)


def test_unique_edges_drops_repeats_and_keeps_the_published_split():
    graph = RawGraph(["a", "b", "c"], ["a", "b", "c"], ["T"] * 3, np.array([1, 0, 0, 1]), np.array([0, 1, 0, 0]), np.array([2, 1, 1, 2]), ["r", "q"],
                     split=np.array([2, 0, 1, 2], dtype=np.uint8))
    src, rel, dst, split = unique_edges(graph)
    assert list(zip(src.tolist(), rel.tolist(), dst.tolist(), split.tolist())) == [(0, 0, 1, 1), (0, 1, 1, 0), (1, 0, 2, 2)]


def test_random_vectors_are_fixed_and_of_one_length():
    a = random_vectors(50, seed=3, chunk=16)
    assert a.shape == (50, FEATURE_DIM) and a.dtype == np.float16
    assert np.allclose(np.linalg.norm(a.astype(np.float32), axis=1), ROW_LENGTH, rtol=1e-3)
    assert np.array_equal(a, random_vectors(50, seed=3, chunk=16))
    assert not np.array_equal(a, random_vectors(50, seed=4, chunk=16))
    assert abs(float(a[0].astype(np.float32) @ a[1].astype(np.float32))) < 0.2 * ROW_LENGTH**2


def synthetic_graph(num_nodes=60, num_edges=900, seed=0):
    rng = np.random.default_rng(seed)
    types = ["Gene" if i % 3 else "Disease" for i in range(num_nodes)]
    return RawGraph([f"N:{i}" for i in range(num_nodes)], [f"node\t{i}" for i in range(num_nodes)], types,
                    rng.integers(0, num_nodes, num_edges), rng.integers(0, 3, num_edges), rng.integers(0, num_nodes, num_edges), ["r0", "r1", "r2"])


def test_write_inputs_splits_by_pair_and_loads(tmp_path):
    graph = synthetic_graph()
    provenance = write_inputs(graph, tmp_path / "out", SOURCES["hetionet"])
    inputs = load_inputs(tmp_path / "out")
    assert inputs.num_nodes == 60 and inputs.num_relations == 3
    assert inputs.categories.shape == (60, 2) and (inputs.categories.sum(axis=1) == 1).all()
    assert json.loads((tmp_path / "out" / "categories.json").read_text()) == ["Disease", "Gene"]
    assert inputs.categories[0].tolist() == [1, 0] and inputs.categories[1].tolist() == [0, 1]
    total = sum(len(t) for t in inputs.triples.values())
    assert total == provenance["edges"] == len(unique_edges(graph)[0])
    assert provenance["split_edges"]["valid"] > 0 and provenance["split_edges"]["test"] > 0
    assert provenance["split"]["unit"] == "unordered node pair"
    # all edges between two nodes are in one split
    pair_split = {}
    for split_id, triples in enumerate(inputs.triples.values()):
        for s, o in zip(triples.src.tolist(), triples.dst.tolist()):
            assert pair_split.setdefault((min(s, o), max(s, o)), split_id) == split_id
    assert provenance["source"]["version"] == "v1.0" and "files" not in provenance["source"]
    assert provenance["node_features"]["kind"] == "fixed random vectors"
    nodes = load_node_table(tmp_path / "out")
    assert nodes.names[5] == "node 5"  # the tab in the name is gone
    assert load_relation_names(tmp_path / "out") == ["r0", "r1", "r2"]
    counts = [entry["count"] for entry in json.loads((tmp_path / "out" / "edge_types.json").read_text())]
    assert sum(counts) == total


def test_write_inputs_keeps_a_published_split(fb_dir, tmp_path):
    provenance = write_inputs(read_fb15k237(fb_dir), tmp_path / "out", SOURCES["fb15k237"])
    assert provenance["split"] == {"unit": "as published"}
    assert provenance["split_edges"] == {"train": 3, "valid": 1, "test": 1}
    inputs = load_inputs(tmp_path / "out")
    assert inputs.categories.shape == (3, 1) and inputs.categories.all()
    assert (inputs.triples["valid"].src.tolist(), inputs.triples["valid"].rel.tolist(), inputs.triples["valid"].dst.tolist()) == ([2], [1], [1])


def test_write_inputs_refuses_a_relation_with_no_training_edge(tmp_path):
    graph = RawGraph(["a", "b", "c"], ["a", "b", "c"], ["T"] * 3, np.array([0, 1]), np.array([0, 1]), np.array([1, 2]), ["r", "q"],
                     split=np.array([0, 1], dtype=np.uint8))
    with pytest.raises(ValueError, match="no training edge"):
        write_inputs(graph, tmp_path / "out", SOURCES["fb15k237"])


def test_write_inputs_refuses_an_unused_relation(tmp_path):
    graph = RawGraph(["a", "b"], ["a", "b"], ["T"] * 2, np.array([0]), np.array([0]), np.array([1]), ["r", "never"])
    with pytest.raises(ValueError, match="no edges"):
        write_inputs(graph, tmp_path / "out", SOURCES["fb15k237"])


def test_write_inputs_will_not_overwrite(tmp_path):
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        write_inputs(synthetic_graph(), tmp_path / "out", SOURCES["hetionet"])


def test_file_digests(tmp_path):
    (tmp_path / "a.txt").write_text("abc")
    assert file_digests(tmp_path, ["a.txt"]) == {"a.txt": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}


def test_main_writes_inputs_with_digests(fb_dir, tmp_path, capsys):
    main(["fb15k237", "--source-dir", str(fb_dir), "--output-dir", str(tmp_path / "out")])
    provenance = json.loads((tmp_path / "out" / "provenance.json").read_text())
    assert set(provenance["source_sha256"]) == {"train.txt", "valid.txt", "test.txt", "entity2text.txt"}
    assert provenance["nodes"] == 3
    assert json.loads(capsys.readouterr().out)["edges"] == 5


def test_every_source_records_version_and_licence():
    for source in SOURCES.values():
        assert source["version"] and source["licence"] and source["citation"] and source["files"]
