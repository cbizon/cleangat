import json

import numpy as np
import pytest

from cleangat import merge
from cleangat.features import load_node_table
from cleangat.graph_data import Triples, load_inputs

# a and b both act on g and are both acted on by c, so they are copies. d has a's edge to g but not the one from c.
# e has a's edges but another category. f is pointed at by g, the other way round. h has a's edge by another relation.
NAMES = ["a", "b", "g", "c", "d", "e", "f", "h"]
A, B, G, C, D, E, F, H = range(8)
EDGES = Triples(np.array([A, B, C, C, D, E, C, G, H]), np.array([0, 0, 1, 1, 0, 0, 1, 0, 1]), np.array([G, G, A, B, G, G, E, F, G]))
CATEGORIES = np.array([[1, 0], [1, 0], [0, 1], [1, 0], [1, 0], [1, 1], [1, 0], [1, 0]], dtype=np.uint8)
MERGED = [0, 0, 1, 2, 3, 4, 5, 6]  # only a and b


def test_merge_classes_joins_only_nodes_with_the_same_edges_and_categories():
    assert merge.merge_classes(EDGES, CATEGORIES, 2).tolist() == MERGED
    same_categories = CATEGORIES.copy()
    same_categories[E] = [1, 0]
    assert merge.merge_classes(EDGES, same_categories, 2).tolist() == [0, 0, 1, 2, 3, 0, 4, 5]  # now e joins a and b


def test_merging_the_merged_graph_changes_nothing():
    spokes = np.arange(40)
    edges = Triples(np.concatenate([spokes, spokes[:10]]), np.concatenate([spokes % 2, np.zeros(10, dtype=np.int64)]),
                    np.concatenate([40 + spokes % 6, np.full(10, 45)]))  # 40 nodes pointing at 6 hubs: many copies
    categories = np.ones((46, 1), dtype=np.uint8)
    classes = merge.merge_classes(edges, categories, 2)
    count = int(classes.max()) + 1
    assert 6 < count < 30
    again = merge.merge_classes(merge.merged_edges(edges, classes, 2), np.ones((count, 1), dtype=np.uint8), 2)
    assert again.tolist() == list(range(count))


def test_a_graph_without_copies_comes_back_unchanged():
    edges = Triples(np.array([0, 1, 2]), np.array([0, 0, 0]), np.array([1, 2, 0]))
    assert merge.merge_classes(edges, np.ones((3, 1), dtype=np.uint8), 1).tolist() == [0, 1, 2]


def test_nodes_without_edges_are_never_merged():
    edges = Triples(np.array([0]), np.array([0]), np.array([1]))
    assert merge.merge_classes(edges, np.ones((4, 1), dtype=np.uint8), 1).tolist() == [0, 1, 2, 3]


def test_merged_edges_keep_each_distinct_edge_once():
    edges = merge.merged_edges(EDGES, np.array(MERGED), 2)
    assert sorted(zip(edges.src.tolist(), edges.rel.tolist(), edges.dst.tolist())) == [
        (0, 0, 1), (1, 0, 5), (2, 1, 0), (2, 1, 4), (3, 0, 1), (4, 0, 1), (6, 1, 1)]


def test_mean_over_members_averages_rows():
    values = np.array([[1.0, 0.0], [3.0, 2.0], [5.0, 5.0]], dtype=np.float16)
    out = merge.mean_over_members(values, np.array([0, 0, 1]))
    assert out.dtype == np.float32 and out.tolist() == [[2.0, 1.0], [5.0, 5.0]]


def test_in_first_seen_order_numbers_groups_by_their_first_row():
    assert merge.in_first_seen_order(np.array([[5, 1], [2, 2], [5, 1], [0, 9]])).tolist() == [0, 1, 0, 2]


@pytest.fixture()
def inputs_dir(tmp_path):
    folder = tmp_path / "inputs"
    folder.mkdir()
    types = ["Drug", "Drug", "Gene", "Drug", "Drug", "Drug", "Drug", "Drug"]
    (folder / "nodes.tsv").write_text("index\tid\tprimary_type\tname\n" + "".join(f"{i}\tX:{n}\t{t}\tname of {n}\n" for i, (n, t) in enumerate(zip(NAMES, types))))
    (folder / "node_text.jsonl").write_text("".join(json.dumps({"id": f"X:{n}", "text": f"text of {n}"}) + "\n" for n in NAMES))
    np.save(folder / "node_categories.npy", CATEGORIES)
    (folder / "categories.json").write_text(json.dumps(["biolink:Drug", "biolink:Gene"]))
    np.savez(folder / "edges.npz", src=EDGES.src.astype(np.int32), dst=EDGES.dst.astype(np.int32), edge_type=EDGES.rel.astype(np.int32),
             split=np.zeros(len(EDGES), dtype=np.uint8))
    (folder / "edge_types.json").write_text(json.dumps([{"name": "treats", "count": 5}, {"name": "causes", "count": 4}]))
    np.save(folder / "text_embeddings.npy", (np.arange(8, dtype=np.float16)[:, None] * np.ones((1, 3), dtype=np.float16)))
    (folder / "text_embeddings.json").write_text(json.dumps({"model": "m", "shape": [8, 3]}))
    (folder / "provenance.json").write_text(json.dumps({"nodes": 8, "edges": 9, "split": {"seed": 0, "valid_fraction": 0.2, "test_fraction": 0.2}}))
    return folder


def test_write_merged_gives_inputs_the_model_code_can_load(inputs_dir, tmp_path):
    out = tmp_path / "merged"
    report = merge.write_merged(inputs_dir, out)
    assert (report["nodes_before"], report["nodes"], report["edges_before"], report["edges"]) == (8, 7, 9, 7)
    assert report["merged_nodes"] == 1 and report["nodes_merged_away"] == 1
    assert report["type_counts_before"] == {"Drug": 7, "Gene": 1} and report["type_counts"] == {"Drug": 6, "Gene": 1}
    assert report["relation_edges"] == [{"name": "treats", "before": 5, "after": 4}, {"name": "causes", "before": 4, "after": 3}]
    assert report["largest"][0]["size"] == 2 and report["largest"][0]["edges"] == 2 and sum(report["split_edges"].values()) == 7

    nodes = load_node_table(out)
    assert nodes.ids.tolist() == ["X:a", "X:g", "X:c", "X:d", "X:e", "X:f", "X:h"] and nodes.names[2] == "name of c"
    assert np.load(out / "merge_map.npy").tolist() == MERGED
    assert [json.loads(line)["id"] for line in (out / "node_text.jsonl").read_text().splitlines()] == nodes.ids.tolist()
    loaded = load_inputs(out)
    assert loaded.num_nodes == 7 and loaded.num_relations == 2 and sum(len(t) for t in loaded.triples.values()) == 7
    assert loaded.text[:, 0].tolist() == [0.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]  # a and b average to 0.5
    assert loaded.categories.tolist() == CATEGORIES[[0, 2, 3, 4, 5, 6, 7]].tolist()
    assert json.loads((out / "edge_types.json").read_text()) == [{"name": "treats", "count": 4}, {"name": "causes", "count": 3}]
    saved = json.loads((out / "provenance.json").read_text())
    assert saved["nodes"] == 7 and saved["merge"]["nodes_before"] == 8 and json.loads((out / "text_embeddings.json").read_text())["shape"] == [7, 3]
    with pytest.raises(FileExistsError):
        merge.write_merged(inputs_dir, out)  # never writes over an existing folder


def test_page_and_main(inputs_dir, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    merge.main(["--inputs-dir", str(inputs_dir), "--output-dir", str(tmp_path / "merged"), "--docs-dir", str(docs)])
    text = (docs / "merged-graph.md").read_text()
    assert "| Nodes | 8 | 7 | -12% |" in text and "| Drug | 7 | 6 | -14% |" in text and "| treats | 5 | 4 | -20% |" in text
    assert "| 2 | Drug | 2 | name of a; name of b; name of b |" in text
    merge.main(["--inputs-dir", str(inputs_dir), "--output-dir", str(tmp_path / "merged"), "--docs-dir", str(docs)])  # a second run reads the report
    assert (docs / "merged-graph.md").read_text() == text
