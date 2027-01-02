import gzip
import json

import numpy as np
import pytest

from cleangat import similarity
from cleangat.biokg import ancestors, blocks, composition, hierarchy, leave_out, linked_by_another, main, questions, ranked_among, read_parents, summarise_graph
from cleangat.biokg_variants import main as write_variants
from cleangat.biokg_variants import write_variant
from cleangat.candidate_support import main as count
from cleangat.kge import KGEConfig, train_kge
from cleangat.graph_data import Triples
from cleangat.similarity import load_edges
from tests.test_biokg_variants import NAMES, NODES, toy


def train(inputs_dir, output_dir, model="rotate"):
    train_kge(KGEConfig(inputs_dir=inputs_dir, output_dir=output_dir, model=model, dim=8, epochs=1, batch_size=64, eval_triples=20, eval_candidates=20, device="cpu"))


def copy_ranks(inputs_dir, out):
    common = ["--inputs-dir", str(inputs_dir), "--shards-dir", str(out / "shards"), "--num-shards", "1"]
    similarity.main(["run", *common, "--shard", "0"])
    similarity.main(["merge", *common, "--output", str(out / "ranks.npz"), "--summary", str(out / "summary.json")])


@pytest.fixture(scope="module")
def graph(tmp_path_factory):
    """The toy graph, its copying ranks standing in for RotatE's, and its per-question file."""
    root = tmp_path_factory.mktemp("biokg")
    write_variant(toy(), NAMES, NODES, root / "graph")
    copy_ranks(root / "graph", root / "copying")
    with np.load(root / "copying" / "ranks.npz") as saved:
        np.savez(root / "rotate.npz", src=saved["src"], rel=saved["rel"], dst=saved["dst"], ranks=saved["rank"][:, :, 3, 0].astype(float), rivals=saved["rivals"])
    common = ["--inputs-dir", str(root / "graph"), "--shards-dir", str(root / "shards"), "--num-shards", "1"]
    count(["run", *common, "--shard", "0"])
    count(["collect", *common, "--copying", str(root / "copying" / "ranks.npz"), "--ranks", f"rotate={root / 'rotate.npz'}", "--output", str(root / "asked.npz")])
    return root


def test_blocks_cover_every_relation_once():
    out = blocks(NAMES + ["protein-function", "protein-protein_binding"])
    assert sorted(np.concatenate(list(out.values())).tolist()) == list(range(7))
    assert out["side effects"].tolist() == [0, 3] and out["the rest"].tolist() == [1, 4]


def test_summary_parts_add_up_to_the_whole(graph, monkeypatch):
    monkeypatch.setattr("cleangat.biokg.MIN_SAMPLED", 1)
    with np.load(graph / "asked.npz") as saved:
        asked = {key: saved[key] for key in saved.files}
    out = summarise_graph(asked, NAMES)
    whole, n = out["all"], asked["uniform"].sum()
    assert whole["edges"] == n and sum(r["edges"] for r in out["relations"]) == n
    questions_near = sum(row["questions"] for row in out["by_closeness"])
    singled = sum(row["questions"] * row["singled_out"] for row in out["by_closeness"] if row["questions"])
    assert questions_near == whole["questions_near"] and singled / questions_near == pytest.approx(whole["wrong_backed_as_strongly"]["bands"][0])
    share = whole["near_copy_share"]
    for method in ("rotate", "copying", "both_near"):
        parts = share * whole["mrr_near"][method] + (1 - share) * (whole["mrr_far"][method] if share < 1 else 0)
        assert parts == pytest.approx(whole["mrr"][method])
    assert whole["mrr"]["rotate"] == pytest.approx(float((1 / asked["rank_copying"]).mean()))
    assert sum(whole["wrong_backed_as_strongly"]["bands"]) == pytest.approx(1)
    for block in leave_out(asked, NAMES).values():
        if block["share"] in (0, 1):
            continue
        again = block["share"] * block["alone"]["mrr"]["copying"] + (1 - block["share"]) * block["without"]["mrr"]["copying"]
        assert again == pytest.approx(whole["mrr"]["copying"])


def test_ranked_among_counts_only_what_is_left_in():
    score = np.array([[1.0, 2.0, 1.0, 0.0]])
    assert ranked_among(score, np.zeros((1, 4), dtype=bool)) == {"mrr": pytest.approx((1 / 2 + 1 / 3) / 2), "wrong_above": pytest.approx(0.5)}
    assert ranked_among(score, np.array([[False, True, True, False]])) == {"mrr": 1.0, "wrong_above": 0.0}


def test_linked_by_another_never_finds_the_answer_linked(graph, tmp_path):
    triples, n, _ = load_edges(graph / "graph")
    train(graph / "graph", tmp_path / "run")
    out = linked_by_another(triples, NAMES, n, {"rotate": tmp_path / "run"}, num_candidates=50)
    assert out["answer_linked"] == 0 and 0 < out["wrong_linked"] < 1  # the toy splits by pair, as the real graph does
    assert out["relations"] == 2 and 1 <= out["relations_per_pair"] <= 2
    assert out["scores"]["guessing"]["all"]["wrong_above"] == pytest.approx(0.5)
    for score in out["scores"].values():
        a, b, whole = (score[key]["wrong_above"] for key in ("linked", "not_linked", "all"))
        assert min(a, b) - 0.1 <= whole <= max(a, b) + 0.1


def test_questions_are_those_of_the_chosen_edges(graph):
    triples, n, r = load_edges(graph / "graph")
    asked = questions(triples, np.array([1, 3]), n, r, 20)
    assert sorted(asked["edge"].tolist()) == [1, 1, 3, 3]
    for edge, side, node, first in zip(asked["edge"], asked["side"], asked["node"], asked["nodes"][:, 0]):
        ends = (triples["valid"].src[edge], triples["valid"].dst[edge])
        assert (node, first) == (ends if side == 0 else ends[::-1])


def test_main_writes_every_file(graph, tmp_path):
    write_variants(["--inputs-dir", str(graph / "graph"), "--output-dir", str(tmp_path / "variants"), "--targets", "4"])
    for name in ("functions", "functions_paths_cut", "functions_others_cut"):
        train(tmp_path / "variants" / name, tmp_path / "runs" / name / "rotate-seed0")
    for name in ("drugs", "drugs_shuffled", "drugs_by_edge", "drugs_merged", "drugs_merged_shuffled"):
        copy_ranks(tmp_path / "variants" / name, tmp_path / "runs" / name / "copying")
        with np.load(tmp_path / "runs" / name / "copying" / "ranks.npz") as saved:
            for model in ("rotate", "distmult"):
                (tmp_path / "runs" / name / f"{model}-seed0").mkdir()
                np.savez(tmp_path / "runs" / name / f"{model}-seed0" / "valid_ranks.npz", ranks=saved["rank"][:, :, 3, 0].astype(float))
    where = ["--variants-dir", str(tmp_path / "variants"), "--runs-dir", str(tmp_path / "runs")]
    main(["cuts", *where, "--seeds", "0", "--output", str(tmp_path / "cuts.json")])
    main(["variants", *where, "--output", str(tmp_path / "variants.json")])
    main(["summary", "--graph", f"ogbl_biokg={graph / 'graph'}={graph / 'asked.npz'}", "--output", str(tmp_path / "summary.json")])
    cuts, variants = (json.loads((tmp_path / f"{name}.json").read_text()) for name in ("cuts", "variants"))
    assert cuts["targets"] == 4 and set(cuts["graphs"]) == {"functions", "functions_paths_cut", "functions_others_cut"}
    # with its paths cut, the right answer shares no neighbour with the kept node, and copying at the less connected end is untouched
    assert cuts["graphs"]["functions_paths_cut"]["mrr"]["shared"] < cuts["graphs"]["functions"]["mrr"]["shared"]
    for row in variants.values():
        assert row["mrr"]["rotate"] == row["mrr"]["copying"] and row["mrr"]["guessing"] > 0


def test_composition_counts_a_small_graph():
    # 0 and 1 are of one type and linked both ways by relation 0 and once by relation 1; 0 to 2 crosses types
    train = Triples(np.array([0, 1, 0]), np.array([0, 0, 1]), np.array([1, 0, 1]))
    valid = Triples(np.array([0]), np.array([0]), np.array([2]))
    out = composition({"train": train, "valid": valid}, np.array([0, 0, 1, 1]), 4, 2)
    assert (out["nodes"], out["edges"], out["pairs"], out["relations"], out["node_types"]) == (3, 4, 2, 2, 2)
    assert out["both_ways"] == 0.5 and out["within_type"] == 0.75
    assert out["pair_has_other_relation"] == pytest.approx(2 / 3)  # of three links, the two between 0 and 1


def test_parents_are_read_from_ontology_edges_only(tmp_path):
    edge = lambda s, p, o: json.dumps({"subject": s, "predicate": f"biolink:{p}", "object": o})
    with gzip.open(tmp_path / "edges.jsonl.gz", "wt") as handle:
        handle.write("\n".join([edge("GO:1", "subclass_of", "GO:2"), edge("GO:1", "related_to", "GO:3"), edge("GO:1", "subclass_of", "CHEBI:4"), edge("CL:5", "subclass_of", "GO:2")]))
    assert read_parents(tmp_path / "edges.jsonl.gz") == {"GO:1": {"GO:2"}, "GO:2": set()}


def test_a_link_is_implied_only_when_a_term_between_is_linked_to_both():
    parents = {"a": {"b"}, "b": {"c"}, "c": set(), "d": {"c"}}
    assert ancestors(parents)["a"] == {"b", "c"}
    assert ancestors({"x": {"y"}, "y": {"x"}}) == {"x": {"y"}, "y": {"x"}}  # a cycle ends, and no term is above itself
    # a to c follows from a to b and b to c; b and d are side by side; z is not in the ontology
    out = hierarchy({("a", "b"), ("b", "c"), ("a", "c"), ("b", "d"), ("a", "z")}, parents)
    assert (out["links"], out["both_terms_known"], out["one_above_other"]) == (5, 4, 0.75)
    assert out["implied_by_other_links"] == pytest.approx(1 / 3)
    # without b to c, the long link no longer follows from the others
    assert hierarchy({("a", "b"), ("a", "c")}, parents)["implied_by_other_links"] == 0
