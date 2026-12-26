import json

import numpy as np
import torch

from cleangat.full_ranking import full_ranks, main, rank_checkpoint, summarise
from cleangat.graph_data import KnownTriples, Triples
from cleangat.model import GATLinkPredictor, ModelConfig


class TableScorer(GATLinkPredictor):
    """Scores a pair by a lookup table; embeddings are one-hot node ids."""

    def __init__(self, table: torch.Tensor):
        super().__init__(ModelConfig(in_dim=4, num_relations=1, hidden=table.shape[0], heads=1, layers=1))
        self.table = table

    def project_for_scoring(self, h_src, h_dst):
        return h_src, h_dst

    def score_projected(self, src_part, dst_part, rel):
        return self.table[src_part.argmax(dim=1), dst_part.argmax(dim=1)]


def test_full_ranks_against_every_node_with_filtering():
    n = 5
    table = torch.zeros(n, n)
    # for subject 0: node 3 scores highest, then 2, then 1, then 4
    table[0] = torch.tensor([0.0, 2.0, 3.0, 4.0, 1.0])
    table[:, 1] += torch.tensor([0.0, 0.0, 0.5, 9.0, 9.5])  # subjects 3 and 4 outscore subject 0 for object 1
    model = TableScorer(table)
    embeddings = torch.eye(n)
    triples = Triples(np.array([0]), np.array([0]), np.array([1]))
    rng = np.random.default_rng(0)

    unfiltered = KnownTriples.from_triples([triples], n, 1)
    assert full_ranks(model, embeddings, triples, unfiltered, rng).tolist() == [[3, 3]]

    # (0, r, 3) and (4, r, 1) are true too, so they no longer count against the target
    others = Triples(np.array([0, 4]), np.array([0, 0]), np.array([3, 1]))
    filtered = KnownTriples.from_triples([triples, others], n, 1)
    assert full_ranks(model, embeddings, triples, filtered, rng).tolist() == [[2, 2]]


def test_full_ranks_break_ties_at_random_and_batch_consistently():
    n = 6
    model = TableScorer(torch.zeros(n, n))  # every pair ties
    triples = Triples(np.zeros(400, dtype=np.int64), np.zeros(400, dtype=np.int64), np.ones(400, dtype=np.int64))
    known = KnownTriples.from_triples([triples], n, 1)
    ranks = full_ranks(model, torch.eye(n), triples, known, np.random.default_rng(0), batch_size=7)
    assert ranks.shape == (400, 2) and ranks.min() == 1 and ranks.max() == n
    assert abs(ranks.mean() - (n + 1) / 2) < 0.3


def test_summarise():
    out = summarise(np.array([[1, 2], [4, 20]]))
    assert out["mrr"] == (1 + 0.5 + 0.25 + 0.05) / 4
    assert out["hits_at_1"] == 0.25 and out["hits_at_3"] == 0.5 and out["hits_at_10"] == 0.75
    assert out["object_mrr"] == 0.625 and out["subject_mrr"] == 0.275 and out["num_triples"] == 2


def test_rank_checkpoint_and_cli(inputs_dir, checkpoint, tmp_path, capsys):
    result = rank_checkpoint(inputs_dir, checkpoint, "test", torch.device("cpu"), seed=0, ranks_output=tmp_path / "ranks.npz")
    assert result["epoch"] == 1 and 0 < result["mrr"] <= 1 and result["candidates"] == "every node, filtered"
    with np.load(tmp_path / "ranks.npz") as saved:
        assert saved["ranks"].shape == (result["num_triples"], 2)
        assert saved["ranks"].min() >= 1 and saved["ranks"].max() <= result["num_nodes"]
    main(["--inputs-dir", str(inputs_dir), "--checkpoint", str(checkpoint), "--split", "valid", "--output", str(tmp_path / "out.json"), "--device", "cpu"])
    assert json.loads((tmp_path / "out.json").read_text())["split"] == "valid"
    assert "mrr" in capsys.readouterr().out
