import json

import numpy as np
import pytest
import torch

# SapBERT embedding runs in the "embed" dependency group (torch >= 2.6); the
# "train" group pins the container's torch 2.4, where transformers won't import.
pytest.importorskip("transformers", reason="run with: uv sync --no-group train --group embed")

from cleangat.text_embeddings import build_text_embeddings, embed_texts, pick_device, read_node_texts


class FakeConfig:
    hidden_size = 4
    _commit_hash = "abc123"


class FakeModel:
    """Returns a hidden state whose [CLS] row encodes the token ids, so order is checkable."""

    config = FakeConfig()

    def __call__(self, input_ids, attention_mask=None):
        batch, length = input_ids.shape
        cls = input_ids[:, :1].float().repeat(1, FakeConfig.hidden_size)
        hidden = torch.zeros(batch, length, FakeConfig.hidden_size)
        hidden[:, 0] = cls
        return type("Output", (), {"last_hidden_state": hidden})()


class FakeTokenizer:
    """Maps each text to one id: its length. Longer texts pad to the batch max."""

    def __call__(self, texts, padding=False, truncation=False, max_length=None, return_tensors=None, add_special_tokens=True):
        ids = [[len(text)] * min(len(text), max_length or len(text)) for text in texts]
        if return_tensors is None:
            return {"input_ids": ids}
        width = max(len(row) for row in ids)
        padded = torch.tensor([row + [0] * (width - len(row)) for row in ids])
        return FakeBatch({"input_ids": padded, "attention_mask": (padded != 0).long()})


class FakeBatch(dict):
    def to(self, device):
        return self


def test_embeddings_keep_input_order_across_batches():
    texts = ["aaaa", "a", "aaaaaaa", "aa", "aaa", "aaaaa"]
    out = embed_texts(texts, FakeTokenizer(), FakeModel(), torch.device("cpu"), batch_size=2, max_length=64)
    assert out.shape == (6, 4)
    assert out[:, 0].tolist() == [len(text) for text in texts]
    assert out.dtype == np.float16


def test_non_finite_embedding_fails(monkeypatch):
    class NanModel(FakeModel):
        def __call__(self, input_ids, attention_mask=None):
            output = super().__call__(input_ids, attention_mask)
            output.last_hidden_state[:, 0] = float("nan")
            return output

    with pytest.raises(ValueError, match="Non-finite"):
        embed_texts(["a"], FakeTokenizer(), NanModel(), torch.device("cpu"), 2, 64)


def test_pick_device_returns_an_available_device():
    assert pick_device().type in {"cuda", "mps", "cpu"}


@pytest.fixture
def inputs_dir(tmp_path):
    texts = ["aspirin", "PTGS1", "pain. A long description " * 10]
    (tmp_path / "node_text.jsonl").write_text(
        "".join(json.dumps({"id": f"X:{i}", "text": text}) + "\n" for i, text in enumerate(texts))
    )
    (tmp_path / "nodes.tsv").write_text("index\tid\n" + "".join(f"{i}\tX:{i}\n" for i in range(len(texts))))
    return tmp_path


def test_read_node_texts(inputs_dir):
    assert read_node_texts(inputs_dir)[:2] == ["aspirin", "PTGS1"]


def test_row_count_mismatch_fails(inputs_dir):
    (inputs_dir / "nodes.tsv").write_text("index\tid\n0\tX:0\n")
    with pytest.raises(ValueError, match="nodes.tsv"):
        read_node_texts(inputs_dir)


def test_build_text_embeddings(inputs_dir, monkeypatch):
    monkeypatch.setattr("cleangat.text_embeddings.load_model", lambda name, device: (FakeTokenizer(), FakeModel()))
    info = build_text_embeddings(inputs_dir, "fake/model", batch_size=2, max_length=16)

    assert info["shape"] == [3, 4]
    assert info["pooling"] == "cls"
    assert info["revision"] == "abc123"
    assert info["texts_truncated"] == 1  # only the long description exceeds 16 tokens
    assert np.load(inputs_dir / "text_embeddings.npy").shape == (3, 4)
    assert json.loads((inputs_dir / "text_embeddings.json").read_text()) == info


def test_existing_embeddings_are_not_overwritten(inputs_dir, monkeypatch):
    monkeypatch.setattr("cleangat.text_embeddings.load_model", lambda name, device: (FakeTokenizer(), FakeModel()))
    build_text_embeddings(inputs_dir, "fake/model", 2, 16)
    with pytest.raises(FileExistsError):
        build_text_embeddings(inputs_dir, "fake/model", 2, 16)


def test_real_sapbert_embeds_related_names_closer(inputs_dir):
    """A small end-to-end check against the cached SapBERT."""
    transformers = pytest.importorskip("transformers")
    from cleangat.text_embeddings import DEFAULT_MODEL, load_model

    try:
        tokenizer, model = load_model(DEFAULT_MODEL, torch.device("cpu"))
    except (OSError, transformers.utils.hub.HFValidationError):
        pytest.skip("SapBERT is not in the local Hugging Face cache")

    out = embed_texts(
        ["myocardial infarction", "heart attack", "photosynthesis"], tokenizer, model, torch.device("cpu"), 8, 64
    )
    vectors = out.astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    assert vectors[0] @ vectors[1] > vectors[0] @ vectors[2]
