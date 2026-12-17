"""Embed each node's text with SapBERT for the GAT's input features.

Reads ``node_text.jsonl`` from a GAT inputs directory and writes, in the same
node order, ``text_embeddings.npy`` (float16, nodes x 768) and
``text_embeddings.json`` (model, revision and settings).

SapBERT is trained to embed entity names; its [CLS] vector is the embedding.
The model is loaded from the local Hugging Face cache only, so a missing model
is an error rather than a silent download.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import orjson
import torch
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(model_name: str, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModel.from_pretrained(model_name, local_files_only=True).to(device).eval()
    return tokenizer, model


@torch.inference_mode()
def embed_texts(texts: list[str], tokenizer, model, device: torch.device, batch_size: int, max_length: int) -> np.ndarray:
    """Return [CLS] embeddings (float16) in the order of ``texts``.

    Texts are batched by length to cut padding, then put back in order.
    """
    order = np.argsort([len(text) for text in texts], kind="stable")
    out = np.empty((len(texts), model.config.hidden_size), dtype=np.float16)
    for start in range(0, len(texts), batch_size):
        batch = order[start : start + batch_size]
        tokens = tokenizer(
            [texts[i] for i in batch], padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        ).to(device)
        cls = model(**tokens).last_hidden_state[:, 0]
        out[batch] = cls.float().cpu().numpy().astype(np.float16)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite values in text embeddings")
    return out


def read_node_texts(inputs_dir: Path) -> list[str]:
    texts = [orjson.loads(line)["text"] for line in (inputs_dir / "node_text.jsonl").read_bytes().splitlines()]
    with open(inputs_dir / "nodes.tsv") as nodes:
        n_nodes = sum(1 for _ in nodes) - 1
    if len(texts) != n_nodes:
        raise ValueError(f"node_text.jsonl has {len(texts)} rows but nodes.tsv has {n_nodes}")
    return texts


def build_text_embeddings(inputs_dir: Path, model_name: str, batch_size: int, max_length: int) -> dict:
    output = inputs_dir / "text_embeddings.npy"
    if output.exists():
        raise FileExistsError(output)
    texts = read_node_texts(inputs_dir)
    device = pick_device()
    tokenizer, model = load_model(model_name, device)
    start = time.monotonic()
    embeddings = embed_texts(texts, tokenizer, model, device, batch_size, max_length)
    truncated = sum(
        len(ids) > max_length for ids in tokenizer(texts, add_special_tokens=True, truncation=False)["input_ids"]
    )
    np.save(output, embeddings)
    info = {
        "model": model_name,
        "revision": getattr(model.config, "_commit_hash", None),
        "pooling": "cls",
        "dtype": "float16",
        "shape": list(embeddings.shape),
        "max_length": max_length,
        "texts_truncated": int(truncated),
        "device": str(device),
        "seconds": round(time.monotonic() - start, 1),
    }
    (inputs_dir / "text_embeddings.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Embed node texts with SapBERT")
    parser.add_argument("--inputs-dir", type=Path, required=True, help="Output of build-gat-inputs")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=64)
    args = parser.parse_args(argv)
    print(json.dumps(build_text_embeddings(args.inputs_dir, args.model, args.batch_size, args.max_length), indent=2))


if __name__ == "__main__":
    main()
