"""Knowledge-graph embedding models trained and ranked like the GAT.

RotatE and DistMult from PyTorch Geometric: one free vector per node and per
relation, no node inputs, no neighbourhood aggregation. A triple's score is a
fixed function of its three vectors, so nothing a node's neighbours hold
reaches a prediction except through what training put in the node's own
vector.

``mlp`` is the same idea with the GAT's scorer in place of the fixed
function (FreeVectorScorer). It separates the two things in which the GAT
differs from DistMult: if free vectors do well under the GAT's scorer, the
scorer is not what holds the GAT back.

Only the model differs from ``cleangat.train``:
  - the same training triples, and the same negatives (``train.sample_negatives``:
    a node drawn from the training edges of the same relation in the same
    role, redrawn when it lands on a real edge, left out of the loss when it
    is still one);
  - the same loss, binary cross-entropy on the score as a logit. That is
    PyG's own loss for RotatE. PyG trains DistMult with a margin ranking
    loss; cross-entropy is used here so that a negative left out of the loss
    does not have to be paired with a positive;
  - the same validation after every epoch (``evaluate.sampled_ranking``).

Checkpoints carry ``kind: "kge"``, which is how ``cleangat.evaluate`` knows to
score from node indices. A vector per node is 650 MB for RotatE at the
default size, so only the best epoch by validation MRR is kept on disk, and a
run does not resume.
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.nn.kge import DistMult, KGEModel, RotatE

from cleangat.evaluate import DEFAULT_NUM_CANDIDATES, Scorer, sampled_ranking
from cleangat.graph_data import KnownTriples, RelationPools, Triples, load_inputs, without_nodes
from cleangat.model import NODE_VECTOR_INITS
from cleangat.train import CHECKPOINT_NAME, add_negative_arguments, negative_rules, pick_device, sample_negatives

MODELS = ("rotate", "distmult", "mlp")


class FreeVectorScorer(torch.nn.Module):
    """A trainable vector per node under the GAT's scorer: an MLP over ``[h_s ; h_o ; relation vector]``.

    The sizes are ``model.ModelConfig``'s defaults for the scorer, so at 256
    dimensions this is the GAT's scorer exactly, fed vectors that are learned
    freely where the GAT's are computed from text and neighbours.
    """

    def __init__(self, num_nodes: int, num_relations: int, dim: int, rel_dim: int = 32, hidden: int = 256):
        super().__init__()
        self.node_emb = torch.nn.Embedding(num_nodes, dim, sparse=True)
        self.rel_emb = torch.nn.Embedding(num_relations, rel_dim, sparse=True)
        self.scorer = torch.nn.Sequential(torch.nn.Linear(2 * dim + rel_dim, hidden), torch.nn.ELU(), torch.nn.Linear(hidden, 1))

    def forward(self, head_index: torch.Tensor, rel_type: torch.Tensor, tail_index: torch.Tensor) -> torch.Tensor:
        return self.scorer(torch.cat([self.node_emb(head_index), self.node_emb(tail_index), self.rel_emb(rel_type)], dim=-1)).squeeze(-1)


@dataclass
class KGEConfig:
    inputs_dir: Path
    output_dir: Path
    model: str = "rotate"
    dim: int = 256
    margin: float = 9.0  # RotatE only: the score is margin minus distance
    epochs: int = 50
    batch_size: int = 4096
    num_negatives: int = 4
    learning_rate: float = 1e-3
    eval_triples: int = 20_000
    eval_candidates: int = DEFAULT_NUM_CANDIDATES
    seed: int = 0
    device: str = "auto"
    max_batches_per_epoch: int | None = None
    # How the node vectors start. None is each model's own: PyTorch Geometric's small uniform draw for RotatE and DistMult,
    # a standard normal for the free vectors under the scorer. "normal" and "xavier" (model.NODE_VECTOR_INITS) set it for any model.
    node_init: str | None = None
    eval_exclude_nodes: Path | None = None  # nodes trained on but left out of the validation edges and their candidates, as in cleangat.train
    negative_filter: str = "train"  # these three are train.negative_rules
    never_false: Path | None = None
    near_duplicates: Path | None = None

    def to_dict(self) -> dict:
        return {name: str(value) if isinstance(value, Path) else value for name, value in asdict(self).items()}


def build_kge(model: str, num_nodes: int, num_relations: int, dim: int, margin: float, node_init: str | None = None) -> KGEModel | FreeVectorScorer:
    """Sparse gradients: a batch touches a few thousand of the node vectors, and a dense step would rewrite all of them."""
    if node_init is not None and node_init not in NODE_VECTOR_INITS:
        raise ValueError(f"Unknown node_init {node_init!r}; expected one of {NODE_VECTOR_INITS}")
    if model == "rotate":
        built = RotatE(num_nodes, num_relations, dim, margin=margin, sparse=True)
    elif model == "distmult":
        built = DistMult(num_nodes, num_relations, dim, sparse=True)
    elif model == "mlp":
        built = FreeVectorScorer(num_nodes, num_relations, dim)
    else:
        raise ValueError(f"Unknown model {model!r}; expected one of {MODELS}")
    if node_init is not None:
        start = torch.nn.init.normal_ if node_init == "normal" else torch.nn.init.xavier_uniform_
        for name, weight in built.named_parameters():
            if name.startswith("node_emb"):
                start(weight)
    return built


def load_kge(saved: dict, device: torch.device) -> Scorer:
    """The scorer of a checkpoint written by ``train_kge``."""
    model = build_kge(**saved["model_config"]).to(device)
    model.load_state_dict(saved["model_state"])
    model.eval()
    return model


def optimizers(model: torch.nn.Module, learning_rate: float) -> list[torch.optim.Optimizer]:
    """Sparse Adam for the vectors, and Adam for whatever else the model has (the scorer's weights)."""
    sparse = [p for module in model.modules() if isinstance(module, torch.nn.Embedding) and module.sparse for p in module.parameters()]
    dense = [p for p in model.parameters() if not any(p is q for q in sparse)]
    return [torch.optim.SparseAdam(sparse, lr=learning_rate)] + ([torch.optim.Adam(dense, lr=learning_rate)] if dense else [])


def train_epoch(model: torch.nn.Module, optimizer: list[torch.optim.Optimizer], train: Triples, pools: RelationPools, known: KnownTriples,
                config: KGEConfig, rng: np.random.Generator, device: torch.device,
                near_duplicates: np.ndarray | None = None, trace: "Trace | None" = None) -> dict:
    model.train()
    order = rng.permutation(len(train))
    batches = range(0, len(order), config.batch_size)
    if config.max_batches_per_epoch is not None:
        batches = list(batches)[: config.max_batches_per_epoch]
    total_loss, total_examples, dropped, started = 0.0, 0, 0, time.time()
    for start in batches:
        positives = train.take(order[start : start + config.batch_size])
        negatives, unusable = sample_negatives(positives, pools, known, config.num_negatives, rng, near_duplicates=near_duplicates)
        dropped += int(unusable.sum())
        # A "negative" that is really a known edge is a wrong label: leave it out.
        keep = np.concatenate([np.ones(len(positives), dtype=bool), ~unusable])
        src, rel, dst = (torch.as_tensor(np.concatenate([getattr(positives, name), getattr(negatives, name)])[keep], device=device) for name in ("src", "rel", "dst"))
        target = torch.zeros(len(src), device=device)
        target[: len(positives)] = 1.0
        logits = model(src, rel, dst)
        loss = F.binary_cross_entropy_with_logits(logits, target)
        for one in optimizer:
            one.zero_grad(set_to_none=True)
        loss.backward()
        if trace is not None:
            trace.before_step(src, rel, dst, target, logits.detach(), order[start : start + config.batch_size])
        for one in optimizer:
            one.step()
        if trace is not None:
            trace.after_step()
        total_loss += loss.item() * len(target)
        total_examples += len(target)
    return {"loss": total_loss / max(total_examples, 1), "scored_examples": total_examples, "negatives_dropped_as_true": dropped,
            "seconds": round(time.time() - started, 1)}


def train_kge(config: KGEConfig, make_trace: Callable | None = None) -> dict:
    """Train, validate after every epoch, and keep the checkpoint of the best epoch; returns the last epoch's summary.

    ``make_trace(model, optimizer, train)`` returns a ``tracin.Trace``, which is then shown every step.
    """
    from cleangat.extract import code_version

    device = pick_device(config.device)
    # On a CPU, values that decay towards zero become denormal and arithmetic on them is many times slower:
    # an epoch of the free-vector model went from 91 to 406 seconds in six epochs. Treat them as zero.
    torch.set_flush_denormal(True)
    if config.output_dir.exists() and any(config.output_dir.iterdir()):
        raise FileExistsError(f"{config.output_dir} is not empty, and a run of this kind does not resume")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs(config.inputs_dir)
    train = inputs.triples["train"]
    known = KnownTriples.from_triples(list(inputs.triples.values()), inputs.num_nodes, inputs.num_relations)
    pools = RelationPools.from_train(train, inputs.num_relations)
    not_false, near_duplicates = negative_rules(inputs.triples, inputs.num_nodes, inputs.num_relations, config.negative_filter, config.never_false, config.near_duplicates)
    validated = without_nodes(inputs, config.eval_exclude_nodes).triples
    valid_pools = RelationPools.from_train(validated["train"], inputs.num_relations)

    torch.manual_seed(config.seed)
    model_config = {"model": config.model, "num_nodes": inputs.num_nodes, "num_relations": inputs.num_relations, "dim": config.dim, "margin": config.margin,
                    "node_init": config.node_init}
    model = build_kge(**model_config).to(device)
    optimizer = optimizers(model, config.learning_rate)
    trace = None if make_trace is None else make_trace(model, optimizer, train)
    rng = np.random.default_rng(config.seed)
    (config.output_dir / "config.json").write_text(json.dumps(config.to_dict() | {"code_commit": code_version()}, indent=2) + "\n")

    summary, best_mrr, best_path = {}, -1.0, None
    for epoch in range(1, config.epochs + 1):
        summary = {"epoch": epoch, **train_epoch(model, optimizer, train, pools, not_false, config, rng, device, near_duplicates, trace)}
        if trace is not None:
            trace.end_epoch(epoch)
        model.eval()
        with torch.no_grad():
            metrics = sampled_ranking(model, validated["valid"], valid_pools, known, rng, inputs.num_relations, config.eval_triples, config.eval_candidates, device)[1]
        summary["valid"] = metrics.to_dict()
        with open(config.output_dir / "metrics.jsonl", "a") as log:
            log.write(json.dumps(summary) + "\n")
        print(json.dumps({k: v for k, v in summary.items() if k != "valid"} | {"valid_mrr": metrics.mrr, "valid_relation_mean_mrr": metrics.relation_mean_mrr}), flush=True)
        if metrics.mrr > best_mrr:
            path = config.output_dir / CHECKPOINT_NAME.format(epoch=epoch)
            torch.save({"kind": "kge", "epoch": epoch, "model_state": model.state_dict(), "model_config": model_config, "train_config": config.to_dict()}, path)
            if best_path is not None:
                best_path.unlink()
            best_mrr, best_path = metrics.mrr, path
    return summary


def add_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = KGEConfig(inputs_dir=Path("."), output_dir=Path("."))
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, default=defaults.model)
    parser.add_argument("--dim", type=int, default=defaults.dim)
    parser.add_argument("--margin", type=float, default=defaults.margin)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--num-negatives", type=int, default=defaults.num_negatives)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--eval-triples", type=int, default=defaults.eval_triples)
    parser.add_argument("--eval-candidates", type=int, default=defaults.eval_candidates)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--max-batches-per-epoch", type=int, default=None)
    parser.add_argument("--node-init", choices=NODE_VECTOR_INITS, default=None, help="how the node vectors start; by default each model's own")
    parser.add_argument("--eval-exclude-nodes", type=Path, default=None, help="a .npy of node indices to leave out of the validation edges and their candidates; they are still trained on")
    add_negative_arguments(parser)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train RotatE, DistMult or free vectors under the GAT's scorer on the GAT's triples, negatives and validation")
    add_arguments(parser)
    train_kge(KGEConfig(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
