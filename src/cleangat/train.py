"""Mini-batch training of the GAT link predictor.

Each batch:
  1. Take ``batch_size`` training triples as positives.
  2. Make up to ``num_negatives`` negatives per positive by corrupting the subject
     or the object (half each) with a node drawn from the training edges of
     the same relation in the same role, so candidates keep plausible types
     and realistic popularity. Uniform negatives would be separable on node
     category alone, and uniform-over-nodes negatives would make a hub a rare
     negative but a common positive, which is exactly the popularity shortcut
     this experiment wants to be able to see. A corruption that lands on a
     real edge is redrawn, and one still true after that is left out of the
     loss rather than trained on as a wrong label.
  3. Sample a subgraph around every scored endpoint, dropping message edges
     between any scored pair. Both positive and negative pairs are dropped:
     cutting only the positive ones would leave "these two are connected" as
     a signal that a pair is negative.
  4. Score with the final-layer embeddings and take binary cross-entropy.

``--exclude-nodes`` names a file of node indices to leave out: no edge that
touches one is trained on, carries a message, supplies a candidate or is
validated. Those edges still count as true when negatives and candidates are
filtered, since they are. ``--eval-exclude-nodes`` leaves nodes out of
validation only: they are trained on and carry messages, but no validation
edge touches one and none is a candidate. That is how a graph with nodes
added to it (``cleangat.graph_surgery``) is validated on the original graph's
edges against the original graph's candidates.

Which made-up edges may be used as false ones is set by three options, shared
with ``cleangat.kge`` (``negative_rules``):

  - ``--negative-filter train`` (the default) redraws a made-up edge only if
    it is a training edge. Held-out edges are then drawn as false like any
    other absent edge, which is all a model may know when they are really
    unknown. ``all`` redraws an edge of *any* split, and LEAKS: a held-out
    edge is then the only kind of absent edge that training never calls
    false, and a model can learn which those are. Every run before 31
    December 2026 did that. It is kept only to reproduce them.
  - ``--never-false`` names a file of further edges never to use
    (``cleangat.negatives`` writes them).
  - ``--near-duplicates`` names a file of node pairs. A node is then never
    swapped for one it is paired with.

Checkpoints hold model, optimizer, epoch and RNG state, so a restart resumes
where it left off. A checkpoint whose config differs from the current one is
an error rather than something to work around.
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cleangat.evaluate import DEFAULT_NUM_CANDIDATES, RankingMetrics, embedding_scorer, sampled_ranking
from cleangat.graph_data import GraphInputs, KnownTriples, MessageGraph, RelationPools, Triples, build_message_graph, load_inputs, load_triple_file, pair_keys, without_nodes
from cleangat.inference import DEFAULT_MAX_BLOCK_EDGES, full_forward
from cleangat.model import ENCODERS, NODE_VECTOR_INITS, SCORERS, GATLinkPredictor, ModelConfig, node_features
from cleangat.sampler import sample_subgraph

NEGATIVE_FILTERS = ("all", "train")
CHECKPOINT_NAME = "checkpoint_epoch_{epoch:04d}.pt"


@dataclass
class TrainConfig:
    inputs_dir: Path
    output_dir: Path
    epochs: int = 20
    batch_size: int = 4096
    num_negatives: int = 4
    fanouts: list[int] = field(default_factory=lambda: [15, 10, 5])
    hidden: int = 256
    heads: int = 4
    layers: int = 3
    residual: bool = True
    layernorm: bool = True
    encoder: str = "gat"
    num_bases: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    checkpoint_every: int = 1
    eval_every: int = 1
    eval_triples: int = 20_000
    eval_candidates: int = DEFAULT_NUM_CANDIDATES
    max_block_edges: int = DEFAULT_MAX_BLOCK_EDGES
    seed: int = 0
    device: str = "auto"
    max_batches_per_epoch: int | None = None
    exclude_nodes: Path | None = None
    eval_exclude_nodes: Path | None = None  # further nodes left out of the validation edges and their candidates only
    uniform_negatives: float = 0.0
    negative_filter: str = "train"  # the edges a negative may not be: those of training, or ("all", which leaks) of every split
    never_false: Path | None = None  # further edges a negative may not be
    near_duplicates: Path | None = None  # node pairs that may not be swapped for each other
    node_vectors: bool = False  # a learned vector per node, added to the input
    features: bool = True  # read each node's text and categories
    scorer: str = "mlp"  # or "distmult": DistMult's score over the encoder's vectors
    node_vector_init: str = "normal"  # or "xavier": the much smaller start PyTorch Geometric gives DistMult's vectors

    def to_dict(self) -> dict:
        out = asdict(self)
        out["inputs_dir"], out["output_dir"] = str(self.inputs_dir), str(self.output_dir)
        for name in ("exclude_nodes", "eval_exclude_nodes", "never_false", "near_duplicates"):
            out[name] = None if out[name] is None else str(out[name])
        return out

    def model_config(self, in_dim: int, num_relations: int, num_nodes: int) -> ModelConfig:
        return ModelConfig(
            in_dim=in_dim,
            num_relations=num_relations,
            hidden=self.hidden,
            heads=self.heads,
            layers=self.layers,
            residual=self.residual,
            layernorm=self.layernorm,
            encoder=self.encoder,
            num_bases=self.num_bases,
            node_vectors=num_nodes if self.node_vectors else 0,
            features=self.features,
            scorer=self.scorer,
            node_vector_init=self.node_vector_init,
        )


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEFAULT_MAX_ROUNDS = 16


def negative_rules(triples: dict[str, Triples], num_nodes: int, num_relations: int, negative_filter: str = "train", never_false: Path | None = None,
                   near_duplicates: Path | None = None) -> tuple[KnownTriples, np.ndarray | None]:
    """What ``sample_negatives`` may not draw: the edges, and the sorted keys of the node pairs not to swap."""
    if negative_filter not in NEGATIVE_FILTERS:
        raise ValueError(f"Unknown negative_filter {negative_filter!r}; expected one of {NEGATIVE_FILTERS}")
    parts = list(triples.values()) if negative_filter == "all" else [triples["train"]]
    if never_false is not None:
        parts.append(load_triple_file(never_false, num_nodes, num_relations))
    pairs = None
    if near_duplicates is not None:
        listed = np.load(near_duplicates)
        if listed.ndim != 2 or listed.shape[1] != 2 or not len(listed) or listed.min() < 0 or listed.max() >= num_nodes:
            raise ValueError(f"{near_duplicates} must hold a non-empty (P, 2) array of node indices below {num_nodes}")
        pairs = np.unique(pair_keys(listed[:, 0], listed[:, 1], num_nodes))
    return KnownTriples.from_triples(parts, num_nodes, num_relations), pairs


def sample_negatives(
    positives: Triples,
    pools: RelationPools,
    known: KnownTriples,
    num_negatives: int,
    rng: np.random.Generator,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    uniform_share: float = 0.0,
    near_duplicates: np.ndarray | None = None,
) -> tuple[Triples, np.ndarray]:
    """Corrupt each positive ``num_negatives`` times; returns the negatives and which are still true.

    A corrupted triple that is itself a known edge is redrawn, which clears
    about 43% of the remaining collisions per round. Some relations are
    nearly complete between the nodes they connect, so a false triple can be
    rare or absent there: 83% of draws for ``affects:transport:increased``
    land on a real edge. The caller drops the ones still true from the loss
    rather than training on a wrong label, and the count is reported.

    ``uniform_share`` of the negatives are corrupted with a node drawn
    uniformly from all nodes instead. That is what benchmark protocols that
    rank against every entity assume; with the default of 0 nothing changes,
    including the random stream.

    ``near_duplicates`` are the sorted ``pair_keys`` of nodes too alike to be
    swapped for each other: such a draw is redrawn like one that lands on a
    real edge, and left out of the loss if it is still one at the end.
    """
    src = np.repeat(positives.src, num_negatives)
    rel = np.repeat(positives.rel, num_negatives)
    dst = np.repeat(positives.dst, num_negatives)
    side = (rng.random(len(src)) < 0.5).astype(np.int64)  # 0 corrupts the subject, 1 the object
    todo = np.arange(len(src))
    uniform = rng.random(len(src)) < uniform_share if uniform_share > 0 else None
    for _ in range(max_rounds):
        drawn = pools.draw(rel[todo], side[todo], rng)
        if uniform is not None:
            drawn = np.where(uniform[todo], rng.integers(0, known.num_nodes, size=len(todo)), drawn)
        corrupt_subject = side[todo] == 0
        src[todo] = np.where(corrupt_subject, drawn, src[todo])
        dst[todo] = np.where(corrupt_subject, dst[todo], drawn)
        still_true = known.contains(src[todo], rel[todo], dst[todo])
        if near_duplicates is not None:
            replaced = np.where(corrupt_subject, positives.src[todo // num_negatives], positives.dst[todo // num_negatives])
            pair = pair_keys(replaced, drawn, known.num_nodes)
            at = np.minimum(np.searchsorted(near_duplicates, pair), len(near_duplicates) - 1)
            still_true |= near_duplicates[at] == pair
        todo = todo[still_true]
        if not len(todo):
            break
    unusable = np.zeros(len(src), dtype=bool)
    unusable[todo] = True
    return Triples(src, rel, dst), unusable


def encode_batch(
    model: GATLinkPredictor,
    text: torch.Tensor,
    categories: torch.Tensor,
    graph: MessageGraph,
    scored: Triples,
    fanouts: list[int],
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Embed a batch's subgraph; returns (h_src, h_dst, rel) for the scored triples."""
    seeds = np.unique(np.concatenate([scored.src, scored.dst]))
    exclude = np.stack([scored.src, scored.dst])
    subgraph = sample_subgraph(graph, seeds, fanouts, rng, exclude_pairs=exclude)
    nodes = torch.as_tensor(subgraph.nodes, device=device)
    x = node_features(text, categories, index=nodes, dtype=model.dtype) if model.config.features else None
    h = model.encode(
        x,
        torch.as_tensor(subgraph.src, device=device),
        torch.as_tensor(subgraph.dst, device=device),
        torch.as_tensor(subgraph.edge_type, device=device),
        node_ids=nodes,
    )
    local_src = torch.as_tensor(np.searchsorted(seeds, scored.src), device=device)
    local_dst = torch.as_tensor(np.searchsorted(seeds, scored.dst), device=device)
    return h[local_src], h[local_dst], torch.as_tensor(scored.rel, device=device)


def train_epoch(
    model: GATLinkPredictor,
    optimizer: torch.optim.Optimizer,
    inputs: GraphInputs,
    tensors: tuple[torch.Tensor, torch.Tensor],
    graph: MessageGraph,
    pools: RelationPools,
    known: KnownTriples,
    config: TrainConfig,
    rng: np.random.Generator,
    device: torch.device,
    near_duplicates: np.ndarray | None = None,
) -> dict:
    """One pass over the training triples in a random order."""
    model.train()
    text, categories = tensors
    train = inputs.triples["train"]
    order = rng.permutation(len(train))
    batches = range(0, len(order), config.batch_size)
    if config.max_batches_per_epoch is not None:
        batches = list(batches)[: config.max_batches_per_epoch]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    total_loss, total_examples, dropped, started = 0.0, 0, 0, time.time()
    for start in batches:
        positives = train.take(order[start : start + config.batch_size])
        negatives, unusable = sample_negatives(positives, pools, known, config.num_negatives, rng, uniform_share=config.uniform_negatives, near_duplicates=near_duplicates)
        dropped += int(unusable.sum())
        scored = Triples(
            np.concatenate([positives.src, negatives.src]),
            np.concatenate([positives.rel, negatives.rel]),
            np.concatenate([positives.dst, negatives.dst]),
        )
        h_src, h_dst, rel = encode_batch(model, text, categories, graph, scored, config.fanouts, rng, device)
        logits = model.score(h_src, h_dst, rel)
        target = torch.zeros(len(scored), device=device)
        target[: len(positives)] = 1.0
        # A "negative" that is really a known edge is a wrong label: leave it out.
        keep = torch.ones(len(scored), dtype=torch.bool, device=device)
        keep[len(positives) :] = torch.as_tensor(~unusable, device=device)
        logits, target = logits[keep], target[keep]
        loss = F.binary_cross_entropy_with_logits(logits, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(target)
        total_examples += len(target)
    summary = {
        "loss": total_loss / max(total_examples, 1),
        "scored_examples": total_examples,
        "negatives_dropped_as_true": dropped,
        "seconds": round(time.time() - started, 1),
    }
    if device.type == "cuda":
        # How much headroom is left for a bigger batch, and how close an OOM is.
        summary["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 2)
    return summary


def evaluate_split(
    model: GATLinkPredictor,
    tensors: tuple[torch.Tensor, torch.Tensor],
    graph: MessageGraph,
    triples: Triples,
    pools: RelationPools,
    known: KnownTriples,
    config: TrainConfig,
    rng: np.random.Generator,
    device: torch.device,
    limit: int | None = None,
) -> RankingMetrics:
    """Full-neighborhood embeddings, then sampled filtered ranking (``evaluate.sampled_ranking``)."""
    text, categories = tensors
    embeddings = full_forward(model, text, categories, graph, device, max_block_edges=config.max_block_edges)
    score = embedding_scorer(model, embeddings)
    return sampled_ranking(score, triples, pools, known, rng, graph.num_relations, limit, config.eval_candidates, device)[1]


def save_checkpoint(path: Path, model: GATLinkPredictor, optimizer: torch.optim.Optimizer, epoch: int, config: TrainConfig, rng: np.random.Generator) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "model_config": model.config.to_dict(),
            "train_config": config.to_dict(),
            "numpy_rng_state": rng.bit_generator.state,
            "torch_rng_state": torch.get_rng_state(),
        },
        path,
    )


def latest_checkpoint(output_dir: Path) -> Path | None:
    found = sorted(output_dir.glob("checkpoint_epoch_*.pt"))
    return found[-1] if found else None


IGNORED_ON_RESUME = {"epochs", "checkpoint_every", "eval_every", "device", "output_dir", "max_block_edges"}
# Options added after the first runs, with what a run from before them did.
BEFORE_THE_OPTION = {"exclude_nodes": None, "eval_exclude_nodes": None, "encoder": "gat", "num_bases": 8, "negative_filter": "all"}


def check_resumable(saved: dict, current: TrainConfig) -> None:
    """Stop if the saved run differs from this one in anything that changes the model or data."""
    # A setting the saved run predates: what a run from before it did where that is recorded, else the setting's default.
    defaults = TrainConfig(inputs_dir=Path("."), output_dir=Path(".")).to_dict()
    then = defaults | BEFORE_THE_OPTION | saved["train_config"]
    differences = {key: (value, then.get(key)) for key, value in current.to_dict().items() if key not in IGNORED_ON_RESUME and then.get(key) != value}
    if differences:
        raise ValueError(f"Checkpoint config does not match this run (current, saved): {differences}")


def train(config: TrainConfig) -> dict:
    device = pick_device(config.device)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs(config.inputs_dir)
    known = KnownTriples.from_triples(list(inputs.triples.values()), inputs.num_nodes, inputs.num_relations)
    not_false, near_duplicates = negative_rules(inputs.triples, inputs.num_nodes, inputs.num_relations, config.negative_filter, config.never_false, config.near_duplicates)
    inputs = without_nodes(inputs, config.exclude_nodes)
    graph = build_message_graph(inputs.triples["train"], inputs.num_nodes, inputs.num_relations)
    pools = RelationPools.from_train(inputs.triples["train"], inputs.num_relations)
    # What is validated: the graph trained on, less the nodes validation alone leaves out. The model still hears from them.
    validated = without_nodes(inputs, config.eval_exclude_nodes)
    valid_pools = pools if config.eval_exclude_nodes is None else RelationPools.from_train(validated.triples["train"], inputs.num_relations)
    text = torch.from_numpy(inputs.text).to(device)
    categories = torch.from_numpy(inputs.categories).to(device)
    tensors = (text, categories)

    torch.manual_seed(config.seed)
    model = GATLinkPredictor(config.model_config(inputs.feature_dim, inputs.num_relations, inputs.num_nodes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    rng = np.random.default_rng(config.seed)

    start_epoch = 0
    resume_from = latest_checkpoint(config.output_dir)
    if resume_from is not None:
        saved = torch.load(resume_from, map_location=device, weights_only=False)
        check_resumable(saved, config)
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        rng.bit_generator.state = saved["numpy_rng_state"]
        torch.set_rng_state(saved["torch_rng_state"])
        start_epoch = saved["epoch"]
        print(f"Resuming from {resume_from.name} at epoch {start_epoch}", flush=True)

    log_path = config.output_dir / "metrics.jsonl"
    from cleangat.extract import code_version

    recorded = config.to_dict() | {"code_commit": code_version()}
    (config.output_dir / "config.json").write_text(json.dumps(recorded, indent=2) + "\n")
    summary = {}
    for epoch in range(start_epoch + 1, config.epochs + 1):
        summary = {"epoch": epoch, **train_epoch(model, optimizer, inputs, tensors, graph, pools, not_false, config, rng, device, near_duplicates)}
        if config.eval_every and epoch % config.eval_every == 0:
            metrics = evaluate_split(
                model, tensors, graph, validated.triples["valid"], valid_pools, known, config, rng, device, limit=config.eval_triples
            )
            summary["valid"] = metrics.to_dict()
        with open(log_path, "a") as log:
            log.write(json.dumps(summary) + "\n")
        valid = summary.get("valid", {})
        shown = {"valid_mrr": valid.get("mrr"), "valid_relation_mean_mrr": valid.get("relation_mean_mrr")}
        print(json.dumps({k: v for k, v in summary.items() if k != "valid"} | shown), flush=True)
        if config.checkpoint_every and epoch % config.checkpoint_every == 0:
            save_checkpoint(config.output_dir / CHECKPOINT_NAME.format(epoch=epoch), model, optimizer, epoch, config, rng)
    return summary


def add_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = TrainConfig(inputs_dir=Path("."), output_dir=Path("."))
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--num-negatives", type=int, default=defaults.num_negatives)
    parser.add_argument("--fanouts", type=int, nargs="*", default=defaults.fanouts, help="one per layer; none with --layers=0")
    parser.add_argument("--hidden", type=int, default=defaults.hidden)
    parser.add_argument("--heads", type=int, default=defaults.heads)
    parser.add_argument("--layers", type=int, default=defaults.layers)
    parser.add_argument("--no-residual", dest="residual", action="store_false")
    parser.add_argument("--no-layernorm", dest="layernorm", action="store_false")
    parser.add_argument("--encoder", choices=ENCODERS, default=defaults.encoder)
    parser.add_argument("--num-bases", type=int, default=defaults.num_bases, help="shared matrices per layer of the rgcn encoder")
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--checkpoint-every", type=int, default=defaults.checkpoint_every)
    parser.add_argument("--eval-every", type=int, default=defaults.eval_every)
    parser.add_argument("--eval-triples", type=int, default=defaults.eval_triples)
    parser.add_argument("--eval-candidates", type=int, default=defaults.eval_candidates)
    parser.add_argument("--max-block-edges", type=int, default=defaults.max_block_edges)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--max-batches-per-epoch", type=int, default=None)
    parser.add_argument("--exclude-nodes", type=Path, default=None, help="a .npy of node indices to leave out of training and validation")
    parser.add_argument("--eval-exclude-nodes", type=Path, default=None,
                        help="a .npy of node indices to leave out of the validation edges and their candidates; they are still trained on")
    parser.add_argument("--node-vectors", action="store_true", help="learn a vector for every node and add it to the model's input")
    parser.add_argument("--no-features", dest="features", action="store_false", help="do not read node text or categories; needs --node-vectors")
    parser.add_argument("--node-vector-init", choices=NODE_VECTOR_INITS, default=defaults.node_vector_init, help="how the vectors of --node-vectors start")
    parser.add_argument("--scorer", choices=SCORERS, default=defaults.scorer, help="distmult scores the encoder's vectors with a diagonal bilinear form per relation")
    parser.add_argument("--uniform-negatives", type=float, default=defaults.uniform_negatives,
                        help="share of negatives corrupted with a node drawn uniformly from all nodes instead of from the relation's own")


    add_negative_arguments(parser)


def add_negative_arguments(parser: argparse.ArgumentParser) -> None:
    """The options of ``negative_rules``, the same for every trainer."""
    parser.add_argument("--negative-filter", choices=NEGATIVE_FILTERS, default="train",
                        help="the edges never used as false ones: those of training, or of every split, which leaks the held-out edges")
    parser.add_argument("--never-false", type=Path, default=None, help="an .npz of further edges (src, rel, dst) never to use as false ones")
    parser.add_argument("--near-duplicates", type=Path, default=None, help="an .npy of node pairs (P, 2) never to swap for each other when making a false edge")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the GAT link predictor")
    add_arguments(parser)
    args = parser.parse_args(argv)
    if len(args.fanouts) != args.layers:
        raise ValueError(f"Need one fanout per layer: {args.layers} layers but fanouts {args.fanouts}")
    train(TrainConfig(**vars(args)))


if __name__ == "__main__":
    main()
