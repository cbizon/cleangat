"""GAT link predictor whose layers read edge types.

Layer (TypedGATv2Conv), for a message edge j -> i of type t, per head:
  - attention logit: ``a . LeakyReLU(W_src x_j + W_dst x_i + E_att[t])``
  - message: ``W_src x_j + E_msg[t]``
  - output: attention-weighted sum of messages (softmax over i's incoming
    edges), heads concatenated, plus a bias.
PyG's GATv2Conv uses edge features only in the attention logit. Adding the
type to the message lets a channel tell an inhibitor neighbor from an agonist
neighbor directly, not only through which head attends to it.

Encoder, with ``residual`` and ``layernorm`` as flags so the two variants
differ in nothing else:
  - ``h_0 = W_in [SapBERT ; category multi-hot]`` (linear, both variants)
  - per layer: ``z = conv(h)``; ``z = LayerNorm(z)`` if layernorm;
    ``h = h + ELU(z)`` if residual, else ``h = ELU(z)``.
The unit read out for interpretability is ``z`` (before ELU, after LayerNorm
when it's on): the layer's own computation, from which ELU(z) is exact.
ELU rather than ReLU, so negative values reach the next layer and a
channel's negative pole means something to the model.

Scorer: an MLP over ``[h_s ; h_o ; relation embedding]``; asymmetric, and it
scores the forward edge types only.

``scorer="distmult"`` swaps that for DistMult's score over the same final
vectors: ``sum_d h_s[d] * w_r[d] * h_o[d]``, one weight vector ``w_r`` of the
encoder's width per relation and no other parameter. It is symmetric in the
two nodes. With it the model differs from ``cleangat.kge``'s DistMult only in
where a node's vector comes from, which is what it is there to test.

``encoder="rgcn"`` swaps the layer for a relational GCN (TypedRGCNConv) and
changes nothing else: same inputs, same residual and LayerNorm flags, same
scorer. It is there to ask whether a result is the GAT's or any such
encoder's. Against the GAT layer it has no attention, so every neighbour of
one type counts equally, and a type transforms a message with its own matrix
instead of shifting it by a vector.

``layers=0`` leaves no encoder at all: the scorer over a linear projection
of each node's own inputs. With the usual inputs that is a model of text and
category alone; with node2vec vectors as the inputs (``cleangat.node2vec``)
it is node2vec with this scorer.
"""

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import softmax


ENCODERS = ("gat", "rgcn")
SCORERS = ("mlp", "distmult")
# "normal" is a standard normal draw per number, PyTorch's default for an embedding. "xavier" is what PyTorch Geometric's DistMult
# and RotatE use: uniform within sqrt(6 / (nodes + width)), which for ROBOKOP is 400 times smaller.
NODE_VECTOR_INITS = ("normal", "xavier")


@dataclass(frozen=True)
class ModelConfig:
    in_dim: int
    num_relations: int  # forward edge types R; layers see 2R + 1 message types
    hidden: int = 256
    heads: int = 4
    layers: int = 3
    residual: bool = True
    layernorm: bool = True
    rel_dim: int = 32
    scorer_hidden: int = 256
    encoder: str = "gat"  # or "rgcn"
    num_bases: int = 8  # rgcn only
    node_vectors: int = 0  # a learned vector for each of this many nodes, added to the input; 0 for none
    features: bool = True  # whether the node's own features (text, categories) are read
    scorer: str = "mlp"  # or "distmult"
    node_vector_init: str = "normal"  # or "xavier": how the learned node vectors start

    def __post_init__(self):
        if self.node_vector_init not in NODE_VECTOR_INITS:
            raise ValueError(f"Unknown node_vector_init {self.node_vector_init!r}; expected one of {NODE_VECTOR_INITS}")
        if self.scorer not in SCORERS:
            raise ValueError(f"Unknown scorer {self.scorer!r}; expected one of {SCORERS}")
        if self.encoder not in ENCODERS:
            raise ValueError(f"Unknown encoder {self.encoder!r}; expected one of {ENCODERS}")
        if self.encoder == "gat" and self.hidden % self.heads:
            raise ValueError(f"hidden ({self.hidden}) must be divisible by heads ({self.heads})")
        if not self.features and not self.node_vectors:
            raise ValueError("A model needs node features, learned node vectors, or both")

    @property
    def num_message_types(self) -> int:
        return 2 * self.num_relations + 1

    def to_dict(self) -> dict:
        return asdict(self)


class TypedGATv2Conv(nn.Module):
    def __init__(self, dim: int, heads: int, num_edge_types: int, negative_slope: float = 0.2):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.negative_slope = negative_slope
        self.lin_src = nn.Linear(dim, dim, bias=False)
        self.lin_dst = nn.Linear(dim, dim, bias=False)
        self.type_att = nn.Embedding(num_edge_types, dim)
        self.type_msg = nn.Embedding(num_edge_types, dim)
        self.att = nn.Parameter(torch.empty(heads, self.head_dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        nn.init.xavier_uniform_(self.lin_src.weight)
        nn.init.xavier_uniform_(self.lin_dst.weight)
        nn.init.normal_(self.type_att.weight, std=0.1)
        nn.init.normal_(self.type_msg.weight, std=0.1)
        nn.init.xavier_uniform_(self.att)

    def project_src(self, x_src: torch.Tensor) -> torch.Tensor:
        """``W_src x`` for every source node; reusable across destination blocks."""
        return self.lin_src(x_src)

    def forward(
        self,
        x_src: torch.Tensor,
        x_dst: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_type: torch.Tensor,
        return_attention: bool = False,
        src_projected: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Aggregate messages into the ``len(x_dst)`` destination nodes.

        ``src`` indexes ``x_src`` and ``dst`` indexes ``x_dst``. Passing the
        same tensor for both is the usual whole-graph case; full-graph
        inference passes a block of destinations to bound memory, and reuses
        one ``src_projected`` (``project_src(x_src)``) across its blocks.
        """
        heads, head_dim = self.heads, self.head_dim
        h_src = self.project_src(x_src) if src_projected is None else src_projected
        h_dst = self.lin_dst(x_dst)
        message = h_src[src] + self.type_msg(edge_type)
        gate = F.leaky_relu(h_src[src] + h_dst[dst] + self.type_att(edge_type), self.negative_slope)
        logits = (gate.view(-1, heads, head_dim) * self.att).sum(-1)
        alpha = softmax(logits, dst, num_nodes=x_dst.shape[0])
        weighted = message.view(-1, heads, head_dim) * alpha.unsqueeze(-1)
        out = torch.zeros(x_dst.shape[0], heads, head_dim, dtype=weighted.dtype, device=weighted.device)
        out.index_add_(0, dst, weighted)
        out = out.view(x_dst.shape[0], -1) + self.bias
        return (out, alpha) if return_attention else out


class TypedRGCNConv(nn.Module):
    """Relational GCN layer (Schlichtkrull et al. 2018) with basis decomposition.

    For a message edge j -> i of type t: the message is ``W_t x_j`` with
    ``W_t = sum_b coefficients[t, b] * bases[b]``, and i's output is the sum
    over types of the mean message of each type, plus a bias. The self-loop
    is one more type, so it plays the part of the paper's ``W_0``.

    A full matrix per type would be 415 x 256 x 256 weights a layer; the
    bases share them. Messages are averaged per (destination, type) before
    any matrix is applied, so the cost of a basis grows with the number of
    such pairs and of destinations, not with the number of edges.

    Takes the same arguments as TypedGATv2Conv so the encoder and full-graph
    inference can use either.
    """

    def __init__(self, dim: int, num_edge_types: int, num_bases: int):
        super().__init__()
        self.num_edge_types = num_edge_types
        self.bases = nn.Parameter(torch.empty(num_bases, dim, dim))
        self.coefficients = nn.Parameter(torch.empty(num_edge_types, num_bases))
        self.bias = nn.Parameter(torch.zeros(dim))
        for basis in self.bases:
            nn.init.xavier_uniform_(basis)
        nn.init.xavier_uniform_(self.coefficients)

    def project_src(self, x_src: torch.Tensor) -> torch.Tensor:
        """Nothing to precompute per source: the matrices are applied after aggregation."""
        return x_src

    def forward(
        self,
        x_src: torch.Tensor,
        x_dst: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_type: torch.Tensor,
        src_projected: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Aggregate messages into the ``len(x_dst)`` destination nodes; ``x_dst`` gives only their number."""
        num_dst, dim = x_dst.shape[0], x_src.shape[1]
        pairs, pair_of_edge, size = torch.unique(dst * self.num_edge_types + edge_type, return_inverse=True, return_counts=True)
        mean = torch.zeros(len(pairs), dim, dtype=x_src.dtype, device=x_src.device)
        mean.index_add_(0, pair_of_edge, x_src[src])
        mean = mean / size.unsqueeze(-1)
        pair_dst = torch.div(pairs, self.num_edge_types, rounding_mode="floor")
        weights = self.coefficients[pairs % self.num_edge_types]
        out = self.bias.expand(num_dst, dim)
        for b, basis in enumerate(self.bases):
            mixed = torch.zeros(num_dst, dim, dtype=x_src.dtype, device=x_src.device)
            mixed.index_add_(0, pair_dst, mean * weights[:, b : b + 1])
            out = out + mixed @ basis
        return out


class GATLinkPredictor(nn.Module):
    """Encoder and scorer. The name is from when the GAT was the only encoder; see ``ModelConfig.encoder``."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        # h_0 is the projected features, a learned vector per node, or their sum.
        self.input_proj = nn.Linear(config.in_dim, config.hidden) if config.features else None
        self.node_emb = nn.Embedding(config.node_vectors, config.hidden) if config.node_vectors else None
        if self.node_emb is not None and config.node_vector_init == "xavier":
            nn.init.xavier_uniform_(self.node_emb.weight)
        if config.encoder == "gat":
            layers = (TypedGATv2Conv(config.hidden, config.heads, config.num_message_types) for _ in range(config.layers))
        else:
            layers = (TypedRGCNConv(config.hidden, config.num_message_types, config.num_bases) for _ in range(config.layers))
        self.convs = nn.ModuleList(layers)
        self.norms = nn.ModuleList(nn.LayerNorm(config.hidden) for _ in range(config.layers)) if config.layernorm else None
        if config.scorer == "distmult":
            self.rel_emb = nn.Embedding(config.num_relations, config.hidden)
            # Small, so the first logits are near zero whatever the size of the node vectors, as in a DistMult started from small vectors.
            nn.init.normal_(self.rel_emb.weight, std=1.0 / config.hidden)
            self.scorer = None
        else:
            self.rel_emb = nn.Embedding(config.num_relations, config.rel_dim)
            self.scorer = nn.Sequential(
                nn.Linear(2 * config.hidden + config.rel_dim, config.scorer_hidden),
                nn.ELU(),
                nn.Linear(config.scorer_hidden, 1),
            )

    def pre_activation(self, layer: int, conv_out: torch.Tensor) -> torch.Tensor:
        """The unit values ``z`` for ``layer`` (0-based) from its conv output."""
        return self.norms[layer](conv_out) if self.norms is not None else conv_out

    def update(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Next hidden state from the current one and this layer's ``z``."""
        a = F.elu(z)
        return h + a if self.config.residual else a

    @property
    def dtype(self) -> torch.dtype:
        return self.rel_emb.weight.dtype

    def initial_state(self, x: torch.Tensor | None, node_ids: torch.Tensor | None = None) -> torch.Tensor:
        """``h_0``: what a node is before any layer reads its neighbours.

        ``x`` is the node's features and ``node_ids`` its index in the whole
        graph, which picks out its learned vector. Each is needed exactly
        when the model was built to use it.
        """
        if self.node_emb is not None and node_ids is None:
            raise ValueError("This model has a learned vector per node: pass node_ids")
        parts = []
        if self.input_proj is not None:
            parts.append(self.input_proj(x))
        if self.node_emb is not None:
            parts.append(self.node_emb(node_ids))
        return parts[0] if len(parts) == 1 else parts[0] + parts[1]

    def encode(
        self,
        x: torch.Tensor | None,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_type: torch.Tensor,
        record: list[torch.Tensor] | None = None,
        node_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Final-layer embeddings for every node of a (sub)graph.

        If ``record`` is a list, it receives ``h_0`` and then ``z`` for each layer.
        """
        h = self.initial_state(x, node_ids)
        if record is not None:
            record.append(h)
        for layer, conv in enumerate(self.convs):
            z = self.pre_activation(layer, conv(h, h, src, dst, edge_type))
            if record is not None:
                record.append(z)
            h = self.update(h, z)
        return h

    def score(self, h_src: torch.Tensor, h_dst: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
        """Logit that ``src -rel-> dst`` is a true edge."""
        return self.score_projected(*self.project_for_scoring(h_src, h_dst), rel)

    def project_for_scoring(self, h_src: torch.Tensor, h_dst: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The scorer's first layer applied to each side separately.

        The first layer is linear in ``[h_s ; h_o ; rel]``, so it splits into
        one term per side. Projecting every node once and then adding pairs
        scores millions of candidate edges for the cost of one matrix product
        per node, which is what ranking under many interventions needs.

        DistMult's score has no such layer: the vectors are returned as they
        are, and ``score_projected`` multiplies them.
        """
        if self.scorer is None:
            return h_src, h_dst
        weight = self.scorer[0].weight
        hidden = self.config.hidden
        return h_src @ weight[:, :hidden].T, h_dst @ weight[:, hidden : 2 * hidden].T

    def score_projected(self, src_part: torch.Tensor, dst_part: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
        """Logits from ``project_for_scoring`` outputs, row-aligned with ``rel``."""
        if self.scorer is None:
            return (src_part * self.rel_emb(rel) * dst_part).sum(-1)
        first = self.scorer[0]
        rel_part = self.rel_emb(rel) @ first.weight[:, 2 * self.config.hidden :].T + first.bias
        return self.scorer[2](F.elu(src_part + dst_part + rel_part)).squeeze(-1)


def node_features(
    text: torch.Tensor, categories: torch.Tensor, index: torch.Tensor | None = None, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """[SapBERT ; category multi-hot] rows, optionally for ``index`` only."""
    if index is not None:
        text, categories = text[index], categories[index]
    return torch.cat([text.to(dtype), categories.to(dtype)], dim=-1)
