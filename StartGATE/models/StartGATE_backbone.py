"""Original GAT classes; explicit CDS masks and sample-specific window coordinates."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from typing import Optional,List,Sequence
import torch
from torch import nn,Tensor
import torch.nn.functional as F
from torch_geometric.utils import softmax

class MutationConditionedGATLayer(nn.Module):
    """Dynamic edge attention with separate center-in and center-out scores."""

    def __init__(self, hidden_dim: int = 128, heads: int = 4, dropout: float = 0.5,
                 asymmetric: bool = True, dynamic_scoring: bool = True):
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads")
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.asymmetric = asymmetric
        self.dynamic_scoring = dynamic_scoring
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        score_dim = self.head_dim * 4 + 4
        def scorer():
            if dynamic_scoring:
                return nn.Sequential(nn.Linear(score_dim, self.head_dim), nn.GELU(),
                                     nn.Linear(self.head_dim, 1, bias=False))
            return nn.Linear(score_dim, 1, bias=False)
        self.center_in_score = scorer()
        self.center_out_score = scorer() if asymmetric else self.center_in_score
        self.direction_embedding = nn.Embedding(3, 4)
        self.output = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_hidden, mutation_node, center_mask, message_gate=None):
        src, dst = edge_index
        q = self.query(x[dst]).view(-1, self.heads, self.head_dim)
        k = self.key(x[src]).view(-1, self.heads, self.head_dim)
        value = self.value(x[src]).view(-1, self.heads, self.head_dim)
        edge = edge_hidden.view(-1, self.heads, self.head_dim)
        mutation = mutation_node[src].view(-1, self.heads, self.head_dim)
        direction = torch.where(center_mask[dst], 0, torch.where(center_mask[src], 1, 2))
        direction_hidden = self.direction_embedding(direction).unsqueeze(1).expand(-1, self.heads, -1)
        score_input = torch.cat([q, k, edge, mutation, direction_hidden], dim=-1)
        inward = self.center_in_score(score_input).squeeze(-1)
        outward = self.center_out_score(score_input).squeeze(-1)
        logits = torch.where(center_mask[dst].unsqueeze(-1), inward, outward)
        weights = softmax(F.leaky_relu(logits, 0.2), dst)
        self.last_attention = weights.detach()
        self.last_attention_dst = dst.detach()
        messages = self.dropout(weights).unsqueeze(-1) * (value + edge)
        self.last_gate_applied = message_gate is not None
        if message_gate is not None:
            if message_gate.shape != messages.shape:
                raise ValueError("Message gate must match [edges, heads, head_dim]")
            if message_gate.device != messages.device or not torch.isfinite(message_gate).all():
                raise ValueError("Message gate must be finite and on the message device")
            messages = messages * message_gate
        aggregated = x.new_zeros(x.size(0), self.heads, self.head_dim)
        aggregated.index_add_(0, dst, messages)
        return self.norm(x + self.dropout(self.output(aggregated.reshape(-1, self.hidden_dim))))

class MutationCentricGAT(nn.Module):
    """Mutation-aware model used by the controlled screening variants."""

    def __init__(self, node_feature_dim: int, edge_feature_dim: int = 442,
                 hidden_dim: int = 128, num_layers: int = 2, heads: int = 4,
                 dropout: float = 0.5, num_classes: int = 2,
                 modality_dims: Optional[List[int]] = None,
                 use_mutation_identity: bool = True,
                 use_dynamic_attention: bool = True,
                 asymmetric: bool = True, multipath_readout: bool = True,
                 use_edge_features: bool = True, calm_dim: int = 768,
                 use_calm: bool = False, window_length: int = 126):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_mutation_identity = use_mutation_identity
        self.use_dynamic_attention = use_dynamic_attention
        self.multipath_readout = multipath_readout
        self.use_calm = use_calm and calm_dim > 0
        dims = [int(d) for d in (modality_dims or [node_feature_dim]) if int(d) > 0]
        if sum(dims) != node_feature_dim:
            raise ValueError("modality_dims must sum to node_feature_dim")
        self.modality_dims = dims
        self.modality_encoders = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden_dim), nn.GELU(), nn.Dropout(dropout))
            for d in dims
        ])
        self.modality_gate = nn.Linear(hidden_dim * len(dims), len(dims))
        self.role_embedding = nn.Embedding(3, hidden_dim)
        self.position_embedding = nn.Embedding(window_length, hidden_dim)
        self.center_projection = nn.Linear(1, hidden_dim, bias=False)
        self.allele_projection = nn.Linear(8, hidden_dim, bias=False)
        self.substitution_embedding = nn.Embedding(12, hidden_dim)
        self.identity_norm = nn.LayerNorm(hidden_dim)
        self.mutation_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)
        )
        self.edge_encoder = nn.Sequential(
            nn.LayerNorm(edge_feature_dim), nn.Linear(edge_feature_dim, hidden_dim), nn.GELU()
        )
        self.edge_gate = nn.Sequential(
            nn.LayerNorm(edge_feature_dim), nn.Linear(edge_feature_dim, hidden_dim), nn.Sigmoid()
        )
        self.use_edge_features = use_edge_features
        self.layers = nn.ModuleList([
            MutationConditionedGATLayer(
                hidden_dim, heads, dropout, asymmetric,
                dynamic_scoring=use_dynamic_attention,
            ) for _ in range(num_layers)
        ])
        self.context_key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.context_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        readout_dim = hidden_dim * 4 if multipath_readout else hidden_dim
        self.readout = nn.Sequential(
            nn.LayerNorm(readout_dim), nn.Linear(readout_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        if self.use_calm:
            self.calm_fusion = nn.Sequential(
                nn.LayerNorm(calm_dim), nn.Linear(calm_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)
            )
            self.calm_gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())
        self.classifier = nn.Linear(hidden_dim, num_classes)

    @staticmethod
    def _centers(batch, center_mask):
        if batch is None:
            return center_mask.nonzero(as_tuple=True)[0], center_mask.new_zeros(center_mask.numel(), dtype=torch.long)
        return center_mask.nonzero(as_tuple=True)[0], batch

    def forward(self, x, edge_index, edge_attr, batch=None, calm_emb=None,
                node_role=None, signed_position=None, center_mask=None,
                ref_one_hot=None, alt_one_hot=None, substitution_id=None,
                message_gate=None, classification=True, window_position=None, calm_mask=None,
                edge_valid=None, modality_mask=None):
        required = (node_role, signed_position, center_mask, ref_one_hot, alt_one_hot, substitution_id)
        if any(value is None for value in required):
            raise ValueError("MutationCentricGAT requires all mutation identity graph attributes")
        chunks = torch.split(x, self.modality_dims, dim=-1)
        if modality_mask is None:
            modality_mask = torch.ones(len(self.modality_dims), dtype=torch.bool, device=x.device)
        else:
            if modality_mask.shape != (len(self.modality_dims),):
                raise ValueError("modality_mask must match the modality count")
            modality_mask = modality_mask.to(device=x.device, dtype=torch.bool)
        encoded = [encoder(chunk) if modality_mask[index]
                   else x.new_zeros(x.size(0), self.hidden_dim)
                   for index, (encoder, chunk) in enumerate(zip(self.modality_encoders, chunks))]
        if calm_mask is None or window_position is None or edge_valid is None:
            raise ValueError('Explicit biological masks and positions are required')
        encoded[-1] = encoded[-1] * calm_mask.unsqueeze(-1)
        gate_logits = self.modality_gate(torch.cat(encoded, dim=-1))
        gate_logits = gate_logits.masked_fill(~modality_mask.view(1, -1), float('-inf'))
        gate_logits = gate_logits.masked_fill(torch.stack([torch.zeros_like(calm_mask), torch.zeros_like(calm_mask), ~calm_mask],dim=-1), float('-inf'))
        if bool(modality_mask.any()):
            weights = torch.softmax(gate_logits, dim=-1)
            hidden = torch.sum(torch.stack(encoded, dim=1) * weights.unsqueeze(-1), dim=1)
        else:
            hidden = x.new_zeros(x.size(0), self.hidden_dim)
        center_indices, node_batch = self._centers(batch, center_mask.bool())
        graph_count = center_indices.numel()
        if graph_count == 0:
            raise ValueError("Each graph must contain one center node")
        substitution = substitution_id.clamp_min(0)
        structural_identity = (self.role_embedding(node_role)
                               + self.position_embedding(window_position)
                               + self.center_projection(center_mask.to(hidden.dtype).unsqueeze(-1)))
        mutation_identity = (self.allele_projection(torch.cat([ref_one_hot, alt_one_hot], dim=-1))
                             + self.substitution_embedding(substitution) * center_mask.unsqueeze(-1))
        if self.use_mutation_identity:
            hidden = self.identity_norm(hidden + structural_identity + mutation_identity)
            center_alleles = torch.cat([ref_one_hot[center_indices], alt_one_hot[center_indices]], dim=-1)
            mutation_graph = self.mutation_encoder(torch.cat([
                self.allele_projection(center_alleles), self.substitution_embedding(substitution[center_indices])
            ], dim=-1))
        else:
            hidden = self.identity_norm(hidden + structural_identity)
            mutation_graph = hidden.new_zeros(graph_count, self.hidden_dim)
        mutation_node = mutation_graph[node_batch]
        center_input = hidden[center_indices]
        if self.use_edge_features:
            edge_hidden = self.edge_encoder(edge_attr) * self.edge_gate(edge_attr) * edge_valid.unsqueeze(-1)
        else:
            edge_hidden = hidden.new_zeros(edge_index.size(1), self.hidden_dim)
        if message_gate is not None and len(self.layers) != 2:
            raise ValueError("Message gating requires the approved two-layer backbone")
        for layer_index, layer in enumerate(self.layers):
            hidden = layer(hidden, edge_index, edge_hidden, mutation_node, center_mask.bool(),
                           message_gate=message_gate if layer_index == 1 else None)
        center_updated = hidden[center_indices]
        if self.multipath_readout:
            query = self.context_query(center_updated)[node_batch]
            context_logits = (query * self.context_key(hidden)).sum(-1) / (self.hidden_dim ** 0.5)
            context_logits = context_logits.masked_fill(center_mask.bool(), -1e9)
            context_weights = softmax(context_logits, node_batch)
            context = hidden.new_zeros(graph_count, self.hidden_dim)
            context.index_add_(0, node_batch, context_weights.unsqueeze(-1) * hidden)
            graph_embedding = self.readout(torch.cat([
                center_input, center_updated, center_updated - center_input, context
            ], dim=-1))
        else:
            graph_embedding = self.readout(center_updated)
        if self.use_calm and calm_emb is not None:
            calm_emb = calm_emb.to(graph_embedding.device, graph_embedding.dtype)
            calm_hidden = self.calm_fusion(calm_emb.view(graph_count, -1))
            calm_weight = self.calm_gate(torch.cat([graph_embedding, calm_hidden], dim=-1))
            graph_embedding = calm_weight * graph_embedding + (1.0 - calm_weight) * calm_hidden
        result = {"node_embeddings": hidden, "graph_embedding": graph_embedding}
        if classification:
            result["classification"] = self.classifier(graph_embedding)
        return result

class AnnotationConditioner(nn.Module):
    """Generate per-sample affine residuals for each node-feature modality.

    The final heads are zero initialized, so a newly constructed conditioner
    returns the input unchanged.  ``batch`` maps each node to its graph and
    therefore selects the appropriate annotation-conditioned parameters.
    """

    def __init__(
        self,
        modality_dims: Sequence[int],
        annotation_dim: int = 29,
        hidden_dim: int = 64,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        dims = tuple(int(value) for value in modality_dims)
        if not dims or any(value <= 0 for value in dims):
            raise ValueError("modality_dims must contain positive dimensions")
        self.modality_dims = dims
        self.annotation_dim = int(annotation_dim)
        self.encoder = nn.Sequential(
            nn.LayerNorm(self.annotation_dim),
            nn.Linear(self.annotation_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.heads = nn.ModuleList(
            [nn.Linear(hidden_dim, 2 * dim) for dim in self.modality_dims]
        )
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def _prepare_annotation(self, annotation: Tensor, graph_count: int, dtype, device) -> Tensor:
        if annotation.dim() == 1:
            annotation = annotation.view(1, -1)
        if annotation.dim() != 2 or annotation.shape[1] != self.annotation_dim:
            raise ValueError(
                "annotation_features must have shape [graphs, annotation_dim]"
            )
        if annotation.shape[0] != graph_count:
            raise ValueError(
                f"annotation graph count {annotation.shape[0]} != {graph_count}"
            )
        annotation = annotation.to(device=device, dtype=dtype)
        if not torch.isfinite(annotation).all():
            raise ValueError("annotation_features contain nonfinite values")
        return annotation

    def forward(self, x: Tensor, annotation: Tensor, batch: Optional[Tensor] = None) -> Tensor:
        if x.dim() != 2 or x.shape[1] != sum(self.modality_dims):
            raise ValueError("node feature shape does not match modality_dims")
        if batch is None:
            node_batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
            graph_count = 1
        else:
            if batch.dim() != 1 or batch.shape[0] != x.shape[0] or batch.numel() == 0:
                raise ValueError("batch must map every node to a graph")
            node_batch = batch.to(device=x.device, dtype=torch.long)
            if int(node_batch.min()) < 0:
                raise ValueError("batch graph indices must be nonnegative")
            graph_count = int(node_batch.max().item()) + 1
        annotation = self._prepare_annotation(annotation, graph_count, x.dtype, x.device)
        condition = self.encoder(annotation)
        corrected: List[Tensor] = []
        start = 0
        for dim, head in zip(self.modality_dims, self.heads):
            stop = start + dim
            chunk = x[:, start:stop]
            scale, bias = head(condition).chunk(2, dim=-1)
            scale = 0.1 * torch.tanh(scale)[node_batch]
            bias = bias[node_batch]
            corrected.append(chunk * (1.0 + scale) + bias)
            start = stop
        return torch.cat(corrected, dim=-1)
