"""Pure-PyTorch molecular and mixture encoders (POM, TasteNet, CheMix)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from llmtaste.chemistry.featurizer import ATOM_FEAT_DIM, BOND_FEAT_DIM, BatchedMolGraph
from llmtaste.schema import AROMA_DIM, TASTE_DIM


def _segment_mean(x: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
    out = x.new_zeros((num_graphs, x.size(-1)))
    out.index_add_(0, batch, x)
    counts = x.new_zeros((num_graphs, 1))
    counts.index_add_(0, batch, torch.ones((x.size(0), 1), device=x.device, dtype=x.dtype))
    return out / counts.clamp_min(1.0)


def _segment_attention_pool(
    x: torch.Tensor,
    logits: torch.Tensor,
    batch: torch.Tensor,
    num_graphs: int,
) -> torch.Tensor:
    """Numerically stable per-graph softmax pooling compatible with CPU/CUDA/MPS."""
    # Clamp logits in float32 to prevent overflow/underflow without scatter_reduce ops.
    weights = torch.exp(logits.float().clamp(-20.0, 20.0))
    denom = weights.new_zeros((num_graphs, 1))
    denom.index_add_(0, batch, weights)
    norm_w = (weights / denom[batch].clamp_min(1e-8)).to(x.dtype)
    out = x.new_zeros((num_graphs, x.size(-1)))
    out.index_add_(0, batch, x * norm_w)
    return out


class EdgeMPNNLayer(nn.Module):
    """Edge-conditioned message passing layer with gated residual update."""

    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update_norm = nn.LayerNorm(hidden_dim)
        self.gate_proj = nn.Linear(hidden_dim * 2, hidden_dim * 2)
        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_h: torch.Tensor,
    ) -> torch.Tensor:
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            msg_in = torch.cat([h[src], h[dst], edge_h], dim=-1)
            msg = self.msg_mlp(msg_in)
            agg = h.new_zeros(h.shape)
            agg.index_add_(0, dst, msg)
            deg = h.new_zeros((h.size(0), 1))
            deg.index_add_(0, dst, torch.ones((dst.size(0), 1), device=h.device, dtype=h.dtype))
            agg = agg / deg.clamp_min(1.0)
        else:
            agg = torch.zeros_like(h)

        # Gated residual update (AMP/bf16/MPS safe alternative to GRUCell).
        gate_raw, cand = self.gate_proj(torch.cat([h, agg], dim=-1)).chunk(2, dim=-1)
        gate = torch.sigmoid(gate_raw)
        h = self.update_norm(h + self.dropout(gate * torch.tanh(cand)))
        h = h + self.dropout(self.ffn(h))
        return h


class MolecularMPNN(nn.Module):
    """Edge-conditioned MPNN mapping molecular graphs to L2-normalized embeddings."""

    def __init__(
        self,
        atom_dim: int = ATOM_FEAT_DIM,
        bond_dim: int = BOND_FEAT_DIM,
        hidden_dim: int = 256,
        edge_dim: int = 64,
        num_layers: int = 4,
        embed_dim: int = AROMA_DIM,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim
        self.node_in = nn.Sequential(
            nn.Linear(atom_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.edge_in = nn.Sequential(
            nn.Linear(bond_dim, edge_dim),
            nn.LayerNorm(edge_dim),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList(
            [EdgeMPNNLayer(hidden_dim, edge_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.attn_score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, g: BatchedMolGraph) -> torch.Tensor:
        h = self.node_in(g.node_x)
        edge_h = self.edge_in(g.edge_attr) if g.edge_attr.size(0) > 0 else g.edge_attr.new_zeros((0, 64))
        for layer in self.layers:
            h = layer(h, g.edge_index, edge_h)
        attn_pool = _segment_attention_pool(h, self.attn_score(h), g.batch, g.num_graphs)
        mean_pool = _segment_mean(h, g.batch, g.num_graphs)
        z = self.readout(torch.cat([attn_pool, mean_pool], dim=-1))
        return F.normalize(z, p=2, dim=-1, eps=1e-8)


class POMModel(nn.Module):
    """Principal Odor Map model: 256D L2-normalized aroma space + 138D descriptor head."""

    def __init__(
        self,
        num_descriptors: int = 138,
        hidden_dim: int = 256,
        num_layers: int = 4,
        embed_dim: int = AROMA_DIM,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.config = {
            "num_descriptors": num_descriptors,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "embed_dim": embed_dim,
            "dropout": dropout,
        }
        self.backbone = MolecularMPNN(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            embed_dim=embed_dim,
            dropout=dropout,
        )
        # Learnable scale since z is L2-normalized on the unit hypersphere.
        self.logit_scale = nn.Parameter(torch.tensor(8.0))
        self.head = nn.Linear(embed_dim, num_descriptors)

    def encode(self, g: BatchedMolGraph) -> torch.Tensor:
        return self.backbone(g)

    def decode_logits(self, z: torch.Tensor) -> torch.Tensor:
        scale = self.logit_scale.clamp(1.0, 30.0)
        return self.head(F.normalize(z, p=2, dim=-1, eps=1e-8) * scale)

    def forward(self, g: BatchedMolGraph) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(g)
        logits = self.decode_logits(z)
        return logits, z


class TasteModel(nn.Module):
    """Non-volatile basic taste predictor: SMILES -> 8D taste logits."""

    def __init__(
        self,
        num_tastes: int = TASTE_DIM,
        hidden_dim: int = 256,
        num_layers: int = 4,
        embed_dim: int = AROMA_DIM,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.config = {
            "num_tastes": num_tastes,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "embed_dim": embed_dim,
            "dropout": dropout,
        }
        self.backbone = MolecularMPNN(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            embed_dim=embed_dim,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_tastes),
        )

    def load_pom_backbone(self, pom_model: POMModel) -> None:
        """Initialize molecular backbone weights from a pretrained POMModel."""
        self.backbone.load_state_dict(pom_model.backbone.state_dict(), strict=True)

    def forward(self, g: BatchedMolGraph) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.backbone(g)
        logits = self.head(z)
        return logits, z


class CheMixEncoder(nn.Module):
    """Permutation-invariant Set-Attention encoder fusing a molecule set into 256D."""

    def __init__(
        self,
        embed_dim: int = AROMA_DIM,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.config = {
            "embed_dim": embed_dim,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "dropout": dropout,
        }
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.seed = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pma = nn.MultiheadAttention(embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
        )
        # Zero-init final projection so CheMix starts as exact weighted POM mean
        # (preserving single-molecule POM coordinate alignment for decoding/NNLS).
        nn.init.zeros_(self.out_proj[1].weight)
        nn.init.zeros_(self.out_proj[1].bias)
        self.mix_alpha = nn.Parameter(torch.tensor(-1.5))

    def forward(
        self,
        mol_embeds: torch.Tensor,
        valid_mask: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            mol_embeds: (B, M, D) L2-normalized per-molecule embeddings.
            valid_mask: (B, M) bool tensor, True for valid molecules, False for padding.
            weights: Optional (B, M) non-negative relative weights.
        Returns:
            (B, D) L2-normalized mixture embedding.
        """
        bsz, seq_len, _ = mol_embeds.shape
        valid_f = valid_mask.to(mol_embeds.dtype)
        if weights is None:
            w = valid_f
        else:
            w = weights.to(mol_embeds.dtype).clamp_min(0.0) * valid_f
        w_sum = w.sum(dim=1, keepdim=True).clamp_min(1e-8)
        w_norm = w / w_sum

        # Baseline weighted mean embedding.
        base_mean = torch.bmm(w_norm.unsqueeze(1), mol_embeds).squeeze(1)

        # Guard against any all-padding row before calling attention.
        empty_rows = ~valid_mask.any(dim=1)
        safe_mask = valid_mask.clone()
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True

        x = mol_embeds * valid_f.unsqueeze(-1)
        x = self.norm(self.encoder(x, src_key_padding_mask=~safe_mask))

        # Inject concentration/IDF weights directly as additive log-weight attention bias
        # (zero extra untrained parameters; degrades smoothly for arbitrary weights).
        log_w = torch.log(w_norm.clamp_min(1e-6))
        attn_bias = log_w.masked_fill(~safe_mask, -1e9)
        attn_bias = attn_bias.unsqueeze(1).repeat_interleave(self.pma.num_heads, dim=0)

        query = self.seed.expand(bsz, 1, -1)
        pooled, _ = self.pma(query, x, x, attn_mask=attn_bias, need_weights=False)
        pooled = self.out_proj(pooled.squeeze(1))

        # Cap nonlinear residual at 0.25 so large mixtures never drift off the POM manifold.
        alpha = 0.25 * torch.sigmoid(self.mix_alpha)
        out = base_mean + alpha * pooled
        if empty_rows.any():
            out = torch.where(empty_rows.unsqueeze(-1), torch.zeros_like(out), out)
        return F.normalize(out, p=2, dim=-1, eps=1e-8)


class CheMixSimilarityModel(nn.Module):
    """Wraps CheMixEncoder to predict pairwise human olfactory dissimilarity in [0, 1]."""

    def __init__(self, encoder: CheMixEncoder | None = None) -> None:
        super().__init__()
        self.encoder = encoder if encoder is not None else CheMixEncoder()
        # Calibrate cosine distance -> experimental dissimilarity scale [0, 1].
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        embeds_a: torch.Tensor,
        mask_a: torch.Tensor,
        embeds_b: torch.Tensor,
        mask_b: torch.Tensor,
    ) -> torch.Tensor:
        za = self.encoder(embeds_a, mask_a)
        zb = self.encoder(embeds_b, mask_b)
        cos_dist = 1.0 - (za * zb).sum(dim=-1)
        return torch.sigmoid(self.scale * (cos_dist - 0.5) * 4.0 + self.bias)
