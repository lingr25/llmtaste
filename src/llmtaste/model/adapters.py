"""TasteEncoder (270D -> K soft tokens) and TasteDecoder (hidden -> 270D) modules."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from llmtaste.schema import (
    AROMA_DIM,
    AROMA_SLICE,
    DEFAULT_TASTE_SOFT_TOKENS,
    NUM_SEGMENTS,
    TASTE_DIM,
    TASTE_SLICE,
    TEXTURE_DIM,
    TEXTURE_SLICE,
)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class FourierScalarEncoding(nn.Module):
    """Sin/cos multi-frequency encoding for low-dim scalars in [0, 1]."""

    def __init__(self, num_freqs: int = 4) -> None:
        super().__init__()
        freqs = torch.tensor([2.0**i * math.pi for i in range(num_freqs)], dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=False)
        self.out_multiplier = 1 + 2 * num_freqs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., D)
        proj = x.unsqueeze(-1) * self.freqs.to(device=x.device, dtype=x.dtype)
        return torch.cat([x, torch.sin(proj).flatten(-2), torch.cos(proj).flatten(-2)], dim=-1)


def _split_token_slots(num_soft_tokens: int) -> tuple[int, int, int]:
    """Partition K soft tokens into dedicated (aroma, basic_taste, texture) slots."""
    if num_soft_tokens < 3:
        raise ValueError(f"num_soft_tokens must be >= 3 for slot-factored TasteEncoder, got {num_soft_tokens}")
    if num_soft_tokens == 8:
        return (4, 2, 2)
    n_taste = max(1, num_soft_tokens // 4)
    n_texture = max(1, num_soft_tokens // 4)
    n_aroma = num_soft_tokens - n_taste - n_texture
    return (n_aroma, n_taste, n_texture)


class TasteEncoder(nn.Module):
    """Slot-factored encoder mapping 270D UnifiedFlavorVector + 3D mask into K LLM soft tokens.

    Tokens are physically partitioned into dedicated (aroma, basic_taste, texture) slots so
    perturbing sweetness/temperature/carbonation mathematically cannot leak into aroma tokens
    and vice versa.
    """

    def __init__(
        self,
        hidden_size: int,
        num_soft_tokens: int = DEFAULT_TASTE_SOFT_TOKENS,
        num_freqs: int = 4,
        dropout: float = 0.1,
        init_scale: float = 0.02,
        aroma_noise_std: float = 0.03,
        scalar_noise_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_soft_tokens = num_soft_tokens
        self.n_aroma, self.n_taste, self.n_texture = _split_token_slots(num_soft_tokens)
        self.aroma_noise_std = float(aroma_noise_std)
        self.scalar_noise_std = float(scalar_noise_std)
        self.config = {
            "architecture": "slot_factored_v3",
            "hidden_size": hidden_size,
            "num_soft_tokens": num_soft_tokens,
            "slots": [self.n_aroma, self.n_taste, self.n_texture],
            "num_freqs": num_freqs,
            "dropout": dropout,
            "init_scale": init_scale,
            "aroma_noise_std": self.aroma_noise_std,
            "scalar_noise_std": self.scalar_noise_std,
        }

        # Learned missing-segment embeddings so absent texture/taste never mimics "0.0".
        self.missing_aroma = nn.Parameter(torch.zeros(AROMA_DIM))
        self.missing_taste = nn.Parameter(torch.full((TASTE_DIM,), 0.5))
        self.missing_texture = nn.Parameter(torch.full((TEXTURE_DIM,), 0.5))

        self.fourier = FourierScalarEncoding(num_freqs=num_freqs)
        taste_in_dim = TASTE_DIM * self.fourier.out_multiplier + 1
        texture_in_dim = TEXTURE_DIM * self.fourier.out_multiplier + 1

        aroma_mid = min(max(hidden_size // 4, 256), 640)
        scalar_mid = min(max(hidden_size // 8, 192), 384)

        self.aroma_net = nn.Sequential(
            nn.Linear(AROMA_DIM + 1, aroma_mid),
            nn.LayerNorm(aroma_mid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(aroma_mid, self.n_aroma * hidden_size),
        )
        self.taste_net = nn.Sequential(
            nn.Linear(taste_in_dim, scalar_mid),
            nn.LayerNorm(scalar_mid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(scalar_mid, self.n_taste * hidden_size),
        )
        self.texture_net = nn.Sequential(
            nn.Linear(texture_in_dim, scalar_mid),
            nn.LayerNorm(scalar_mid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(scalar_mid, self.n_texture * hidden_size),
        )

        self.out_norm = RMSNorm(hidden_size)
        self.output_scale = nn.Parameter(torch.tensor(float(init_scale)))

    def set_output_scale(self, rms: float) -> None:
        with torch.no_grad():
            self.output_scale.fill_(float(rms))

    def forward(self, taste_vecs: torch.Tensor, segment_masks: torch.Tensor) -> torch.Tensor:
        """
        Args:
            taste_vecs: (N, 270) float tensor.
            segment_masks: (N, 3) float/bool tensor [has_aroma, has_taste, has_texture].
        Returns:
            (N, num_soft_tokens, hidden_size) soft token embeddings.
        """
        dtype = self.aroma_net[0].weight.dtype
        v = taste_vecs.to(dtype=dtype)
        m = segment_masks.to(dtype=dtype)

        m_a = m[:, 0:1]
        m_t = m[:, 1:2]
        m_x = m[:, 2:3]

        aroma_raw = v[:, AROMA_SLICE]
        taste_raw = v[:, TASTE_SLICE]
        texture_raw = v[:, TEXTURE_SLICE]

        # Calibrated training-time continuous jitter improves robustness to GRAS round-trips.
        if self.training:
            if self.aroma_noise_std > 0.0:
                aroma_noisy = aroma_raw.float() + torch.randn_like(aroma_raw.float()) * self.aroma_noise_std
                aroma_raw = F.normalize(aroma_noisy, p=2, dim=-1, eps=1e-8).to(dtype=dtype)
            if self.scalar_noise_std > 0.0:
                taste_raw = (taste_raw.float() + torch.randn_like(taste_raw.float()) * self.scalar_noise_std).clamp(0.0, 1.0).to(dtype=dtype)
                texture_raw = (texture_raw.float() + torch.randn_like(texture_raw.float()) * self.scalar_noise_std).clamp(0.0, 1.0).to(dtype=dtype)

        aroma = m_a * aroma_raw + (1.0 - m_a) * self.missing_aroma.to(dtype)
        taste = m_t * taste_raw + (1.0 - m_t) * self.missing_taste.to(dtype)
        texture = m_x * texture_raw + (1.0 - m_x) * self.missing_texture.to(dtype)

        bsz = v.size(0)
        tok_a = self.aroma_net(torch.cat([aroma, m_a], dim=-1)).view(bsz, self.n_aroma, self.hidden_size)
        tok_t = self.taste_net(torch.cat([self.fourier(taste), m_t], dim=-1)).view(bsz, self.n_taste, self.hidden_size)
        tok_x = self.texture_net(torch.cat([self.fourier(texture), m_x], dim=-1)).view(bsz, self.n_texture, self.hidden_size)

        tokens = torch.cat([tok_a, tok_t, tok_x], dim=1)
        return self.out_norm(tokens) * self.output_scale.to(dtype)


class TasteDecoder(nn.Module):
    """Decode a <|taste_out|> final-layer hidden state back into a 270D flavor vector."""

    def __init__(self, hidden_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.config = {"hidden_size": hidden_size, "dropout": dropout}
        mid_dim = min(max(hidden_size // 2, 512), 1536)
        self.trunk = nn.Sequential(
            RMSNorm(hidden_size),
            nn.Linear(hidden_size, mid_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(mid_dim),
        )
        self.aroma_head = nn.Sequential(
            nn.Linear(mid_dim, 512),
            nn.SiLU(),
            nn.Linear(512, AROMA_DIM),
        )
        self.taste_head = nn.Sequential(
            nn.Linear(mid_dim, 128),
            nn.SiLU(),
            nn.Linear(128, TASTE_DIM),
        )
        self.texture_head = nn.Sequential(
            nn.Linear(mid_dim, 128),
            nn.SiLU(),
            nn.Linear(128, TEXTURE_DIM),
        )

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (aroma_256_l2norm, taste_8_logits, texture_6_logits)."""
        h = self.trunk(hidden.to(dtype=self.trunk[1].weight.dtype))
        aroma = F.normalize(self.aroma_head(h).float(), p=2, dim=-1, eps=1e-8)
        taste_logits = self.taste_head(h).float()
        texture_logits = self.texture_head(h).float()
        return aroma, taste_logits, texture_logits


def compute_taste_loss(
    pred_aroma: torch.Tensor,
    pred_taste_logits: torch.Tensor,
    pred_texture_logits: torch.Tensor,
    target_vecs: torch.Tensor,
    target_masks: torch.Tensor,
    w_aroma: float = 2.0,
    w_taste: float = 2.5,
    w_texture: float = 2.5,
    w_desc: float = 0.5,
    frozen_pom_model: nn.Module | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute segment-masked multi-head reconstruction loss for <|taste_out|>.

    Uses non-saturating BCEWithLogits + 0.5*L1 for bounded [0,1] basic taste (8D) and
    texture (6D) targets so sparse dimensions (carbonation, crispness, sour) keep crisp
    gradients near 0 and 1.
    """
    device = pred_aroma.device
    zero = pred_aroma.new_zeros(())
    if pred_aroma.size(0) == 0:
        return zero, {
            "aroma_loss": zero,
            "basic_taste_loss": zero,
            "texture_loss": zero,
            "taste_mae": zero,
            "texture_mae": zero,
            "desc_loss": zero,
            "aroma_cos": zero,
        }

    tgt = target_vecs.to(device=device, dtype=torch.float32)
    msk = target_masks.to(device=device, dtype=torch.float32)

    # 1) Aroma cosine loss (256D unit hypersphere)
    m_a = msk[:, 0]
    gt_aroma = F.normalize(tgt[:, AROMA_SLICE], p=2, dim=-1, eps=1e-8)
    cos = (pred_aroma.float() * gt_aroma).sum(dim=-1)
    if m_a.sum() > 0:
        aroma_loss = ((1.0 - cos) * m_a).sum() / m_a.sum()
        aroma_cos = (cos * m_a).sum() / m_a.sum()
    else:
        aroma_loss = zero
        aroma_cos = zero

    # Optional perceptual 138D consistency loss through frozen POM head
    desc_loss = zero
    if frozen_pom_model is not None and w_desc > 0 and m_a.sum() > 0:
        with torch.no_grad():
            gt_probs = torch.sigmoid(frozen_pom_model.decode_logits(gt_aroma))
        pred_logits_138 = frozen_pom_model.decode_logits(pred_aroma.float())
        bce = F.binary_cross_entropy_with_logits(pred_logits_138, gt_probs, reduction="none").mean(dim=-1)
        desc_loss = (bce * m_a).sum() / m_a.sum()

    # 2) Basic taste BCEWithLogits + 0.5*L1 (8D in [0, 1])
    m_t = msk[:, 1]
    if m_t.sum() > 0:
        tgt_t = tgt[:, TASTE_SLICE].clamp(0.0, 1.0)
        pred_t = torch.sigmoid(pred_taste_logits.float())
        bce_t = F.binary_cross_entropy_with_logits(pred_taste_logits.float(), tgt_t, reduction="none").mean(dim=-1)
        l1_t = F.l1_loss(pred_t, tgt_t, reduction="none").mean(dim=-1)
        basic_taste_loss = ((bce_t + 0.5 * l1_t) * m_t).sum() / m_t.sum()
        taste_mae = (l1_t * m_t).sum() / m_t.sum()
    else:
        basic_taste_loss = zero
        taste_mae = zero

    # 3) Texture / mouthfeel BCEWithLogits + 0.5*L1 (6D in [0, 1])
    m_x = msk[:, 2]
    if m_x.sum() > 0:
        tgt_x = tgt[:, TEXTURE_SLICE].clamp(0.0, 1.0)
        pred_x = torch.sigmoid(pred_texture_logits.float())
        bce_x = F.binary_cross_entropy_with_logits(pred_texture_logits.float(), tgt_x, reduction="none").mean(dim=-1)
        l1_x = F.l1_loss(pred_x, tgt_x, reduction="none").mean(dim=-1)
        texture_loss = ((bce_x + 0.5 * l1_x) * m_x).sum() / m_x.sum()
        texture_mae = (l1_x * m_x).sum() / m_x.sum()
    else:
        texture_loss = zero
        texture_mae = zero

    total = w_aroma * aroma_loss + w_taste * basic_taste_loss + w_texture * texture_loss + w_desc * desc_loss
    return total, {
        "aroma_loss": aroma_loss.detach(),
        "basic_taste_loss": basic_taste_loss.detach(),
        "texture_loss": texture_loss.detach(),
        "taste_mae": taste_mae.detach(),
        "texture_mae": texture_mae.detach(),
        "desc_loss": desc_loss.detach(),
        "aroma_cos": aroma_cos.detach(),
    }
