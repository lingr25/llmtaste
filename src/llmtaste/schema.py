"""Unified 270D flavor vector schema shared between chemistry and Qwen3.5 layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

AROMA_DIM = 256
TASTE_LABELS: tuple[str, ...] = (
    "sweet",
    "sour",
    "bitter",
    "salty",
    "umami",
    "tasteless",
    "astringent",
    "pungent",
)
TEXTURE_LABELS: tuple[str, ...] = (
    "temperature",  # 0 = icy cold, 0.5 = room temp, 1 = piping hot
    "viscosity",    # 0 = watery/light, 1 = thick/creamy
    "chewiness",    # 0 = none, 1 = very chewy (e.g. boba/tapioca)
    "crispness",    # 0 = none, 1 = very crispy/crunchy
    "carbonation",  # 0 = still, 1 = strongly sparkling
    "richness",     # 0 = crisp/refreshing, 1 = heavy/rich
)

TASTE_DIM = len(TASTE_LABELS)      # 8
TEXTURE_DIM = len(TEXTURE_LABELS)  # 6
FLAVOR_DIM = AROMA_DIM + TASTE_DIM + TEXTURE_DIM  # 270
NUM_SEGMENTS = 3

AROMA_SLICE = slice(0, AROMA_DIM)
TASTE_SLICE = slice(AROMA_DIM, AROMA_DIM + TASTE_DIM)
TEXTURE_SLICE = slice(AROMA_DIM + TASTE_DIM, FLAVOR_DIM)

# Special tokens reserved for Qwen3.5 bidirectional integration (Step 2-3).
TASTE_START_TOKEN = "<|taste_start|>"
TASTE_IN_TOKEN = "<|taste_in|>"
TASTE_END_TOKEN = "<|taste_end|>"
TASTE_OUT_TOKEN = "<|taste_out|>"
TASTE_TOKENS: tuple[str, ...] = (
    TASTE_START_TOKEN,
    TASTE_IN_TOKEN,
    TASTE_END_TOKEN,
    TASTE_OUT_TOKEN,
)
DEFAULT_TASTE_SOFT_TOKENS = 8


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    """Safely L2-normalize an array without producing NaNs on zero vectors."""
    arr = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(arr, axis=axis, keepdims=True)
    return np.where(norm > eps, arr / np.maximum(norm, eps), 0.0).astype(np.float32)


def make_taste_array(values: Mapping[str, float] | None = None) -> np.ndarray:
    """Build an 8D basic-taste array from a {label: intensity} dict in [0, 1]."""
    arr = np.zeros(TASTE_DIM, dtype=np.float32)
    if not values:
        return arr
    for k, v in values.items():
        key = k.strip().lower()
        if key not in TASTE_LABELS:
            raise KeyError(f"Unknown taste label {k!r}; expected one of {TASTE_LABELS}")
        arr[TASTE_LABELS.index(key)] = float(np.clip(v, 0.0, 1.0))
    return arr


def make_texture_array(
    values: Mapping[str, float] | None = None,
    default: float = 0.0,
) -> np.ndarray:
    """Build a 6D texture/mouthfeel array from a {label: intensity} dict in [0, 1]."""
    arr = np.full(TEXTURE_DIM, float(default), dtype=np.float32)
    if not values:
        return arr
    for k, v in values.items():
        key = k.strip().lower()
        if key not in TEXTURE_LABELS:
            raise KeyError(f"Unknown texture label {k!r}; expected one of {TEXTURE_LABELS}")
        arr[TEXTURE_LABELS.index(key)] = float(np.clip(v, 0.0, 1.0))
    return arr


@dataclass
class UnifiedFlavorVector:
    """Three-segment continuous flavor vector with explicit presence masks."""

    aroma: np.ndarray = field(default_factory=lambda: np.zeros(AROMA_DIM, dtype=np.float32))
    taste: np.ndarray = field(default_factory=lambda: np.zeros(TASTE_DIM, dtype=np.float32))
    texture: np.ndarray = field(default_factory=lambda: np.zeros(TEXTURE_DIM, dtype=np.float32))
    has_aroma: bool = True
    has_taste: bool = True
    has_texture: bool = False

    def __post_init__(self) -> None:
        self.aroma = np.asarray(self.aroma, dtype=np.float32).reshape(AROMA_DIM)
        self.taste = np.asarray(self.taste, dtype=np.float32).reshape(TASTE_DIM)
        self.texture = np.asarray(self.texture, dtype=np.float32).reshape(TEXTURE_DIM)

    def normalized(self) -> "UnifiedFlavorVector":
        """Return a copy with L2-normalized aroma and [0, 1]-clipped taste/texture."""
        aroma = l2_normalize(self.aroma) if self.has_aroma else np.zeros(AROMA_DIM, dtype=np.float32)
        taste = np.clip(self.taste, 0.0, 1.0).astype(np.float32) if self.has_taste else np.zeros(TASTE_DIM, dtype=np.float32)
        texture = np.clip(self.texture, 0.0, 1.0).astype(np.float32) if self.has_texture else np.zeros(TEXTURE_DIM, dtype=np.float32)
        return UnifiedFlavorVector(
            aroma=aroma,
            taste=taste,
            texture=texture,
            has_aroma=self.has_aroma,
            has_taste=self.has_taste,
            has_texture=self.has_texture,
        )

    def to_array(self) -> np.ndarray:
        """Concatenate segments into a (270,) float32 vector."""
        return np.concatenate([self.aroma, self.taste, self.texture], axis=0).astype(np.float32)

    def mask_array(self) -> np.ndarray:
        """Return the (3,) segment presence mask [has_aroma, has_taste, has_texture]."""
        return np.array(
            [float(self.has_aroma), float(self.has_taste), float(self.has_texture)],
            dtype=np.float32,
        )

    def to_masked_array(self) -> np.ndarray:
        """Return a (273,) float32 vector with presence mask appended."""
        return np.concatenate([self.to_array(), self.mask_array()], axis=0).astype(np.float32)

    @classmethod
    def from_array(
        cls,
        vec: Sequence[float] | np.ndarray,
        mask: Sequence[float] | np.ndarray | None = None,
    ) -> "UnifiedFlavorVector":
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if arr.shape[0] == FLAVOR_DIM + NUM_SEGMENTS and mask is None:
            mask = arr[FLAVOR_DIM:]
            arr = arr[:FLAVOR_DIM]
        if arr.shape[0] != FLAVOR_DIM:
            raise ValueError(f"Expected {FLAVOR_DIM} (or {FLAVOR_DIM + NUM_SEGMENTS}) dims, got {arr.shape[0]}")
        if mask is None:
            has_a = bool(np.linalg.norm(arr[AROMA_SLICE]) > 1e-8)
            has_t = bool(np.linalg.norm(arr[TASTE_SLICE]) > 1e-8)
            has_x = bool(np.linalg.norm(arr[TEXTURE_SLICE]) > 1e-8)
        else:
            m = np.asarray(mask, dtype=np.float32).reshape(NUM_SEGMENTS)
            has_a, has_t, has_x = bool(m[0] > 0.5), bool(m[1] > 0.5), bool(m[2] > 0.5)
        return cls(
            aroma=arr[AROMA_SLICE].copy(),
            taste=arr[TASTE_SLICE].copy(),
            texture=arr[TEXTURE_SLICE].copy(),
            has_aroma=has_a,
            has_taste=has_t,
            has_texture=has_x,
        )

    def taste_dict(self) -> dict[str, float]:
        return {k: round(float(v), 4) for k, v in zip(TASTE_LABELS, self.taste)}

    def texture_dict(self) -> dict[str, float]:
        return {k: round(float(v), 4) for k, v in zip(TEXTURE_LABELS, self.texture)}

    def to_dict(self) -> dict:
        return {
            "aroma": self.aroma.tolist(),
            "taste": self.taste.tolist(),
            "texture": self.texture.tolist(),
            "mask": [self.has_aroma, self.has_taste, self.has_texture],
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "UnifiedFlavorVector":
        mask = data.get("mask", [True, True, False])
        return cls(
            aroma=np.asarray(data["aroma"], dtype=np.float32),
            taste=np.asarray(data["taste"], dtype=np.float32),
            texture=np.asarray(data["texture"], dtype=np.float32),
            has_aroma=bool(mask[0]),
            has_taste=bool(mask[1]),
            has_texture=bool(mask[2]),
        )

    def similarity(
        self,
        other: "UnifiedFlavorVector",
        weights: tuple[float, float, float] = (0.60, 0.25, 0.15),
    ) -> float:
        """Weighted cosine similarity computed strictly over mutually present segments."""
        total_w = 0.0
        total_s = 0.0
        pairs = [
            (self.has_aroma and other.has_aroma, self.aroma, other.aroma, weights[0]),
            (self.has_taste and other.has_taste, self.taste, other.taste, weights[1]),
            (self.has_texture and other.has_texture, self.texture, other.texture, weights[2]),
        ]
        for valid, a, b, w in pairs:
            if not valid or w <= 0:
                continue
            na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
            if na > 1e-8 and nb > 1e-8:
                total_s += w * float(np.dot(a, b) / (na * nb))
                total_w += w
        return total_s / total_w if total_w > 0 else 0.0
