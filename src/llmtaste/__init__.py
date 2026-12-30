"""LLMTaste: Bidirectional chemical-flavor module for multimodal Qwen3.5."""

from llmtaste.schema import (
    AROMA_DIM,
    AROMA_SLICE,
    DEFAULT_TASTE_SOFT_TOKENS,
    FLAVOR_DIM,
    NUM_SEGMENTS,
    TASTE_DIM,
    TASTE_LABELS,
    TASTE_SLICE,
    TASTE_TOKENS,
    TEXTURE_DIM,
    TEXTURE_LABELS,
    TEXTURE_SLICE,
    UnifiedFlavorVector,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AROMA_DIM",
    "AROMA_SLICE",
    "DEFAULT_TASTE_SOFT_TOKENS",
    "FLAVOR_DIM",
    "NUM_SEGMENTS",
    "TASTE_DIM",
    "TASTE_LABELS",
    "TASTE_SLICE",
    "TASTE_TOKENS",
    "TEXTURE_DIM",
    "TEXTURE_LABELS",
    "TEXTURE_SLICE",
    "UnifiedFlavorVector",
]
