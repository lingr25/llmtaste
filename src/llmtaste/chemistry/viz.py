"""Matplotlib visualization helpers for flavor cards and QQ bot previews."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from llmtaste.schema import TASTE_LABELS, TEXTURE_LABELS, UnifiedFlavorVector


def plot_flavor_card(
    title: str,
    flavor: UnifiedFlavorVector,
    top_descriptors: Sequence[tuple[str, float]],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Render a 3-panel card: basic taste radar, texture bars, and top aroma descriptors."""
    fig = plt.figure(figsize=(13, 4.3), dpi=140, facecolor="#FFFDFB")
    fig.suptitle(title, fontsize=13, fontweight="bold", color="#2B2118", y=0.98)

    # Panel 1: 8D Basic Taste Radar
    ax1 = fig.add_subplot(1, 3, 1, polar=True)
    n_t = len(TASTE_LABELS)
    angles = np.linspace(0, 2 * np.pi, n_t, endpoint=False).tolist()
    vals = flavor.taste.tolist() if flavor.has_taste else [0.0] * n_t
    angles_c = angles + angles[:1]
    vals_c = vals + vals[:1]
    ax1.plot(angles_c, vals_c, color="#E05A6D", linewidth=2)
    ax1.fill(angles_c, vals_c, color="#E05A6D", alpha=0.28)
    ax1.set_xticks(angles)
    ax1.set_xticklabels(TASTE_LABELS, fontsize=8.5)
    ax1.tick_params(axis="x", pad=6)
    ax1.set_ylim(0, 1.0)
    ax1.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax1.set_yticklabels(["0.25", "0.5", "0.75", ""], fontsize=7, color="#666")
    ax1.set_title("Basic Taste (8D)", fontsize=10, pad=22)

    # Panel 2: 6D Texture / Mouthfeel Bars
    ax2 = fig.add_subplot(1, 3, 2)
    t_vals = flavor.texture.tolist() if flavor.has_texture else [0.0] * len(TEXTURE_LABELS)
    y_pos = np.arange(len(TEXTURE_LABELS))
    ax2.barh(y_pos, t_vals, color="#4E8FA8", alpha=0.88, height=0.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(TEXTURE_LABELS, fontsize=8.5)
    ax2.set_xlim(0, 1.0)
    ax2.invert_yaxis()
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.set_title("Texture / Mouthfeel (6D)" + ("" if flavor.has_texture else " [missing]"), fontsize=10)
    for i, v in enumerate(t_vals):
        ax2.text(min(v + 0.02, 0.90), i, f"{v:.2f}", va="center", fontsize=8, color="#2B2118")

    # Panel 3: Top Aroma Descriptors
    ax3 = fig.add_subplot(1, 3, 3)
    top = list(top_descriptors)[:10]
    labels = [k for k, _ in top]
    scores = [v for _, v in top]
    y3 = np.arange(len(labels))
    ax3.barh(y3, scores, color="#F09B48", alpha=0.9, height=0.62)
    ax3.set_yticks(y3)
    ax3.set_yticklabels(labels, fontsize=8.5)
    ax3.set_xlim(0, max(1.0, (max(scores) * 1.15) if scores else 1.0))
    ax3.invert_yaxis()
    ax3.grid(axis="x", linestyle="--", alpha=0.35)
    ax3.set_title("Top POM Aroma Notes (of 138)", fontsize=10)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig
