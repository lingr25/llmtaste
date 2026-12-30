"""Forward mixture synthesis and GRAS-safe inverse chemical formulation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.optimize import nnls

from llmtaste.chemistry.datasets import CORE_ANCHORS
from llmtaste.chemistry.featurizer import canonicalize_smiles
from llmtaste.chemistry.models import CheMixEncoder, POMModel
from llmtaste.schema import (
    AROMA_DIM,
    TASTE_LABELS,
    UnifiedFlavorVector,
    l2_normalize,
    make_taste_array,
    make_texture_array,
)

# Descriptors excluded from default beverage/sweet formulation unless explicitly requested.
DEFAULT_OFF_NOTES: frozenset[str] = frozenset(
    {
        "alliaceous",
        "animal",
        "beefy",
        "burnt",
        "cabbage",
        "catty",
        "cheesy",
        "chicken",
        "earthy",
        "fatty",
        "fecal",
        "fishy",
        "garlic",
        "gasoline",
        "meaty",
        "medicinal",
        "musty",
        "onion",
        "phenolic",
        "rancid",
        "roasted",
        "rubber",
        "savory",
        "skunky",
        "smoky",
        "sulfurous",
        "sweaty",
    }
)

# Indicative food-grade non-volatile tastant skeleton (per 100 mL reference drink).
TASTE_BACKBONE_SPEC: dict[str, dict[str, Any]] = {
    "sweet": {"reagent": "Sucrose (cane sugar)", "unit": "g", "max_per_100ml": 12.0},
    "sour": {"reagent": "Citric acid (food-grade)", "unit": "mg", "max_per_100ml": 350.0},
    "salty": {"reagent": "Sodium chloride (sea salt)", "unit": "mg", "max_per_100ml": 180.0},
    "bitter": {"reagent": "Caffeine / tea extract", "unit": "mg", "max_per_100ml": 35.0},
    "umami": {"reagent": "L-Theanine (tea amino acid)", "unit": "mg", "max_per_100ml": 80.0},
    "astringent": {"reagent": "Green tea catechins (EGCG)", "unit": "mg", "max_per_100ml": 120.0},
    "pungent": {"reagent": "Ginger / capsaicin trace", "unit": "mg", "max_per_100ml": 15.0},
}

# Historical FEMA GRAS / trace compounds that are controlled, regulated, or unsafe as flavorings.
BLOCKED_MOLECULE_NAMES: frozenset[str] = frozenset(
    {
        "gamma-butyrolactone",
        "4-butyrolactone",
        "1,4-butanediol",
        "styrene",
        "safrole",
        "benzene",
        "pyridine",
    }
)

SAFETY_DISCLAIMER = (
    "Computational sensory estimate only (filtered against FEMA GRAS). "
    "NOT a food-safety-certified or directly consumable laboratory recipe; "
    "trace aroma compounds require professional flavorist dilution and ppm limits."
)


def _blend_tastes(taste_rows: np.ndarray, weights: np.ndarray, gain: float = 1.6) -> np.ndarray:
    """Stevens-like soft-saturating blend for non-volatile basic tastes in [0, 1]."""
    w = np.asarray(weights, dtype=np.float32)
    w = w / max(float(w.sum()), 1e-8)
    weighted_sum = (taste_rows * w[:, None]).sum(axis=0)
    peak = taste_rows.max(axis=0)
    blended = 0.65 * (1.0 - np.exp(-gain * weighted_sum)) + 0.35 * peak
    return np.clip(blended, 0.0, 1.0).astype(np.float32)


class FlavorLibrary:
    """In-memory index over encoded molecules and FlavorGraph ingredients."""

    def __init__(
        self,
        molecules_df: pd.DataFrame,
        mol_aroma: np.ndarray,
        mol_desc: np.ndarray,
        mol_taste: np.ndarray,
        descriptor_names: Sequence[str],
        ingredients_df: pd.DataFrame | None = None,
        ingr_aroma: np.ndarray | None = None,
        ingr_desc: np.ndarray | None = None,
        ingr_taste: np.ndarray | None = None,
        chemix: CheMixEncoder | None = None,
        pom_model: POMModel | None = None,
        device: str = "cpu",
    ) -> None:
        self.molecules_df = molecules_df.reset_index(drop=True)
        self.mol_aroma = l2_normalize(np.asarray(mol_aroma, dtype=np.float32))
        self.mol_desc = np.asarray(mol_desc, dtype=np.float32)
        self.mol_taste = np.clip(np.asarray(mol_taste, dtype=np.float32), 0.0, 1.0)
        self.descriptor_names = list(descriptor_names)

        self.ingredients_df = ingredients_df.reset_index(drop=True) if ingredients_df is not None else None
        self.ingr_aroma = l2_normalize(np.asarray(ingr_aroma, dtype=np.float32)) if ingr_aroma is not None else None
        self.ingr_desc = np.asarray(ingr_desc, dtype=np.float32) if ingr_desc is not None else None
        self.ingr_taste = np.clip(np.asarray(ingr_taste, dtype=np.float32), 0.0, 1.0) if ingr_taste is not None else None

        self.chemix = chemix.eval().to(device) if chemix is not None else None
        self.pom_model = pom_model.eval().to(device) if pom_model is not None else None
        self.device = device

        self._smi_to_idx: dict[str, int] = {
            str(s): i for i, s in enumerate(self.molecules_df["smiles"].tolist())
        }
        self._name_to_idx: dict[str, int] = {}
        for i, nm in enumerate(self.molecules_df["name"].fillna("").tolist()):
            key = str(nm).strip().lower()
            if key and key not in self._name_to_idx:
                self._name_to_idx[key] = i
        self._anchor_taste_by_name: dict[str, np.ndarray] = {
            item["name"].lower(): make_taste_array(item["taste"])
            for item in CORE_ANCHORS
            if item.get("taste")
        }

        self._ingr_to_idx: dict[str, int] = {}
        if self.ingredients_df is not None:
            for i, nm in enumerate(self.ingredients_df["name"].tolist()):
                self._ingr_to_idx[str(nm).strip().lower()] = i

    @classmethod
    def load(
        cls,
        processed_dir: str | Path,
        load_models: bool = True,
        device: str | None = None,
    ) -> "FlavorLibrary":
        p = Path(processed_dir)
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        meta = json.loads((p / "metadata.json").read_text(encoding="utf-8"))
        mol_df = pd.read_parquet(p / "molecules_encoded.parquet")
        mol_aroma = np.load(p / "mol_aroma_pom.npy")
        mol_desc = np.load(p / "mol_aroma_desc.npy")
        mol_taste = np.load(p / "mol_taste.npy")

        ingr_df = ingr_aroma = ingr_desc = ingr_taste = None
        if (p / "ingredients_encoded.parquet").exists():
            ingr_df = pd.read_parquet(p / "ingredients_encoded.parquet")
            ingr_aroma = np.load(p / "ingr_aroma_pom.npy")
            ingr_desc = np.load(p / "ingr_aroma_desc.npy")
            ingr_taste = np.load(p / "ingr_taste.npy")

        pom_model = None
        chemix = None
        if load_models:
            pom_path = p / "pom_model.pt"
            if pom_path.exists():
                ckpt = torch.load(pom_path, map_location=dev, weights_only=False)
                pom_model = POMModel(**ckpt["config"])
                pom_model.load_state_dict(ckpt["state_dict"])
            cm_path = p / "chemix_model.pt"
            if cm_path.exists():
                ckpt = torch.load(cm_path, map_location=dev, weights_only=False)
                chemix = CheMixEncoder(**ckpt["config"])
                chemix.load_state_dict(ckpt["state_dict"])

        return cls(
            molecules_df=mol_df,
            mol_aroma=mol_aroma,
            mol_desc=mol_desc,
            mol_taste=mol_taste,
            descriptor_names=meta["descriptor_names"],
            ingredients_df=ingr_df,
            ingr_aroma=ingr_aroma,
            ingr_desc=ingr_desc,
            ingr_taste=ingr_taste,
            chemix=chemix,
            pom_model=pom_model,
            device=dev,
        )

    def lookup_molecule(self, query: str) -> int | None:
        key = query.strip().lower()
        if key in self._name_to_idx:
            return self._name_to_idx[key]
        cs = canonicalize_smiles(query)
        if cs and cs in self._smi_to_idx:
            return self._smi_to_idx[cs]
        # Fallback substring match on named molecules.
        matches = self.molecules_df.index[
            self.molecules_df["name"].fillna("").str.lower().str.contains(key, regex=False)
        ].tolist()
        return int(matches[0]) if matches else None

    def _fuse_aroma(self, embeds: np.ndarray, weights: np.ndarray) -> np.ndarray:
        if embeds.shape[0] == 1:
            return l2_normalize(embeds[0])
        if self.chemix is not None:
            with torch.no_grad():
                e_t = torch.from_numpy(embeds[None, :, :]).float().to(self.device)
                m_t = torch.ones((1, embeds.shape[0]), dtype=torch.bool, device=self.device)
                w_t = torch.from_numpy(weights[None, :]).float().to(self.device)
                z = self.chemix(e_t, m_t, w_t)[0].cpu().numpy()
            return l2_normalize(z)
        w = weights / max(float(weights.sum()), 1e-8)
        return l2_normalize((embeds * w[:, None]).sum(axis=0))

    def predict_descriptors(self, aroma_vec: np.ndarray, top_k: int = 12) -> list[tuple[str, float]]:
        """Decode a 256D aroma vector into Top-K odor descriptors."""
        z = l2_normalize(aroma_vec)
        if self.pom_model is not None:
            with torch.no_grad():
                zt = torch.from_numpy(z[None, :]).float().to(self.device)
                probs = torch.sigmoid(self.pom_model.decode_logits(zt))[0].cpu().numpy()
        else:
            # Nearest-neighbor soft fallback when pom_model is not loaded.
            sims = np.clip(self.mol_aroma @ z, 0.0, 1.0) ** 4
            probs = (sims[:, None] * self.mol_desc).sum(axis=0) / max(float(sims.sum()), 1e-8)
        order = np.argsort(-probs)[:top_k]
        return [(self.descriptor_names[int(i)], round(float(probs[int(i)]), 4)) for i in order]

    def mix(
        self,
        ingredients: Mapping[str, float] | None = None,
        molecules: Mapping[str, float] | None = None,
        taste_override: Mapping[str, float] | None = None,
        texture: Mapping[str, float] | None = None,
    ) -> UnifiedFlavorVector:
        """Synthesize a UnifiedFlavorVector from FlavorGraph ingredients and/or molecules."""
        aroma_list: list[np.ndarray] = []
        aroma_w: list[float] = []
        taste_list: list[np.ndarray] = []
        taste_w: list[float] = []

        if ingredients:
            if self.ingredients_df is None or self.ingr_aroma is None or self.ingr_taste is None:
                raise RuntimeError("Ingredient table is not loaded in this FlavorLibrary.")
            for name, w in ingredients.items():
                if w <= 0:
                    continue
                idx = self._ingr_to_idx.get(name.strip().lower())
                if idx is None:
                    raise KeyError(f"Ingredient {name!r} not found in encoded FlavorGraph hub table.")
                aroma_list.append(self.ingr_aroma[idx])
                aroma_w.append(float(w))
                taste_list.append(self.ingr_taste[idx])
                taste_w.append(float(w))

        if molecules:
            for query, w in molecules.items():
                if w <= 0:
                    continue
                idx = self.lookup_molecule(query)
                if idx is None:
                    raise KeyError(f"Molecule {query!r} not found in encoded library.")
                aroma_list.append(self.mol_aroma[idx])
                aroma_w.append(float(w))
                t_vec = self._anchor_taste_by_name.get(query.strip().lower(), self.mol_taste[idx])
                taste_list.append(t_vec)
                taste_w.append(float(w))

        has_aroma = len(aroma_list) > 0
        aroma = self._fuse_aroma(np.stack(aroma_list), np.asarray(aroma_w, dtype=np.float32)) if has_aroma else np.zeros(AROMA_DIM, dtype=np.float32)

        if taste_override is not None:
            taste = make_taste_array(taste_override)
            has_taste = True
        elif taste_list:
            taste = _blend_tastes(np.stack(taste_list), np.asarray(taste_w, dtype=np.float32))
            has_taste = True
        else:
            taste = make_taste_array(None)
            has_taste = False

        has_texture = texture is not None and len(texture) > 0
        tex_arr = make_texture_array(texture) if has_texture else np.zeros(6, dtype=np.float32)

        return UnifiedFlavorVector(
            aroma=aroma,
            taste=taste,
            texture=tex_arr,
            has_aroma=has_aroma,
            has_taste=has_taste,
            has_texture=has_texture,
        ).normalized()


@dataclass
class FormulaComponent:
    name: str
    weight_pct: float
    smiles: str = ""
    cid: int = -1
    is_gras: bool = True
    top_descriptors: list[str] = field(default_factory=list)


@dataclass
class FormulationResult:
    cosine_similarity: float
    molecules: list[FormulaComponent]
    ingredients: list[FormulaComponent]
    taste_backbone: list[dict[str, Any]]
    top_descriptors: list[tuple[str, float]]
    disclaimer: str = SAFETY_DISCLAIMER

    def summary_text(self) -> str:
        lines = [
            f"Aroma reconstruction cosine similarity: {self.cosine_similarity:.4f}",
            "Top predicted aroma notes: " + ", ".join(f"{k} ({v:.2f})" for k, v in self.top_descriptors[:8]),
            "\n[FEMA GRAS Aroma Molecules]",
        ]
        for m in self.molecules:
            notes = ", ".join(m.top_descriptors[:3])
            cid_str = f"CID:{m.cid}" if m.cid > 0 else "no-CID"
            lines.append(f"  - {m.weight_pct:5.1f}%  {m.name} ({cid_str})  [{notes}]  SMILES={m.smiles}")
        if self.ingredients:
            lines.append("\n[Nearest FlavorGraph Ingredients]")
            for g in self.ingredients:
                lines.append(f"  - {g.weight_pct:5.1f}%  {g.name}")
        if self.taste_backbone:
            lines.append("\n[Indicative Non-Volatile Taste Backbone / 100 mL]")
            for b in self.taste_backbone:
                lines.append(f"  - {b['reagent']}: {b['amount']:.1f} {b['unit']} ({b['taste']}={b['intensity']:.2f})")
        lines.append(f"\n* {self.disclaimer}")
        return "\n".join(lines)


class InverseFormulator:
    """Decompose a target UnifiedFlavorVector into sparse GRAS molecules & ingredients."""

    def __init__(self, library: FlavorLibrary) -> None:
        self.lib = library
        self._desc_idx = {name.lower(): i for i, name in enumerate(library.descriptor_names)}

    def _sparse_nnls(
        self,
        candidates: np.ndarray,
        target: np.ndarray,
        top_k: int,
        ridge: float = 0.05,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solve sparse regularized NNLS and refit on top_k selected rows."""
        m, d = candidates.shape
        if m == 0:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
        k = min(top_k, m)
        a_mat = np.vstack([candidates.T, np.sqrt(ridge) * np.eye(m, dtype=np.float32)])
        b_vec = np.concatenate([target.astype(np.float32), np.zeros(m, dtype=np.float32)])
        weights, _ = nnls(a_mat, b_vec)
        pos = np.where(weights > 1e-6)[0]
        if len(pos) == 0:
            # Fallback to single nearest neighbor.
            best = int(np.argmax(candidates @ target))
            return np.array([best], dtype=np.int64), np.array([1.0], dtype=np.float32)
        chosen = pos[np.argsort(-weights[pos])[:k]]
        sub_w, _ = nnls(candidates[chosen].T, target.astype(np.float32))
        keep = sub_w > 1e-4
        if not keep.any():
            best = int(np.argmax(candidates @ target))
            return np.array([best], dtype=np.int64), np.array([1.0], dtype=np.float32)
        chosen = chosen[keep]
        sub_w = sub_w[keep] / sub_w[keep].sum()
        order = np.argsort(-sub_w)
        return chosen[order], sub_w[order].astype(np.float32)

    def formulate_molecules(
        self,
        target: UnifiedFlavorVector,
        top_k: int = 6,
        pool_size: int = 120,
        gras_only: bool = True,
        require_named: bool = True,
        exclude_off_notes: bool = True,
        off_note_rel_ratio: float = 0.85,
        extra_allowed_notes: Sequence[str] = (),
        ridge: float = 0.05,
    ) -> tuple[list[FormulaComponent], float]:
        z_target = l2_normalize(target.aroma)
        df = self.lib.molecules_df
        base_mask = np.linalg.norm(self.lib.mol_aroma, axis=1) > 1e-6
        if gras_only and "is_gras" in df.columns:
            base_mask &= df["is_gras"].astype(bool).to_numpy()
        if require_named and "name" in df.columns:
            names_s = df["name"].fillna("").astype(str).str.strip()
            id_like = names_s.str.match(r"^(schembl|mls|cid|chembl|\d+-\d+-\d+$)", case=False)
            base_mask &= (names_s.str.len() > 0).to_numpy() & (~id_like).to_numpy()
        if "name" in df.columns:
            lower_names = df["name"].fillna("").astype(str).str.strip().str.lower()
            base_mask &= ~lower_names.isin(BLOCKED_MOLECULE_NAMES).to_numpy()
        if "odorless" in self._desc_idx and self.lib.mol_desc.size > 0:
            odorless_col = self._desc_idx["odorless"]
            base_mask &= self.lib.mol_desc[:, odorless_col] < 0.5
        # Guard against pungent/spicy molecules (e.g., capsaicin, paradol, piperine)
        # slipping into non-spicy beverages via benign odor labels.
        if (
            exclude_off_notes
            and target.has_taste
            and "pungent" not in {n.lower() for n in extra_allowed_notes}
            and self.lib.mol_taste.size > 0
        ):
            pungent_idx = TASTE_LABELS.index("pungent")
            if float(target.taste[pungent_idx]) < 0.25:
                base_mask &= self.lib.mol_taste[:, pungent_idx] < 0.40
        if gras_only and "sources" in df.columns:
            has_doc = df["sources"].fillna("").astype(str).str.contains("gs_lf|anchor", regex=True)
            if "flavor_text" in df.columns:
                has_doc |= df["flavor_text"].fillna("").astype(str).str.strip().str.len() > 0
            if "odor_text" in df.columns:
                has_doc |= df["odor_text"].fillna("").astype(str).str.strip().str.len() > 0
            if int((base_mask & has_doc.to_numpy()).sum()) >= max(1, top_k * 2):
                base_mask &= has_doc.to_numpy()

        mask = base_mask.copy()
        is_savory_target = target.has_taste and (
            float(target.taste[TASTE_LABELS.index("salty")]) >= 0.30
            or float(target.taste[TASTE_LABELS.index("umami")]) >= 0.30
            or float(target.taste[TASTE_LABELS.index("pungent")]) >= 0.35
        )
        if exclude_off_notes and not is_savory_target and self.lib.mol_desc.size > 0:
            blocked = set(DEFAULT_OFF_NOTES) - {n.lower() for n in extra_allowed_notes}
            off_cols = [self._desc_idx[n] for n in blocked if n in self._desc_idx]
            if off_cols:
                # Filter by relative dominance (robust to pos_weight probability shifts).
                row_max = self.lib.mol_desc.max(axis=1).clip(min=1e-6)
                off_max = self.lib.mol_desc[:, off_cols].max(axis=1)
                mask &= off_max < (row_max * off_note_rel_ratio)
            text_cols = [c for c in ("flavor_text", "odor_text") if c in df.columns]
            if text_cols:
                joined = df[text_cols].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
                text_bad = np.zeros(len(df), dtype=bool)
                for note in blocked:
                    text_bad |= joined.str.contains(note, regex=False).to_numpy()
                mask &= ~text_bad
            # Guard against over-filtering when a small/under-trained model has flat scores.
            if int(mask.sum()) < max(1, top_k):
                mask = base_mask.copy()

        valid_idx = np.where(mask)[0]
        if len(valid_idx) == 0:
            return [], 0.0

        # Joint latent (256D POM) + perceptual (138D descriptor) NNLS keeps formulas
        # faithful to both embedding geometry and human-readable aroma notes.
        desc_weight = 0.5
        if self.lib.mol_desc.size > 0:
            target_desc_pairs = self.lib.predict_descriptors(z_target, top_k=len(self.lib.descriptor_names))
            desc_map = dict(target_desc_pairs)
            d_target = l2_normalize(
                np.array([desc_map[k] for k in self.lib.descriptor_names], dtype=np.float32)
            )
            joint_target = np.concatenate([z_target, desc_weight * d_target], axis=0)
            mol_d_norm = l2_normalize(self.lib.mol_desc[valid_idx])
            joint_cands = np.concatenate([self.lib.mol_aroma[valid_idx], desc_weight * mol_d_norm], axis=1)
            j_norm = np.linalg.norm(joint_cands, axis=1) * max(float(np.linalg.norm(joint_target)), 1e-8)
            sims = (joint_cands @ joint_target) / np.maximum(j_norm, 1e-8)
            top_local = np.argsort(-sims)[: min(pool_size, len(valid_idx))]
            top_pool = valid_idx[top_local]
            local_sel, weights = self._sparse_nnls(joint_cands[top_local], joint_target, top_k=top_k, ridge=ridge)
        else:
            sims = self.lib.mol_aroma[valid_idx] @ z_target
            top_pool = valid_idx[np.argsort(-sims)[: min(pool_size, len(valid_idx))]]
            local_sel, weights = self._sparse_nnls(self.lib.mol_aroma[top_pool], z_target, top_k=top_k, ridge=ridge)
        sel_idx = top_pool[local_sel]

        recon = l2_normalize((self.lib.mol_aroma[sel_idx] * weights[:, None]).sum(axis=0))
        cos_sim = float(np.dot(recon, z_target))

        components: list[FormulaComponent] = []
        for idx, w in zip(sel_idx, weights):
            row = df.iloc[int(idx)]
            desc_row = self.lib.mol_desc[int(idx)]
            top_d = [self.lib.descriptor_names[int(j)] for j in np.argsort(-desc_row)[:4]]
            components.append(
                FormulaComponent(
                    name=str(row.get("name", "") or row["smiles"]),
                    weight_pct=round(float(w) * 100.0, 2),
                    smiles=str(row["smiles"]),
                    cid=int(row["cid"]) if pd.notna(row.get("cid")) else -1,
                    is_gras=bool(row.get("is_gras", False)),
                    top_descriptors=top_d,
                )
            )
        return components, cos_sim

    def formulate_ingredients(
        self,
        target: UnifiedFlavorVector,
        top_k: int = 5,
        pool_size: int = 80,
        ridge: float = 0.05,
    ) -> list[FormulaComponent]:
        if self.lib.ingredients_df is None or self.lib.ingr_aroma is None:
            return []
        z_target = l2_normalize(target.aroma)
        sims = self.lib.ingr_aroma @ z_target
        top_pool = np.argsort(-sims)[: min(pool_size, len(sims))]
        local_sel, weights = self._sparse_nnls(self.lib.ingr_aroma[top_pool], z_target, top_k=top_k, ridge=ridge)
        sel_idx = top_pool[local_sel]
        out: list[FormulaComponent] = []
        for idx, w in zip(sel_idx, weights):
            row = self.lib.ingredients_df.iloc[int(idx)]
            out.append(
                FormulaComponent(
                    name=str(row["name"]).replace("_", " "),
                    weight_pct=round(float(w) * 100.0, 2),
                )
            )
        return out

    def formulate_taste_backbone(self, target: UnifiedFlavorVector, min_intensity: float = 0.08) -> list[dict[str, Any]]:
        if not target.has_taste:
            return []
        items = []
        for label, val in zip(TASTE_LABELS, target.taste):
            if label in TASTE_BACKBONE_SPEC and float(val) >= min_intensity:
                spec = TASTE_BACKBONE_SPEC[label]
                items.append(
                    {
                        "taste": label,
                        "intensity": float(val),
                        "reagent": spec["reagent"],
                        "amount": float(val) * spec["max_per_100ml"],
                        "unit": spec["unit"],
                    }
                )
        items.sort(key=lambda x: -x["intensity"])
        return items

    def formulate(
        self,
        target: UnifiedFlavorVector,
        top_k_molecules: int = 6,
        top_k_ingredients: int = 5,
        gras_only: bool = True,
        exclude_off_notes: bool = True,
        extra_allowed_notes: Sequence[str] = (),
    ) -> FormulationResult:
        mols, cos_sim = self.formulate_molecules(
            target,
            top_k=top_k_molecules,
            gras_only=gras_only,
            exclude_off_notes=exclude_off_notes,
            extra_allowed_notes=extra_allowed_notes,
        )
        ingrs = self.formulate_ingredients(target, top_k=top_k_ingredients)
        backbone = self.formulate_taste_backbone(target)
        descs = self.lib.predict_descriptors(target.aroma, top_k=12)
        return FormulationResult(
            cosine_similarity=cos_sim,
            molecules=mols,
            ingredients=ingrs,
            taste_backbone=backbone,
            top_descriptors=descs,
        )


def make_strawberry_boba_preset(lib: FlavorLibrary, variant: str = "classic") -> UnifiedFlavorVector:
    """Build preset strawberry-boba target vectors for testing and demos."""
    presets: dict[str, dict[str, Any]] = {
        "classic": {
            "ingredients": {"strawberry": 0.48, "green_tea": 0.24, "milk": 0.16, "lemon": 0.06},
            "molecules": {"furaneol": 0.04, "linalool": 0.02},
            "taste_override": {"sweet": 0.72, "sour": 0.28, "astringent": 0.14, "bitter": 0.08, "umami": 0.12},
            "texture": {"temperature": 0.12, "viscosity": 0.38, "chewiness": 0.75, "crispness": 0.05, "carbonation": 0.0, "richness": 0.35},
        },
        "light_sugar": {
            "ingredients": {"strawberry": 0.50, "green_tea": 0.34, "lemon": 0.10},
            "molecules": {"linalool": 0.04, "cis-3-hexenol": 0.02},
            "taste_override": {"sweet": 0.35, "sour": 0.36, "astringent": 0.22, "bitter": 0.12, "umami": 0.16},
            "texture": {"temperature": 0.10, "viscosity": 0.22, "chewiness": 0.70, "crispness": 0.05, "carbonation": 0.0, "richness": 0.15},
        },
        "cheese_foam": {
            "ingredients": {"strawberry": 0.40, "cream_cheese": 0.25, "milk": 0.20, "green_tea": 0.10},
            "molecules": {"furaneol": 0.03, "delta-decalactone": 0.02},
            "taste_override": {"sweet": 0.78, "sour": 0.20, "salty": 0.22, "astringent": 0.10, "umami": 0.10},
            "texture": {"temperature": 0.15, "viscosity": 0.70, "chewiness": 0.72, "crispness": 0.0, "carbonation": 0.0, "richness": 0.78},
        },
        "dark_coriander": {
            "ingredients": {"strawberry": 0.30, "milk": 0.20, "lemon": 0.10},
            "molecules": {"(E)-2-decenal": 0.28, "capsaicin": 0.12},
            "taste_override": {"sweet": 0.55, "sour": 0.45, "pungent": 0.75, "salty": 0.30, "bitter": 0.20},
            "texture": {"temperature": 0.30, "viscosity": 0.50, "chewiness": 0.75, "crispness": 0.0, "carbonation": 0.15, "richness": 0.55},
        },
    }
    if variant not in presets:
        raise KeyError(f"Unknown preset {variant!r}; choose from {list(presets)}")
    cfg = presets[variant]
    # Keep only ingredients that actually exist in the loaded library (fallback to pure molecules in tiny tests).
    ingrs = None
    if lib.ingredients_df is not None:
        avail = {n.lower() for n in lib.ingredients_df["name"].tolist()}
        filtered = {k: v for k, v in cfg["ingredients"].items() if k.lower() in avail}
        if filtered:
            ingrs = filtered
    return lib.mix(
        ingredients=ingrs,
        molecules=cfg["molecules"],
        taste_override=cfg["taste_override"],
        texture=cfg["texture"],
    )
