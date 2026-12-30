"""Export a portable pure-NumPy Layer-1 bundle (zero PyTorch/RDKit/PyArrow required)."""

from __future__ import annotations

import argparse
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


def _clean_records(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    keep = [c for c in columns if c in df.columns]
    records: list[dict[str, Any]] = []
    for row in df[keep].to_dict(orient="records"):
        cleaned: dict[str, Any] = {}
        for k, v in row.items():
            if pd.isna(v):
                cleaned[k] = None
            elif isinstance(v, (np.integer,)):
                cleaned[k] = int(v)
            elif isinstance(v, (np.floating,)):
                cleaned[k] = float(v)
            elif isinstance(v, (np.bool_,)):
                cleaned[k] = bool(v)
            else:
                cleaned[k] = v
        records.append(cleaned)
    return records


def export_layer1_bundle(
    processed_dir: str | Path = "data/processed",
    output_dir: str | Path = "data/bundle",
) -> dict[str, Any]:
    """Export Layer-1 embeddings, POM linear head weights, and metadata for lightweight serving."""
    src = Path(processed_dir)
    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)

    meta = json.loads((src / "metadata.json").read_text(encoding="utf-8"))
    mol_df = pd.read_parquet(src / "molecules_encoded.parquet")
    mol_aroma = np.load(src / "mol_aroma_pom.npy").astype(np.float32)
    mol_desc = np.load(src / "mol_aroma_desc.npy").astype(np.float32)
    mol_taste = np.load(src / "mol_taste.npy").astype(np.float32)

    arrays: dict[str, np.ndarray] = {
        "mol_aroma": mol_aroma,
        "mol_desc": mol_desc,
        "mol_taste": mol_taste,
    }

    ingr_records: list[dict[str, Any]] = []
    if (src / "ingredients_encoded.parquet").exists():
        ingr_df = pd.read_parquet(src / "ingredients_encoded.parquet")
        ingr_records = _clean_records(ingr_df, ["name", "node_id", "is_hub", "num_molecules"])
        arrays["ingr_aroma"] = np.load(src / "ingr_aroma_pom.npy").astype(np.float32)
        arrays["ingr_desc"] = np.load(src / "ingr_aroma_desc.npy").astype(np.float32)
        arrays["ingr_taste"] = np.load(src / "ingr_taste.npy").astype(np.float32)

    pom_path = src / "pom_model.pt"
    has_pom_head = False
    if pom_path.exists():
        ckpt = torch.load(pom_path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"]
        if "head.weight" in sd and "head.bias" in sd:
            arrays["pom_head_weight"] = sd["head.weight"].detach().cpu().float().numpy()
            arrays["pom_head_bias"] = sd["head.bias"].detach().cpu().float().numpy()
            logit_scale = float(sd["logit_scale"].detach().cpu().item()) if "logit_scale" in sd else 8.0
            arrays["pom_logit_scale"] = np.array([np.clip(logit_scale, 1.0, 30.0)], dtype=np.float32)
            has_pom_head = True

    np.savez_compressed(dst / "arrays.npz", **arrays)

    mol_records = _clean_records(
        mol_df,
        ["name", "smiles", "cid", "is_gras", "sources", "flavor_text", "odor_text"],
    )
    with gzip.open(dst / "molecules.json.gz", "wt", encoding="utf-8") as f:
        json.dump(mol_records, f, ensure_ascii=False, separators=(",", ":"))
    with gzip.open(dst / "ingredients.json.gz", "wt", encoding="utf-8") as f:
        json.dump(ingr_records, f, ensure_ascii=False, separators=(",", ":"))

    bundle_meta = {
        "bundle_format": "llmtaste_layer1_numpy_v1",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "num_molecules": len(mol_records),
        "num_ingredients": len(ingr_records),
        "has_pom_head": has_pom_head,
        "descriptor_names": list(meta["descriptor_names"]),
    }
    (dst / "metadata.json").write_text(
        json.dumps(bundle_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return bundle_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Export pure-NumPy Layer-1 flavor bundle.")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--output-dir", default="data/bundle")
    args = parser.parse_args()
    summary = export_layer1_bundle(args.processed_dir, args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
