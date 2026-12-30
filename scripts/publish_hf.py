"""Stage and upload lightweight LLMTaste weights (~145 MB) to HuggingFace Hub.

Usage:
    # Preview staged files without uploading
    python scripts/publish_hf.py --repo-id <your-hf-username>/LLMTaste-Qwen3.5-2B --dry-run

    # Login once, then upload
    python -c "from huggingface_hub import login; login()"
    python scripts/publish_hf.py --repo-id <your-hf-username>/LLMTaste-Qwen3.5-2B
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = ROOT / "checkpoints" / "qwen35_2b_taste_v3_balanced" / "stage2"
DEFAULT_PROC = ROOT / "data" / "processed"
DEFAULT_BUNDLE = ROOT / "data" / "bundle"
DEFAULT_STAGING = ROOT / "hf_staging"

CHEMISTRY_FILES = (
    "pom_model.pt",
    "taste_model.pt",
    "chemix_model.pt",
    "molecules_encoded.parquet",
    "ingredients_encoded.parquet",
    "mol_aroma_pom.npy",
    "mol_aroma_desc.npy",
    "mol_taste.npy",
    "ingr_aroma_pom.npy",
    "ingr_aroma_desc.npy",
    "ingr_taste.npy",
    "metadata.json",
    "metrics.json",
)


def stage_release(
    staging_dir: Path,
    ckpt_dir: Path,
    proc_dir: Path,
    bundle_dir: Path,
    repo_id: str,
) -> Path:
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    # 1) Model Card -> README.md
    card_src = ROOT / "HF_MODEL_CARD.md"
    card_text = card_src.read_text(encoding="utf-8")
    (staging_dir / "README.md").write_text(card_text, encoding="utf-8")

    # 2) Layer-2 adapter (~66 MB)
    shutil.copytree(ckpt_dir, staging_dir / "adapter")
    eval_src = ckpt_dir.parent / "eval_report.json"
    if eval_src.is_file():
        shutil.copy2(eval_src, staging_dir / "adapter" / "eval_report.json")

    # 3) Layer-1 chemistry engine (~81 MB)
    chem_out = staging_dir / "chemistry"
    chem_out.mkdir(parents=True, exist_ok=True)
    for fname in CHEMISTRY_FILES:
        src = proc_dir / fname
        if src.is_file():
            shutil.copy2(src, chem_out / fname)

    # 4) Pure-NumPy lightweight bundle (~44 MB) if present
    if (bundle_dir / "arrays.npz").is_file():
        shutil.copytree(bundle_dir, staging_dir / "bundle")

    total_bytes = sum(p.stat().st_size for p in staging_dir.rglob("*") if p.is_file())
    print(f"[stage] Staged release for {repo_id} -> {staging_dir} ({total_bytes / 1e6:.1f} MB)")
    for sub in ("README.md", "adapter", "chemistry", "bundle"):
        p = staging_dir / sub
        if p.exists():
            sz = p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            print(f"  - {sub:12s}: {sz / 1e6:6.1f} MB")
    return staging_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage and upload LLMTaste release to HuggingFace Hub.")
    parser.add_argument("--repo-id", required=True, help="Target HF repo ID, e.g. love-harry/LLMTaste-Qwen3.5-2B")
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROC)
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING)
    parser.add_argument("--private", action="store_true", help="Create as private HF repo.")
    parser.add_argument("--dry-run", action="store_true", help="Only stage files locally without uploading.")
    args = parser.parse_args()

    stage_release(
        staging_dir=args.staging_dir,
        ckpt_dir=args.checkpoint_dir,
        proc_dir=args.processed_dir,
        bundle_dir=args.bundle_dir,
        repo_id=args.repo_id,
    )
    if args.dry_run:
        print("[dry-run] Skipping HuggingFace upload.")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(args.staging_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Upload LLMTaste-Qwen3.5-2B v3_balanced adapter and Layer-1 chemistry engine",
    )
    print(f"[done] Uploaded to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
