"""Download public chemosensory datasets with atomic writes and retries."""

from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path
from typing import Iterable

from tqdm.auto import tqdm

DATASET_URLS: dict[str, str] = {
    # OpenPOM curated GoodScents + Leffingwell (4,983 molecules x 138 odor descriptors)
    "gs_lf": (
        "https://raw.githubusercontent.com/BioMachineLearning/openpom/main/"
        "openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv"
    ),
    # ChemTastesDB v2.1 (Zenodo 15051366, CC BY 4.0)
    "chemtastesdb": (
        "https://zenodo.org/api/records/15051366/files/"
        "ChemTastesDB_database.xlsx/content"
    ),
    # POMMix olfactory mixture similarity (Snitz / Bushdid / Ravia)
    "pommix_pairs": (
        "https://raw.githubusercontent.com/chemcognition-lab/pom-mix/main/"
        "datasets/mixtures/mixtures_combined.csv"
    ),
    "pommix_smiles": (
        "https://raw.githubusercontent.com/chemcognition-lab/pom-mix/main/"
        "datasets/mixtures/mixture_smi_definitions_clean.csv"
    ),
    # Pyrfume FlavorDB (26,078 molecules with flavor/taste/odor profiles)
    "flavordb_molecules": (
        "https://raw.githubusercontent.com/pyrfume/pyrfume-data/main/"
        "flavordb/molecules.csv"
    ),
    "flavordb_details": (
        "https://raw.githubusercontent.com/pyrfume/pyrfume-data/main/"
        "flavordb/details.csv"
    ),
    # Pyrfume FEMA GRAS (1,830 food-grade safe flavoring molecules)
    "gras_molecules": (
        "https://raw.githubusercontent.com/pyrfume/pyrfume-data/main/"
        "gras/molecules.csv"
    ),
    # FlavorGraph ingredient-compound network (8,298 nodes, 147K edges)
    "flavorgraph_nodes": (
        "https://raw.githubusercontent.com/lamypark/FlavorGraph/master/"
        "input/nodes_191120.csv"
    ),
    "flavorgraph_edges": (
        "https://raw.githubusercontent.com/lamypark/FlavorGraph/master/"
        "input/edges_191120.csv"
    ),
}

DATASET_FILENAMES: dict[str, str] = {
    "gs_lf": "curated_GS_LF_merged_4983.csv",
    "chemtastesdb": "ChemTastesDB_database.xlsx",
    "pommix_pairs": "pommix_mixtures_combined.csv",
    "pommix_smiles": "pommix_mixture_smi_definitions.csv",
    "flavordb_molecules": "flavordb_molecules.csv",
    "flavordb_details": "flavordb_details.csv",
    "gras_molecules": "gras_molecules.csv",
    "flavorgraph_nodes": "flavorgraph_nodes.csv",
    "flavorgraph_edges": "flavorgraph_edges.csv",
}


def download_file(
    url: str,
    dest: Path,
    overwrite: bool = False,
    retries: int = 3,
    timeout: int = 60,
) -> Path:
    """Download a single URL to dest via a .part temporary file."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not overwrite:
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "llmtaste/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                total = resp.headers.get("Content-Length")
                total_bytes = int(total) if total and total.isdigit() else None
                with (
                    open(part, "wb") as f,
                    tqdm(
                        total=total_bytes,
                        unit="B",
                        unit_scale=True,
                        desc=dest.name,
                        leave=False,
                    ) as pbar,
                ):
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        f.write(chunk)
                        pbar.update(len(chunk))
            part.replace(dest)
            return dest
        except Exception as exc:
            last_err = exc
            if part.exists():
                part.unlink()
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed to download {url} -> {dest}: {last_err}") from last_err


def download_all(
    raw_dir: str | Path = "data/raw",
    keys: Iterable[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Download all (or selected) public chemistry datasets into raw_dir."""
    raw_path = Path(raw_dir)
    selected = list(keys) if keys is not None else list(DATASET_URLS.keys())
    paths: dict[str, Path] = {}
    for key in selected:
        if key not in DATASET_URLS:
            raise KeyError(f"Unknown dataset key {key!r}; valid keys: {list(DATASET_URLS)}")
        dest = raw_path / DATASET_FILENAMES[key]
        status = "exists" if dest.exists() and not overwrite else "downloading"
        print(f"[{key}] {status} -> {dest}")
        paths[key] = download_file(DATASET_URLS[key], dest, overwrite=overwrite)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Download LLMTaste Step 1 public datasets.")
    parser.add_argument("--out", type=str, default="data/raw", help="Output directory")
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of dataset keys")
    parser.add_argument("--overwrite", action="store_true", help="Re-download existing files")
    args = parser.parse_args()
    paths = download_all(args.out, keys=args.only, overwrite=args.overwrite)
    print(f"Done. {len(paths)} files ready in {Path(args.out).resolve()}.")


if __name__ == "__main__":
    main()
