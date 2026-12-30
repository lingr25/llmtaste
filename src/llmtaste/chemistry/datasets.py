"""Loaders for GS-LF, ChemTastesDB v2.1, POMMix, FlavorDB, GRAS, and FlavorGraph."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from llmtaste.chemistry.download import DATASET_FILENAMES
from llmtaste.chemistry.featurizer import canonicalize_smiles
from llmtaste.schema import TASTE_DIM, TASTE_LABELS, make_taste_array

# Curated food-grade reference anchors (non-volatile tastants + key aroma molecules)
# so strawberry-boba demos and sparse taste classes (astringent/pungent/salty) stay grounded.
CORE_ANCHORS: list[dict[str, Any]] = [
    {"name": "sucrose", "smiles": "O[C@H]1[C@H](O)[C@@H](CO)O[C@H](O[C@]2(CO)O[C@H](CO)[C@@H](O)[C@@H]2O)[C@@H]1O", "taste": {"sweet": 1.0}, "gras": True, "role": "sweetener"},
    {"name": "fructose", "smiles": "OC[C@H]1O[C@](O)(CO)[C@@H](O)[C@@H]1O", "taste": {"sweet": 1.0}, "gras": True, "role": "sweetener"},
    {"name": "glucose", "smiles": "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "taste": {"sweet": 0.75}, "gras": True, "role": "sweetener"},
    {"name": "lactose", "smiles": "O[C@@H]1[C@@H](O)[C@@H](O[C@@H]2O[C@H](CO)[C@H](O)[C@H](O)[C@H]2O)[C@H](CO)OC1O", "taste": {"sweet": 0.35}, "gras": True, "role": "dairy_sugar"},
    {"name": "citric acid", "smiles": "O=C(O)CC(O)(CC(=O)O)C(=O)O", "taste": {"sour": 1.0}, "gras": True, "role": "acidulant"},
    {"name": "malic acid", "smiles": "O=C(O)CC(O)C(=O)O", "taste": {"sour": 0.9}, "gras": True, "role": "acidulant"},
    {"name": "sodium chloride", "smiles": "[Na+].[Cl-]", "taste": {"salty": 1.0}, "gras": True, "role": "salt"},
    {"name": "monosodium glutamate", "smiles": "[Na+].N[C@@H](CCC(=O)[O-])C(=O)O", "taste": {"umami": 1.0, "salty": 0.25}, "gras": True, "role": "umami"},
    {"name": "l-theanine", "smiles": "CCNC(=O)CC[C@H](N)C(=O)O", "taste": {"umami": 0.8, "sweet": 0.25}, "gras": True, "role": "tea_umami"},
    {"name": "caffeine", "smiles": "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "taste": {"bitter": 0.95}, "gras": True, "role": "tea_bitter"},
    {"name": "egcg", "smiles": "O=C(O[C@@H]1Cc2c(O)cc(O)cc2O[C@@H]1c1cc(O)c(O)c(O)c1)c1cc(O)c(O)c(O)c1", "taste": {"astringent": 0.95, "bitter": 0.65}, "gras": True, "role": "tea_astringent"},
    {"name": "catechin", "smiles": "Oc1cc(O)c2c(c1)O[C@H](c1ccc(O)c(O)c1)[C@@H](O)C2", "taste": {"astringent": 0.8, "bitter": 0.5}, "gras": True, "role": "tea_astringent"},
    {"name": "gallic acid", "smiles": "O=C(O)c1cc(O)c(O)c(O)c1", "taste": {"astringent": 0.75, "sour": 0.4}, "gras": True, "role": "astringent"},
    {"name": "capsaicin", "smiles": "COc1cc(CNC(=O)CCCC/C=C/C(C)C)ccc1O", "taste": {"pungent": 1.0}, "gras": True, "role": "pungent"},
    {"name": "piperine", "smiles": "O=C(/C=C/C=C/c1ccc2c(c1)OCO2)N1CCCCC1", "taste": {"pungent": 0.9, "bitter": 0.2}, "gras": True, "role": "pungent"},
    {"name": "6-gingerol", "smiles": "CCCCCC(O)CC(=O)CCc1ccc(O)c(OC)c1", "taste": {"pungent": 0.8}, "gras": True, "role": "pungent"},
    {"name": "menthol", "smiles": "CC(C)[C@@H]1CC[C@@H](C)C[C@H]1O", "taste": {"pungent": 0.2, "bitter": 0.1}, "gras": True, "role": "cooling"},
    # Key strawberry, dairy, jasmine tea, and caramel aroma compounds
    {"name": "furaneol", "smiles": "CC1=C(O)C(=O)C(C)O1", "taste": {"sweet": 0.4}, "gras": True, "role": "strawberry_aroma"},
    {"name": "ethyl butyrate", "smiles": "CCCC(=O)OCC", "taste": None, "gras": True, "role": "fruity_aroma"},
    {"name": "hexyl hexanoate", "smiles": "CCCCCCOC(=O)CCCCC", "taste": None, "gras": True, "role": "strawberry_aroma"},
    {"name": "isoamyl butyrate", "smiles": "CCCC(=O)OCCC(C)C", "taste": None, "gras": True, "role": "fruity_aroma"},
    {"name": "methyl cinnamate", "smiles": "COC(=O)/C=C/c1ccccc1", "taste": None, "gras": True, "role": "strawberry_aroma"},
    {"name": "gamma-decalactone", "smiles": "CCCCCCC1CCC(=O)O1", "taste": None, "gras": True, "role": "peach_strawberry"},
    {"name": "delta-decalactone", "smiles": "CCCCCC1CCCC(=O)O1", "taste": None, "gras": True, "role": "milk_creamy"},
    {"name": "diacetyl", "smiles": "CC(=O)C(=O)C", "taste": None, "gras": True, "role": "butter_cream"},
    {"name": "vanillin", "smiles": "COc1cc(C=O)ccc1O", "taste": {"sweet": 0.25}, "gras": True, "role": "vanilla"},
    {"name": "linalool", "smiles": "CC(C)=CCC[C@](C)(O)C=C", "taste": None, "gras": True, "role": "jasmine_floral"},
    {"name": "benzyl acetate", "smiles": "CC(=O)OCc1ccccc1", "taste": None, "gras": True, "role": "jasmine_floral"},
    {"name": "cis-3-hexenol", "smiles": "CC/C=C\\CCO", "taste": None, "gras": True, "role": "green_fresh"},
    {"name": "maltol", "smiles": "Cc1occc(=O)c1O", "taste": {"sweet": 0.35}, "gras": True, "role": "caramel"},
    {"name": "limonene", "smiles": "CC1=CC[C@H](C(=C)C)CC1", "taste": None, "gras": True, "role": "citrus"},
    {"name": "(E)-2-decenal", "smiles": "CCCCCCC/C=C/C=O", "taste": None, "gras": True, "role": "coriander"},
]


def _pick_column(columns: list[str], candidates: list[str]) -> str | None:
    lower_map = {c.strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for cand in candidates:
        for low, orig in lower_map.items():
            if cand in low:
                return orig
    return None


def load_gs_lf(raw_dir: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """Load OpenPOM's curated GoodScents + Leffingwell 4,983 x 138 dataset."""
    path = Path(raw_dir) / DATASET_FILENAMES["gs_lf"]
    df = pd.read_csv(path)
    smi_col = _pick_column(list(df.columns), ["nonstereosmiles", "smiles", "canonical_smiles"])
    if smi_col is None:
        raise ValueError(f"Could not locate SMILES column in {path}")
    desc_col = _pick_column(list(df.columns), ["descriptors"])
    meta_cols = {smi_col} | ({desc_col} if desc_col else set())
    descriptor_names = [c for c in df.columns if c not in meta_cols]

    smiles_series = df[smi_col].map(canonicalize_smiles)
    desc_frame = df[descriptor_names].apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(0.0, 1.0).astype(np.float32)
    extra_cols = {"smiles": smiles_series}
    extra_cols["descriptors"] = df[desc_col].fillna("").astype(str) if desc_col else ""
    clean = pd.concat([pd.DataFrame(extra_cols, index=df.index), desc_frame], axis=1)
    clean = clean.dropna(subset=["smiles"]).copy()

    # Deduplicate canonical SMILES without pandas' dict-agg fragmentation warning.
    grouped_desc = clean.groupby("smiles", sort=True)[descriptor_names].max()
    grouped_text = clean.groupby("smiles", sort=True)["descriptors"].first()
    out = pd.concat([grouped_text, grouped_desc], axis=1).reset_index()
    return out, descriptor_names


def _map_taste_text_to_vec(text: str, primary_class: str = "") -> np.ndarray | None:
    """Map ChemTastesDB / FlavorDB taste labels to the 8D basic-taste vector."""
    combined = f"{primary_class} {text}".lower()
    if not combined.strip():
        return None
    vec = np.zeros(TASTE_DIM, dtype=np.float32)
    rules = {
        "sweet": ("sweet",),
        "sour": ("sour", "acidic", "tart", "acid taste", "acid"),
        "bitter": ("bitter",),
        "salty": ("salty", "saline", "salt taste"),
        "umami": ("umami", "savory", "brothy", "glutamate"),
        "tasteless": ("tasteless", "insipid", "no taste"),
        "astringent": ("astringen", "tannic", "puckering"),
        "pungent": ("pungent", "spicy", "hot taste", "burning", "peppery", "tingling"),
    }
    for label, keywords in rules.items():
        if any(kw in combined for kw in keywords):
            # Guard against "non-sweet" / "nonsweet" false positives.
            if label == "sweet" and ("non-sweet" in combined or "nonsweet" in combined):
                if combined.replace("non-sweet", "").replace("nonsweet", "").find("sweet") == -1:
                    continue
            if label == "bitter" and "non-bitter" in combined:
                if combined.replace("non-bitter", "").find("bitter") == -1:
                    continue
            vec[TASTE_LABELS.index(label)] = 1.0
    if vec.sum() == 0.0:
        return None
    return vec


def load_flavordb(raw_dir: str | Path) -> pd.DataFrame:
    """Load Pyrfume's FlavorDB molecules merged with flavor/taste/odor details."""
    raw = Path(raw_dir)
    mol_df = pd.read_csv(raw / DATASET_FILENAMES["flavordb_molecules"])
    det_df = pd.read_csv(raw / DATASET_FILENAMES["flavordb_details"])
    mol_df.columns = [c.strip() for c in mol_df.columns]
    det_df.columns = [c.strip() for c in det_df.columns]

    smi_col = _pick_column(list(mol_df.columns), ["isomericsmiles", "canonicalsmiles", "smiles"])
    cid_col = _pick_column(list(mol_df.columns), ["cid", "unnamed: 0"])
    if smi_col is None or cid_col is None:
        raise ValueError("Unexpected columns in flavordb_molecules.csv")

    mol_df = mol_df.rename(columns={smi_col: "raw_smiles", cid_col: "cid"})
    det_cid = _pick_column(list(det_df.columns), ["cid", "stimulus"])
    if det_cid:
        det_df = det_df.rename(columns={det_cid: "cid"})
        merged = mol_df.merge(det_df, on="cid", how="left")
    else:
        merged = mol_df.copy()

    def _col(cands: list[str]) -> pd.Series:
        name = _pick_column(list(merged.columns), cands)
        if name is None:
            return pd.Series("", index=merged.index)
        return merged[name].fillna("").astype(str).str.strip()

    out = pd.DataFrame(
        {
            "cid": pd.to_numeric(merged["cid"], errors="coerce"),
            "name": _col(["name", "iupacname"]),
            "smiles": merged["raw_smiles"].map(canonicalize_smiles),
            "flavor_profile": _col(["flavor profile:", "flavor profile"]),
            "fema_profile": _col(["fema flavor profile:", "fema flavor profile"]),
            "taste_text": _col(["taste:", "taste"]),
            "odor_text": _col(["odor:", "odor"]),
        }
    )
    out = out.dropna(subset=["smiles"]).drop_duplicates(subset=["smiles"]).reset_index(drop=True)
    return out


def load_chemtastesdb(
    raw_dir: str | Path,
    flavordb_df: pd.DataFrame | None = None,
    include_anchors: bool = True,
) -> pd.DataFrame:
    """Load ChemTastesDB v2.1 Excel sheet and optionally augment with FlavorDB taste notes."""
    path = Path(raw_dir) / DATASET_FILENAMES["chemtastesdb"]
    xl = pd.ExcelFile(path, engine="openpyxl")
    # Pick the largest sheet or one named like database/data.
    chosen_sheet = xl.sheet_names[0]
    for name in xl.sheet_names:
        low = name.lower()
        if any(k in low for k in ("data", "tast", "sheet1")):
            chosen_sheet = name
            break
    df = pd.read_excel(xl, sheet_name=chosen_sheet)
    df.columns = [str(c).strip() for c in df.columns]

    smi_col = _pick_column(list(df.columns), ["canonical smiles", "canonical_smiles", "isomeric smiles", "smiles"])
    cls_col = _pick_column(list(df.columns), ["class taste", "taste class", "taste", "class"])
    sub_col = _pick_column(list(df.columns), ["taste", "subclass", "multitaste", "notes", "comments"])
    name_col = _pick_column(list(df.columns), ["name", "compound", "chemical"])
    if smi_col is None or cls_col is None:
        raise ValueError(f"Could not identify SMILES/taste columns in {path}; got {list(df.columns)}")

    records: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        smi = canonicalize_smiles(row.get(smi_col))
        if not smi:
            continue
        primary = str(row.get(cls_col, "") or "")
        extra = str(row.get(sub_col, "") or "") if sub_col and sub_col != cls_col else ""
        vec = _map_taste_text_to_vec(extra, primary_class=primary)
        if vec is None:
            continue
        nm = str(row.get(name_col, "") or "").strip() if name_col else ""
        if smi in records:
            records[smi]["vec"] = np.maximum(records[smi]["vec"], vec)
        else:
            records[smi] = {"smiles": smi, "name": nm, "vec": vec, "weight": 1.0, "source": "chemtastesdb"}

    # Weakly augment rare classes (sour/salty/astringent/pungent/umami) from FlavorDB Taste text.
    if flavordb_df is not None and not flavordb_df.empty:
        rare_idx = [TASTE_LABELS.index(k) for k in ("sour", "salty", "umami", "astringent", "pungent")]
        for _, row in flavordb_df.iterrows():
            txt = str(row.get("taste_text", "") or "").strip()
            if not txt:
                continue
            vec = _map_taste_text_to_vec(txt)
            if vec is None:
                continue
            smi = row["smiles"]
            if smi in records:
                records[smi]["vec"] = np.maximum(records[smi]["vec"], vec * 0.8)
            elif any(vec[i] > 0 for i in rare_idx):
                records[smi] = {
                    "smiles": smi,
                    "name": str(row.get("name", "") or ""),
                    "vec": vec,
                    "weight": 0.6,
                    "source": "flavordb_weak",
                }

    if include_anchors:
        for item in CORE_ANCHORS:
            if not item.get("taste"):
                continue
            smi = canonicalize_smiles(item["smiles"])
            if not smi:
                continue
            vec = make_taste_array(item["taste"])
            records[smi] = {"smiles": smi, "name": item["name"], "vec": vec, "weight": 2.0, "source": "anchor"}

    rows = []
    for rec in records.values():
        entry = {
            "smiles": rec["smiles"],
            "name": rec["name"],
            "sample_weight": float(rec["weight"]),
            "source": rec["source"],
        }
        for i, label in enumerate(TASTE_LABELS):
            entry[label] = float(rec["vec"][i])
        rows.append(entry)
    return pd.DataFrame(rows)


def _norm_mix_key(dataset: Any, label: Any) -> str:
    ds = str(dataset).strip().lower()
    lbl = str(label).strip()
    try:
        lbl = str(int(float(lbl)))
    except ValueError:
        pass
    return f"{ds}::{lbl}"


def load_pommix(raw_dir: str | Path) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Load POMMix mixture definitions and pairwise human dissimilarity labels."""
    raw = Path(raw_dir)
    defs_df = pd.read_csv(raw / DATASET_FILENAMES["pommix_smiles"])
    pairs_df = pd.read_csv(raw / DATASET_FILENAMES["pommix_pairs"])

    smi_cols = [c for c in defs_df.columns if c.lower().startswith("smi_")]
    ds_col = _pick_column(list(defs_df.columns), ["dataset"])
    lbl_col = _pick_column(list(defs_df.columns), ["mixture label", "label"])
    if ds_col is None or lbl_col is None or not smi_cols:
        raise ValueError("Unexpected columns in pommix_mixture_smi_definitions.csv")

    mix_map: dict[str, list[str]] = {}
    for _, row in defs_df.iterrows():
        key = _norm_mix_key(row[ds_col], row[lbl_col])
        smis = []
        for c in smi_cols:
            s = canonicalize_smiles(row.get(c))
            if s:
                smis.append(s)
        if smis:
            mix_map[key] = smis

    p_ds = _pick_column(list(pairs_df.columns), ["dataset"])
    p_m1 = _pick_column(list(pairs_df.columns), ["mixture 1", "mix1"])
    p_m2 = _pick_column(list(pairs_df.columns), ["mixture 2", "mix2"])
    p_val = _pick_column(list(pairs_df.columns), ["experimental values", "value", "distance", "dissimilarity"])
    if not all([p_ds, p_m1, p_m2, p_val]):
        raise ValueError(f"Unexpected columns in pommix_mixtures_combined.csv: {list(pairs_df.columns)}")

    out_rows = []
    for _, row in pairs_df.iterrows():
        k1 = _norm_mix_key(row[p_ds], row[p_m1])
        k2 = _norm_mix_key(row[p_ds], row[p_m2])
        val = pd.to_numeric(row[p_val], errors="coerce")
        if k1 in mix_map and k2 in mix_map and pd.notna(val):
            out_rows.append({"dataset": str(row[p_ds]).strip(), "mix_1": k1, "mix_2": k2, "target": float(val)})
    return pd.DataFrame(out_rows), mix_map


def load_gras_whitelist(raw_dir: str | Path) -> tuple[set[str], set[int]]:
    """Return canonical SMILES and positive PubChem CIDs from FEMA GRAS."""
    path = Path(raw_dir) / DATASET_FILENAMES["gras_molecules"]
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    smi_col = _pick_column(list(df.columns), ["isomericsmiles", "smiles"])
    cid_col = _pick_column(list(df.columns), ["cid", "unnamed: 0"])
    smiles_set: set[str] = set()
    cid_set: set[int] = set()
    if smi_col:
        for s in df[smi_col]:
            cs = canonicalize_smiles(s)
            if cs:
                smiles_set.add(cs)
    if cid_col:
        for c in pd.to_numeric(df[cid_col], errors="coerce").dropna():
            if int(c) > 0:
                cid_set.add(int(c))
    # Include curated food-grade anchor tastants (sucrose, citric acid, NaCl, etc.).
    for item in CORE_ANCHORS:
        if item.get("gras", True):
            cs = canonicalize_smiles(item["smiles"])
            if cs:
                smiles_set.add(cs)
    return smiles_set, cid_set


def load_flavorgraph(
    raw_dir: str | Path,
) -> tuple[pd.DataFrame, dict[str, set[int]], dict[int, str], dict[str, list[str]]]:
    """Load FlavorGraph nodes/edges and return ingredient->CIDs and CID->name maps."""
    raw = Path(raw_dir)
    nodes = pd.read_csv(raw / DATASET_FILENAMES["flavorgraph_nodes"])
    edges = pd.read_csv(raw / DATASET_FILENAMES["flavorgraph_edges"])
    nodes["node_id"] = nodes["node_id"].astype(str)
    id_to_row = {r["node_id"]: r for _, r in nodes.iterrows()}

    cid_to_name: dict[int, str] = {}
    for _, r in nodes[nodes["node_type"] == "compound"].iterrows():
        cid_val = pd.to_numeric(r.get("id"), errors="coerce")
        if pd.notna(cid_val) and int(cid_val) > 0:
            cid_to_name[int(cid_val)] = str(r["name"]).replace("_", " ").strip()

    ingr_to_cids: dict[str, set[int]] = defaultdict(set)
    ingr_neighbors: dict[str, list[str]] = defaultdict(list)
    for _, r in edges.iterrows():
        u, v, et = str(r["id_1"]), str(r["id_2"]), str(r["edge_type"])
        ru, rv = id_to_row.get(u), id_to_row.get(v)
        if ru is None or rv is None:
            continue
        if et == "ingr-fcomp":
            ingr_r, comp_r = (ru, rv) if ru["node_type"] == "ingredient" else (rv, ru)
            cid_val = pd.to_numeric(comp_r.get("id"), errors="coerce")
            if pd.notna(cid_val) and int(cid_val) > 0:
                ingr_to_cids[str(ingr_r["name"])].add(int(cid_val))
        elif et == "ingr-ingr":
            ingr_neighbors[str(ru["name"])].append(str(rv["name"]))
            ingr_neighbors[str(rv["name"])].append(str(ru["name"]))

    return nodes, dict(ingr_to_cids), cid_to_name, dict(ingr_neighbors)


def build_master_molecule_table(raw_dir: str | Path) -> pd.DataFrame:
    """Create a deduplicated molecule table spanning GS-LF, FlavorDB, ChemTastesDB, GRAS, and anchors."""
    gs_df, _ = load_gs_lf(raw_dir)
    fdb_df = load_flavordb(raw_dir)
    taste_df = load_chemtastesdb(raw_dir, flavordb_df=None, include_anchors=True)
    gras_smiles, gras_cids = load_gras_whitelist(raw_dir)
    _, _, fg_cid_to_name, _ = load_flavorgraph(raw_dir)

    table: dict[str, dict[str, Any]] = {}

    def _upsert(smi: str, source: str, **kwargs: Any) -> None:
        rec = table.get(smi)
        if rec is None:
            rec = {
                "smiles": smi,
                "cid": -1,
                "name": "",
                "flavor_text": "",
                "taste_text": "",
                "odor_text": "",
                "is_gras": False,
                "sources": set(),
            }
            table[smi] = rec
        rec["sources"].add(source)
        for k, v in kwargs.items():
            if v is None or (not isinstance(v, (bool, set, list, dict)) and pd.isna(v)):
                continue
            if v == "" or (k == "cid" and int(v) <= 0):
                continue
            if k == "cid":
                if rec["cid"] <= 0:
                    rec["cid"] = int(v)
            elif k == "is_gras":
                rec["is_gras"] = bool(rec["is_gras"] or v)
            elif k == "name":
                if not rec["name"]:
                    rec["name"] = str(v).strip()
            else:
                if not rec[k]:
                    rec[k] = str(v).strip()

    # Anchors first so their readable names take precedence.
    for item in CORE_ANCHORS:
        cs = canonicalize_smiles(item["smiles"])
        if cs:
            _upsert(cs, "anchor", name=item["name"], is_gras=item.get("gras", True), flavor_text=item.get("role", ""))

    for _, r in fdb_df.iterrows():
        _upsert(
            r["smiles"],
            "flavordb",
            cid=r["cid"],
            name=r["name"],
            flavor_text=r["flavor_profile"] or r["fema_profile"],
            taste_text=r["taste_text"],
            odor_text=r["odor_text"],
        )

    for _, r in gs_df.iterrows():
        _upsert(r["smiles"], "gs_lf", odor_text=r.get("descriptors", ""))

    for _, r in taste_df.iterrows():
        _upsert(r["smiles"], "chemtastesdb", name=r.get("name", ""))

    # Tag GRAS status via SMILES or positive PubChem CID.
    for smi, rec in table.items():
        if smi in gras_smiles or (rec["cid"] > 0 and rec["cid"] in gras_cids):
            rec["is_gras"] = True
        if not rec["name"] and rec["cid"] in fg_cid_to_name:
            rec["name"] = fg_cid_to_name[rec["cid"]]

    # Add remaining GRAS SMILES that weren't already present.
    gras_df = pd.read_csv(Path(raw_dir) / DATASET_FILENAMES["gras_molecules"])
    gras_df.columns = [c.strip() for c in gras_df.columns]
    g_smi = _pick_column(list(gras_df.columns), ["isomericsmiles", "smiles"])
    g_cid = _pick_column(list(gras_df.columns), ["cid", "unnamed: 0"])
    g_name = _pick_column(list(gras_df.columns), ["name", "iupacname"])
    if g_smi:
        for _, r in gras_df.iterrows():
            cs = canonicalize_smiles(r[g_smi])
            if cs:
                _upsert(
                    cs,
                    "gras",
                    cid=r.get(g_cid) if g_cid else -1,
                    name=r.get(g_name, "") if g_name else "",
                    is_gras=True,
                )

    rows = []
    for rec in table.values():
        rec["sources"] = ",".join(sorted(rec["sources"]))
        rows.append(rec)
    out = pd.DataFrame(rows).sort_values(["is_gras", "cid"], ascending=[False, True]).reset_index(drop=True)
    return out
