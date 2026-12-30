"""Training pipeline for POMModel, TasteModel, CheMixEncoder, and offline library encoding."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from llmtaste.chemistry.datasets import (
    build_master_molecule_table,
    load_chemtastesdb,
    load_flavordb,
    load_flavorgraph,
    load_gs_lf,
    load_pommix,
)
from llmtaste.chemistry.featurizer import MolGraph, MolGraphFeaturizer, collate_mol_graphs
from llmtaste.chemistry.models import CheMixEncoder, CheMixSimilarityModel, POMModel, TasteModel
from llmtaste.schema import AROMA_DIM, TASTE_LABELS, l2_normalize


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preferred: str | None = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class _MolLabelDataset(Dataset):
    def __init__(self, graphs: list[MolGraph], labels: np.ndarray, weights: np.ndarray | None = None) -> None:
        self.graphs = graphs
        self.labels = labels.astype(np.float32)
        self.weights = weights.astype(np.float32) if weights is not None else np.ones(len(graphs), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, idx: int):
        return self.graphs[idx], self.labels[idx], self.weights[idx]


def _collate_mol_labels(batch):
    graphs, labels, weights = zip(*batch)
    return (
        collate_mol_graphs(list(graphs)),
        torch.from_numpy(np.stack(labels)),
        torch.tensor(weights, dtype=torch.float32),
    )


def _featurize_dataframe(
    smiles_list: list[str],
    featurizer: MolGraphFeaturizer,
) -> tuple[list[int], list[MolGraph]]:
    keep_idx: list[int] = []
    graphs: list[MolGraph] = []
    for i, s in enumerate(smiles_list):
        g = featurizer.featurize(s)
        if g is not None:
            keep_idx.append(i)
            graphs.append(g)
    return keep_idx, graphs


def _macro_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    aucs = []
    y_bin = (y_true >= 0.5).astype(np.int32)
    for j in range(y_bin.shape[1]):
        col = y_bin[:, j]
        if col.min() < col.max():
            aucs.append(float(roc_auc_score(col, y_prob[:, j])))
    return float(np.mean(aucs)) if aucs else 0.0


def _compute_pos_weight(labels: np.ndarray, max_weight: float = 6.0) -> torch.Tensor:
    y = (labels >= 0.5).astype(np.float32)
    pos = y.sum(axis=0).clip(min=1.0)
    neg = (len(y) - y.sum(axis=0)).clip(min=1.0)
    pw = np.log1p(neg / pos).clip(1.0, max_weight)
    return torch.from_numpy(pw.astype(np.float32))


def train_pom(
    raw_dir: str | Path,
    out_dir: str | Path,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    hidden_dim: int = 256,
    num_layers: int = 4,
    dropout: float = 0.12,
    val_ratio: float = 0.12,
    seed: int = 42,
    device: str | None = None,
) -> tuple[POMModel, list[str], dict[str, Any]]:
    """Train POMModel on OpenPOM's curated GS-LF 4,983 x 138 dataset."""
    seed_everything(seed)
    dev = get_device(device)
    df, desc_names = load_gs_lf(raw_dir)
    featurizer = MolGraphFeaturizer(cache=False)
    keep, graphs = _featurize_dataframe(df["smiles"].tolist(), featurizer)
    labels = df.iloc[keep][desc_names].to_numpy(dtype=np.float32)

    perm = np.random.permutation(len(graphs))
    n_val = max(1, int(len(graphs) * val_ratio))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    tr_loader = DataLoader(
        _MolLabelDataset([graphs[i] for i in tr_idx], labels[tr_idx]),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate_mol_labels,
    )
    val_loader = DataLoader(
        _MolLabelDataset([graphs[i] for i in val_idx], labels[val_idx]),
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=_collate_mol_labels,
    )

    model = POMModel(
        num_descriptors=len(desc_names),
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        embed_dim=AROMA_DIM,
        dropout=dropout,
    ).to(dev)
    pos_weight = _compute_pos_weight(labels[tr_idx]).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history = []

    print(f"[POM] Training on {len(tr_idx)} train / {len(val_idx)} val molecules ({len(desc_names)} descriptors) on {dev}")
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for bg, y, _ in tr_loader:
            bg, y = bg.to(dev), y.to(dev)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(bg)
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss.item()) * bg.num_graphs
        scheduler.step()
        tr_loss /= len(tr_idx)

        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for bg, y, _ in val_loader:
                logits, _ = model(bg.to(dev))
                ys.append(y.numpy())
                ps.append(torch.sigmoid(logits).cpu().numpy())
        val_auc = _macro_roc_auc(np.concatenate(ys), np.concatenate(ps))
        history.append({"epoch": ep, "train_loss": tr_loss, "val_auc": val_auc})
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = copy.deepcopy(model.state_dict())
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  epoch {ep:02d}/{epochs} | loss={tr_loss:.4f} | val_macro_auc={val_auc:.4f} (best={best_auc:.4f})")

    model.load_state_dict(best_state)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": model.config,
            "state_dict": model.cpu().state_dict(),
            "descriptor_names": desc_names,
            "best_val_auc": best_auc,
        },
        out / "pom_model.pt",
    )
    model.to(dev)
    return model, desc_names, {"best_val_auc": best_auc, "n_train": len(tr_idx), "n_val": len(val_idx), "history": history}


def train_taste(
    raw_dir: str | Path,
    out_dir: str | Path,
    pom_model: POMModel | None = None,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 8e-4,
    val_ratio: float = 0.12,
    seed: int = 42,
    device: str | None = None,
) -> tuple[TasteModel, dict[str, Any]]:
    """Train 8D TasteModel on ChemTastesDB v2.1 + FlavorDB rare-taste augmentation."""
    seed_everything(seed)
    dev = get_device(device)
    fdb_df = load_flavordb(raw_dir)
    df = load_chemtastesdb(raw_dir, flavordb_df=fdb_df, include_anchors=True)
    featurizer = MolGraphFeaturizer(cache=False)
    keep, graphs = _featurize_dataframe(df["smiles"].tolist(), featurizer)
    sub = df.iloc[keep].reset_index(drop=True)
    labels = sub[list(TASTE_LABELS)].to_numpy(dtype=np.float32)
    weights = sub["sample_weight"].to_numpy(dtype=np.float32)

    perm = np.random.permutation(len(graphs))
    n_val = max(1, int(len(graphs) * val_ratio))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    # Keep curated anchor tastants inside training.
    anchor_mask = (sub["source"] == "anchor").to_numpy()
    tr_idx = np.array([i for i in range(len(graphs)) if i in set(tr_idx) or anchor_mask[i]])
    val_idx = np.array([i for i in val_idx if not anchor_mask[i]])
    if len(val_idx) == 0:
        val_idx = tr_idx[:1]

    tr_loader = DataLoader(
        _MolLabelDataset([graphs[i] for i in tr_idx], labels[tr_idx], weights[tr_idx]),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate_mol_labels,
    )
    val_loader = DataLoader(
        _MolLabelDataset([graphs[i] for i in val_idx], labels[val_idx], weights[val_idx]),
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=_collate_mol_labels,
    )

    hidden_dim = pom_model.config["hidden_dim"] if pom_model is not None else 256
    num_layers = pom_model.config["num_layers"] if pom_model is not None else 4
    model = TasteModel(hidden_dim=hidden_dim, num_layers=num_layers, embed_dim=AROMA_DIM).to(dev)
    if pom_model is not None:
        model.load_pom_backbone(pom_model)
        print("[Taste] Initialized backbone weights from pretrained POMModel.")

    pos_weight = _compute_pos_weight(labels[tr_idx], max_weight=15.0).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    print(f"[Taste] Training on {len(tr_idx)} train / {len(val_idx)} val tastants (8D) on {dev}")
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for bg, y, sw in tr_loader:
            bg, y, sw = bg.to(dev), y.to(dev), sw.to(dev)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(bg)
            per_el = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight, reduction="none")
            loss = (per_el.mean(dim=-1) * sw).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss.item()) * bg.num_graphs
        scheduler.step()
        tr_loss /= len(tr_idx)

        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for bg, y, _ in val_loader:
                logits, _ = model(bg.to(dev))
                ys.append(y.numpy())
                ps.append(torch.sigmoid(logits).cpu().numpy())
        val_auc = _macro_roc_auc(np.concatenate(ys), np.concatenate(ps))
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = copy.deepcopy(model.state_dict())
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  epoch {ep:02d}/{epochs} | loss={tr_loss:.4f} | val_macro_auc={val_auc:.4f} (best={best_auc:.4f})")

    model.load_state_dict(best_state)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": model.config,
            "state_dict": model.cpu().state_dict(),
            "taste_labels": list(TASTE_LABELS),
            "best_val_auc": best_auc,
        },
        out / "taste_model.pt",
    )
    model.to(dev)
    return model, {"best_val_auc": best_auc, "n_train": len(tr_idx), "n_val": len(val_idx)}


@torch.no_grad()
def _embed_smiles_pom(
    smiles_list: list[str],
    pom_model: POMModel,
    batch_size: int = 256,
    device: torch.device = torch.device("cpu"),
) -> tuple[np.ndarray, np.ndarray]:
    pom_model.eval()
    featurizer = MolGraphFeaturizer(cache=False)
    n = len(smiles_list)
    n_desc = pom_model.config["num_descriptors"]
    aroma = np.zeros((n, AROMA_DIM), dtype=np.float32)
    desc = np.zeros((n, n_desc), dtype=np.float32)

    buf_idx: list[int] = []
    buf_g: list[MolGraph] = []

    def _flush() -> None:
        if not buf_g:
            return
        bg = collate_mol_graphs(buf_g).to(device)
        logits, z = pom_model(bg)
        aroma[buf_idx] = z.cpu().numpy()
        desc[buf_idx] = torch.sigmoid(logits).cpu().numpy()
        buf_idx.clear()
        buf_g.clear()

    for i, s in enumerate(smiles_list):
        g = featurizer.featurize(s)
        if g is not None:
            buf_idx.append(i)
            buf_g.append(g)
            if len(buf_g) >= batch_size:
                _flush()
    _flush()
    return aroma, desc


@torch.no_grad()
def _embed_smiles_taste(
    smiles_list: list[str],
    taste_model: TasteModel,
    batch_size: int = 256,
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    taste_model.eval()
    featurizer = MolGraphFeaturizer(cache=False)
    n = len(smiles_list)
    taste = np.zeros((n, len(TASTE_LABELS)), dtype=np.float32)
    buf_idx: list[int] = []
    buf_g: list[MolGraph] = []

    def _flush() -> None:
        if not buf_g:
            return
        bg = collate_mol_graphs(buf_g).to(device)
        logits, _ = taste_model(bg)
        taste[buf_idx] = torch.sigmoid(logits).cpu().numpy()
        buf_idx.clear()
        buf_g.clear()

    for i, s in enumerate(smiles_list):
        g = featurizer.featurize(s)
        if g is not None:
            buf_idx.append(i)
            buf_g.append(g)
            if len(buf_g) >= batch_size:
                _flush()
    _flush()
    return taste


def _pad_mixtures(arrs: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = len(arrs)
    max_len = max(a.shape[0] for a in arrs)
    dim = arrs[0].shape[1]
    out = np.zeros((bsz, max_len, dim), dtype=np.float32)
    mask = np.zeros((bsz, max_len), dtype=bool)
    for i, a in enumerate(arrs):
        out[i, : a.shape[0]] = a
        mask[i, : a.shape[0]] = True
    return torch.from_numpy(out), torch.from_numpy(mask)


def _pearson_corr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    vx = x - x.mean()
    vy = y - y.mean()
    return (vx * vy).sum() / (torch.sqrt((vx**2).sum()) * torch.sqrt((vy**2).sum()) + 1e-8)


def train_chemix(
    raw_dir: str | Path,
    out_dir: str | Path,
    pom_model: POMModel,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 5e-4,
    val_ratio: float = 0.15,
    seed: int = 42,
    device: str | None = None,
) -> tuple[CheMixEncoder, dict[str, Any]]:
    """Train CheMixEncoder on POMMix human olfactory mixture similarity pairs."""
    seed_everything(seed)
    dev = get_device(device)
    pairs_df, mix_map = load_pommix(raw_dir)
    if pairs_df.empty:
        raise RuntimeError("No valid POMMix mixture pairs were loaded.")

    uniq_smiles = sorted({s for smis in mix_map.values() for s in smis})
    smi_embeds, _ = _embed_smiles_pom(uniq_smiles, pom_model.to(dev), device=dev)
    smi_to_vec = {s: smi_embeds[i] for i, s in enumerate(uniq_smiles) if np.linalg.norm(smi_embeds[i]) > 1e-6}

    mix_embeds: dict[str, np.ndarray] = {}
    for k, smis in mix_map.items():
        vecs = [smi_to_vec[s] for s in smis if s in smi_to_vec]
        if vecs:
            mix_embeds[k] = np.stack(vecs)

    pairs_df = pairs_df[pairs_df["mix_1"].isin(mix_embeds) & pairs_df["mix_2"].isin(mix_embeds)].reset_index(drop=True)
    # Normalize target to [0, 1] per dataset if needed.
    targets = pairs_df["target"].to_numpy(dtype=np.float32)
    t_min, t_max = float(targets.min()), float(targets.max())
    if t_max > 1.0 or t_min < 0.0:
        targets = (targets - t_min) / max(t_max - t_min, 1e-8)

    items = [(mix_embeds[r["mix_1"]], mix_embeds[r["mix_2"]], float(targets[i])) for i, r in pairs_df.iterrows()]
    perm = np.random.permutation(len(items))
    n_val = max(2, int(len(items) * val_ratio))
    val_items = [items[i] for i in perm[:n_val]]
    tr_items = [items[i] for i in perm[n_val:]]

    model = CheMixSimilarityModel(CheMixEncoder(embed_dim=AROMA_DIM)).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_r = -2.0
    best_state = copy.deepcopy(model.encoder.state_dict())
    print(f"[CheMix] Training on {len(tr_items)} train / {len(val_items)} val mixture pairs on {dev}")

    for ep in range(1, epochs + 1):
        model.train()
        random.shuffle(tr_items)
        tr_loss = 0.0
        for start in range(0, len(tr_items), batch_size):
            chunk = tr_items[start : start + batch_size]
            ea, ma = _pad_mixtures([c[0] for c in chunk])
            eb, mb = _pad_mixtures([c[1] for c in chunk])
            y = torch.tensor([c[2] for c in chunk], dtype=torch.float32, device=dev)
            optimizer.zero_grad(set_to_none=True)
            ea_d, ma_d = ea.to(dev), ma.to(dev)
            eb_d, mb_d = eb.to(dev), mb.to(dev)
            pred = model(ea_d, ma_d, eb_d, mb_d)
            # Keep CheMix anchored to the 256D POM hypersphere (prevent orthogonal drift)
            # so POM's 138D descriptor head and single-molecule NNLS stay aligned.
            za = model.encoder(ea_d, ma_d)
            zb = model.encoder(eb_d, mb_d)
            mean_a = F.normalize((ea_d * ma_d.unsqueeze(-1)).sum(dim=1), dim=-1, eps=1e-8)
            mean_b = F.normalize((eb_d * mb_d.unsqueeze(-1)).sum(dim=1), dim=-1, eps=1e-8)
            anchor_loss = 0.5 * ((1.0 - (za * mean_a).sum(dim=-1)).mean() + (1.0 - (zb * mean_b).sum(dim=-1)).mean())
            loss = F.mse_loss(pred, y) + 0.5 * (1.0 - _pearson_corr(pred, y)) + 0.5 * anchor_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss.item()) * len(chunk)
        scheduler.step()
        tr_loss /= len(tr_items)

        model.eval()
        with torch.no_grad():
            ea, ma = _pad_mixtures([c[0] for c in val_items])
            eb, mb = _pad_mixtures([c[1] for c in val_items])
            y = torch.tensor([c[2] for c in val_items], dtype=torch.float32, device=dev)
            pred = model(ea.to(dev), ma.to(dev), eb.to(dev), mb.to(dev))
            val_r = float(_pearson_corr(pred, y).item())
            val_rmse = float(torch.sqrt(F.mse_loss(pred, y)).item())
        if val_r > best_r:
            best_r = val_r
            best_state = copy.deepcopy(model.encoder.state_dict())
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  epoch {ep:02d}/{epochs} | loss={tr_loss:.4f} | val_r={val_r:.4f} | val_rmse={val_rmse:.4f}")

    model.encoder.load_state_dict(best_state)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": model.encoder.config,
            "state_dict": model.encoder.cpu().state_dict(),
            "best_val_pearson_r": best_r,
        },
        out / "chemix_model.pt",
    )
    model.encoder.to(dev)
    return model.encoder, {"best_val_pearson_r": best_r, "n_train": len(tr_items), "n_val": len(val_items)}


@torch.no_grad()
def encode_library(
    raw_dir: str | Path,
    out_dir: str | Path,
    pom_model: POMModel,
    taste_model: TasteModel,
    chemix: CheMixEncoder | None,
    descriptor_names: list[str],
    idf_power: float = 2.5,
    use_chemix_for_ingredients: bool = False,
    device: str | None = None,
) -> Path:
    """Encode all unique molecules and TF-IDF weighted FlavorGraph hub ingredients."""
    dev = get_device(device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("[Encode] Building master molecule table...")
    mol_df = build_master_molecule_table(raw_dir)
    smiles_list = mol_df["smiles"].tolist()
    print(f"[Encode] Encoding {len(smiles_list)} unique molecules ({int(mol_df['is_gras'].sum())} GRAS)...")

    mol_aroma, mol_desc = _embed_smiles_pom(smiles_list, pom_model.to(dev), batch_size=256, device=dev)
    mol_taste = _embed_smiles_taste(smiles_list, taste_model.to(dev), batch_size=256, device=dev)

    valid = np.linalg.norm(mol_aroma, axis=1) > 1e-6
    mol_df = mol_df.loc[valid].reset_index(drop=True)
    mol_aroma = l2_normalize(mol_aroma[valid])
    mol_desc = mol_desc[valid]
    mol_taste = mol_taste[valid]

    mol_df.to_parquet(out / "molecules_encoded.parquet", index=False)
    np.save(out / "mol_aroma_pom.npy", mol_aroma)
    np.save(out / "mol_aroma_desc.npy", mol_desc)
    np.save(out / "mol_taste.npy", mol_taste)

    # Encode FlavorGraph hub ingredients using IDF^p * (1 - p_odorless) weighting so
    # ubiquitous vitamins/aldehydes do not drown out characteristic flavor compounds.
    print(f"[Encode] Aggregating FlavorGraph ingredients (IDF power={idf_power}, odorless-downweighted)...")
    _, ingr_to_cids, _, _ = load_flavorgraph(raw_dir)
    cid_to_idx: dict[int, int] = {}
    for i, c in enumerate(mol_df["cid"].tolist()):
        if int(c) > 0 and int(c) not in cid_to_idx:
            cid_to_idx[int(c)] = i

    odorless_col = descriptor_names.index("odorless") if "odorless" in descriptor_names else None

    df_counter: Counter[int] = Counter()
    matched_ingrs: dict[str, list[int]] = {}
    for ingr_name, cids in ingr_to_cids.items():
        matched = [c for c in cids if c in cid_to_idx]
        if matched:
            matched_ingrs[ingr_name] = matched
            for c in matched:
                df_counter[c] += 1
    n_ingrs = len(matched_ingrs)

    if use_chemix_for_ingredients and chemix is not None:
        chemix = chemix.eval().to(dev)

    ingr_rows = []
    ingr_aromas = []
    ingr_descs = []
    ingr_tastes = []
    for ingr_name, cids in tqdm(sorted(matched_ingrs.items()), desc="Ingredients", leave=False):
        idxs = [cid_to_idx[c] for c in cids]
        sub_a = mol_aroma[idxs]
        idf_w = np.array(
            [(math.log((n_ingrs + 1.0) / (df_counter[c] + 1.0)) + 1.0) ** idf_power for c in cids],
            dtype=np.float32,
        )
        if odorless_col is not None:
            odor_factor = np.clip(1.0 - mol_desc[idxs, odorless_col], 0.05, 1.0).astype(np.float32)
            aroma_w = idf_w * odor_factor
        else:
            aroma_w = idf_w
        aroma_w = aroma_w / max(float(aroma_w.sum()), 1e-8)

        if use_chemix_for_ingredients and chemix is not None:
            ea = torch.from_numpy(sub_a[None, :, :]).float().to(dev)
            ma = torch.ones((1, len(idxs)), dtype=torch.bool, device=dev)
            wt = torch.from_numpy(aroma_w[None, :]).float().to(dev)
            z = chemix(ea, ma, wt)[0].cpu().numpy()
        else:
            z = l2_normalize((sub_a * aroma_w[:, None]).sum(axis=0))

        d = (mol_desc[idxs] * aroma_w[:, None]).sum(axis=0)
        # Keep non-volatile tastants (like sugars/acids) weighted by IDF without odorless penalty.
        taste_w = idf_w / max(float(idf_w.sum()), 1e-8)
        t_weighted = (mol_taste[idxs] * taste_w[:, None]).sum(axis=0)
        t_peak = np.percentile(mol_taste[idxs], 85, axis=0)
        t = np.clip(0.55 * t_weighted + 0.45 * t_peak, 0.0, 1.0)

        ingr_rows.append(
            {
                "name": ingr_name,
                "num_compounds": len(idxs),
                "total_fg_cids": len(ingr_to_cids[ingr_name]),
            }
        )
        ingr_aromas.append(z)
        ingr_descs.append(d)
        ingr_tastes.append(t)

    if ingr_rows:
        ingr_df = pd.DataFrame(ingr_rows)
        ingr_df.to_parquet(out / "ingredients_encoded.parquet", index=False)
        np.save(out / "ingr_aroma_pom.npy", l2_normalize(np.stack(ingr_aromas).astype(np.float32)))
        np.save(out / "ingr_aroma_desc.npy", np.stack(ingr_descs).astype(np.float32))
        np.save(out / "ingr_taste.npy", np.stack(ingr_tastes).astype(np.float32))
        print(f"[Encode] Saved {len(ingr_df)} FlavorGraph hub ingredients.")

    meta = {
        "descriptor_names": descriptor_names,
        "taste_labels": list(TASTE_LABELS),
        "num_molecules": len(mol_df),
        "num_gras": int(mol_df["is_gras"].sum()),
        "num_ingredients": len(ingr_rows),
        "aroma_dim": AROMA_DIM,
        "idf_power": idf_power,
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Encode] Complete. Artifacts written to {out.resolve()}")
    return out


def run_all(
    raw_dir: str | Path = "data/raw",
    out_dir: str | Path = "data/processed",
    pom_epochs: int = 100,
    taste_epochs: int = 60,
    chemix_epochs: int = 50,
    idf_power: float = 2.5,
    device: str | None = None,
) -> dict[str, Any]:
    pom_model, desc_names, pom_stats = train_pom(raw_dir, out_dir, epochs=pom_epochs, device=device)
    taste_model, taste_stats = train_taste(raw_dir, out_dir, pom_model=pom_model, epochs=taste_epochs, device=device)
    chemix, chemix_stats = train_chemix(raw_dir, out_dir, pom_model=pom_model, epochs=chemix_epochs, device=device)
    encode_library(raw_dir, out_dir, pom_model, taste_model, chemix, desc_names, idf_power=idf_power, device=device)
    return {
        "pom": {"best_val_auc": pom_stats["best_val_auc"]},
        "taste": taste_stats,
        "chemix": chemix_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LLMTaste Step 1 chemistry encoders & encode library.")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--out-dir", type=str, default="data/processed")
    parser.add_argument("--pom-epochs", type=int, default=35)
    parser.add_argument("--taste-epochs", type=int, default=35)
    parser.add_argument("--chemix-epochs", type=int, default=30)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    stats = run_all(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        pom_epochs=args.pom_epochs,
        taste_epochs=args.taste_epochs,
        chemix_epochs=args.chemix_epochs,
        device=args.device,
    )
    print("\nSummary:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
