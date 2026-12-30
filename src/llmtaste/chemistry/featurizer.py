"""RDKit SMILES -> pure-PyTorch molecular graph featurizer (no DGL/PyG required)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

# Common elements in food, aroma, and ionic tastants (NaCl, KCl, Ca/Mg salts).
ATOM_LIST: tuple[int, ...] = (6, 7, 8, 16, 9, 15, 17, 35, 53, 11, 19, 20, 12)
DEGREE_LIST: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
CHARGE_LIST: tuple[int, ...] = (-2, -1, 0, 1, 2)
HYBRID_LIST = (
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
)
NUM_HS_LIST: tuple[int, ...] = (0, 1, 2, 3, 4)
BOND_TYPES = (
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
)
STEREO_TYPES = (
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
)

ATOM_FEAT_DIM = (
    (len(ATOM_LIST) + 1)
    + (len(DEGREE_LIST) + 1)
    + (len(CHARGE_LIST) + 1)
    + (len(HYBRID_LIST) + 1)
    + (len(NUM_HS_LIST) + 1)
    + 3  # aromatic, in_ring, scaled mass
)
BOND_FEAT_DIM = len(BOND_TYPES) + (len(STEREO_TYPES) + 1) + 2  # conjugated, in_ring


def _one_hot(value, choices: Sequence) -> list[float]:
    vec = [0.0] * (len(choices) + 1)
    try:
        idx = choices.index(value)
    except ValueError:
        idx = len(choices)
    vec[idx] = 1.0
    return vec


def canonicalize_smiles(smiles: str | None) -> str | None:
    """Parse and canonicalize a SMILES string; return None if invalid."""
    if not isinstance(smiles, str):
        return None
    s = smiles.strip()
    if not s:
        return None
    mol = Chem.MolFromSmiles(s)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def atom_features(atom: Chem.Atom) -> list[float]:
    return (
        _one_hot(atom.GetAtomicNum(), ATOM_LIST)
        + _one_hot(atom.GetTotalDegree(), DEGREE_LIST)
        + _one_hot(atom.GetFormalCharge(), CHARGE_LIST)
        + _one_hot(atom.GetHybridization(), HYBRID_LIST)
        + _one_hot(atom.GetTotalNumHs(), NUM_HS_LIST)
        + [
            1.0 if atom.GetIsAromatic() else 0.0,
            1.0 if atom.IsInRing() else 0.0,
            float(atom.GetMass()) * 0.01,
        ]
    )


def bond_features(bond: Chem.Bond) -> list[float]:
    bt = [1.0 if bond.GetBondType() == t else 0.0 for t in BOND_TYPES]
    return (
        bt
        + _one_hot(bond.GetStereo(), STEREO_TYPES)
        + [
            1.0 if bond.GetIsConjugated() else 0.0,
            1.0 if bond.IsInRing() else 0.0,
        ]
    )


@dataclass
class MolGraph:
    """Single molecular graph represented as contiguous NumPy arrays."""

    node_x: np.ndarray     # (N, ATOM_FEAT_DIM) float32
    edge_index: np.ndarray  # (2, E) int64
    edge_attr: np.ndarray   # (E, BOND_FEAT_DIM) float32

    @property
    def num_nodes(self) -> int:
        return int(self.node_x.shape[0])


@dataclass
class BatchedMolGraph:
    """Disjoint union of molecular graphs for batched message passing."""

    node_x: torch.Tensor      # (sum_N, ATOM_FEAT_DIM) float32
    edge_index: torch.Tensor  # (2, sum_E) int64
    edge_attr: torch.Tensor   # (sum_E, BOND_FEAT_DIM) float32
    batch: torch.Tensor       # (sum_N,) int64 graph index per node
    num_graphs: int

    def to(self, device: torch.device | str) -> "BatchedMolGraph":
        return BatchedMolGraph(
            node_x=self.node_x.to(device, non_blocking=True),
            edge_index=self.edge_index.to(device, non_blocking=True),
            edge_attr=self.edge_attr.to(device, non_blocking=True),
            batch=self.batch.to(device, non_blocking=True),
            num_graphs=self.num_graphs,
        )


class MolGraphFeaturizer:
    """Convert SMILES strings to MolGraph objects with optional caching."""

    def __init__(self, cache: bool = True) -> None:
        self._cache: dict[str, MolGraph | None] | None = {} if cache else None

    def featurize(self, smiles: str) -> MolGraph | None:
        if self._cache is not None and smiles in self._cache:
            return self._cache[smiles]

        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles.strip() else None
        if mol is None or mol.GetNumAtoms() == 0:
            if self._cache is not None:
                self._cache[smiles] = None
            return None

        node_x = np.asarray([atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
        src: list[int] = []
        dst: list[int] = []
        e_feats: list[list[float]] = []
        for bond in mol.GetBonds():
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            bf = bond_features(bond)
            src.extend([u, v])
            dst.extend([v, u])
            e_feats.extend([bf, bf])

        if e_feats:
            edge_index = np.asarray([src, dst], dtype=np.int64)
            edge_attr = np.asarray(e_feats, dtype=np.float32)
        else:
            # Handle single-atom or purely ionic molecules such as [Na+].[Cl-].
            edge_index = np.zeros((2, 0), dtype=np.int64)
            edge_attr = np.zeros((0, BOND_FEAT_DIM), dtype=np.float32)

        graph = MolGraph(node_x=node_x, edge_index=edge_index, edge_attr=edge_attr)
        if self._cache is not None:
            self._cache[smiles] = graph
        return graph


def collate_mol_graphs(graphs: Sequence[MolGraph]) -> BatchedMolGraph:
    """Pack a sequence of MolGraphs into a single BatchedMolGraph."""
    if not graphs:
        raise ValueError("Cannot collate an empty list of graphs.")

    node_xs = []
    edge_indices = []
    edge_attrs = []
    batches = []
    offset = 0
    for g_idx, g in enumerate(graphs):
        n = g.num_nodes
        node_xs.append(g.node_x)
        if g.edge_index.shape[1] > 0:
            edge_indices.append(g.edge_index + offset)
            edge_attrs.append(g.edge_attr)
        batches.append(np.full(n, g_idx, dtype=np.int64))
        offset += n

    node_x = torch.from_numpy(np.concatenate(node_xs, axis=0))
    batch = torch.from_numpy(np.concatenate(batches, axis=0))
    if edge_indices:
        edge_index = torch.from_numpy(np.concatenate(edge_indices, axis=1))
        edge_attr = torch.from_numpy(np.concatenate(edge_attrs, axis=0))
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.int64)
        edge_attr = torch.zeros((0, BOND_FEAT_DIM), dtype=torch.float32)

    return BatchedMolGraph(
        node_x=node_x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        batch=batch,
        num_graphs=len(graphs),
    )
