"""Offline unit & smoke tests for LLMTaste Step 1 chemistry pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from llmtaste.chemistry.datasets import CORE_ANCHORS
from llmtaste.chemistry.featurizer import (
    ATOM_FEAT_DIM,
    BOND_FEAT_DIM,
    MolGraphFeaturizer,
    canonicalize_smiles,
    collate_mol_graphs,
)
from llmtaste.chemistry.formulator import FlavorLibrary, InverseFormulator, make_strawberry_boba_preset
from llmtaste.chemistry.models import CheMixEncoder, CheMixSimilarityModel, POMModel, TasteModel
from llmtaste.schema import (
    AROMA_DIM,
    FLAVOR_DIM,
    TASTE_DIM,
    TEXTURE_DIM,
    UnifiedFlavorVector,
    l2_normalize,
    make_taste_array,
    make_texture_array,
)


def test_unified_flavor_vector_roundtrip_and_similarity() -> None:
    rng = np.random.default_rng(0)
    a = l2_normalize(rng.standard_normal(AROMA_DIM))
    t = make_taste_array({"sweet": 0.8, "sour": 0.3})
    x = make_texture_array({"temperature": 0.1, "chewiness": 0.9})

    v = UnifiedFlavorVector(aroma=a, taste=t, texture=x, has_aroma=True, has_taste=True, has_texture=True)
    arr = v.to_masked_array()
    assert arr.shape == (FLAVOR_DIM + 3,)
    v2 = UnifiedFlavorVector.from_array(arr)
    assert np.allclose(v.to_array(), v2.to_array(), atol=1e-6)
    assert (v2.has_aroma, v2.has_taste, v2.has_texture) == (True, True, True)
    assert abs(v.similarity(v2) - 1.0) < 1e-5

    # Missing texture should be ignored rather than penalized as zeros.
    v_no_tex = UnifiedFlavorVector(aroma=a, taste=t, has_aroma=True, has_taste=True, has_texture=False)
    assert abs(v.similarity(v_no_tex) - 1.0) < 1e-5


def test_featurizer_handles_standard_ionic_and_invalid_smiles() -> None:
    feat = MolGraphFeaturizer()
    g_furaneol = feat.featurize("CC1=C(O)C(=O)C(C)O1")
    g_salt = feat.featurize("[Na+].[Cl-]")  # zero covalent bonds
    g_bad = feat.featurize("not_a_smiles!!!")

    assert g_furaneol is not None and g_furaneol.node_x.shape[1] == ATOM_FEAT_DIM
    assert g_furaneol.edge_attr.shape[1] == BOND_FEAT_DIM and g_furaneol.edge_index.shape[1] > 0
    assert g_salt is not None and g_salt.num_nodes == 2 and g_salt.edge_index.shape == (2, 0)
    assert g_bad is None

    batch = collate_mol_graphs([g_furaneol, g_salt])
    assert batch.num_graphs == 2
    assert batch.node_x.shape == (g_furaneol.num_nodes + g_salt.num_nodes, ATOM_FEAT_DIM)

    # All curated anchors must parse cleanly.
    for item in CORE_ANCHORS:
        assert canonicalize_smiles(item["smiles"]) is not None, f"Invalid anchor SMILES: {item['name']}"


def test_models_forward_backward_and_permutation_invariance() -> None:
    torch.manual_seed(7)
    feat = MolGraphFeaturizer()
    graphs = [feat.featurize("CC1=C(O)C(=O)C(C)O1"), feat.featurize("[Na+].[Cl-]")]
    batch = collate_mol_graphs([g for g in graphs if g is not None])

    pom = POMModel(num_descriptors=138, hidden_dim=64, num_layers=2, embed_dim=AROMA_DIM)
    logits, z = pom(batch)
    assert logits.shape == (2, 138)
    assert z.shape == (2, AROMA_DIM)
    assert torch.allclose(z.norm(dim=-1), torch.ones(2), atol=1e-4)
    logits.sum().backward()

    taste = TasteModel(num_tastes=TASTE_DIM, hidden_dim=64, num_layers=2, embed_dim=AROMA_DIM)
    taste.load_pom_backbone(pom)
    t_logits, _ = taste(batch)
    assert t_logits.shape == (2, TASTE_DIM)

    # CheMix must be invariant to molecule order and insensitive to padding.
    # At init (zero-init residual out_proj), a single molecule stays aligned with POM space.
    chemix = CheMixEncoder(embed_dim=AROMA_DIM, num_heads=4, num_layers=1, dropout=0.0).eval()
    m_single = torch.nn.functional.normalize(torch.randn(1, 1, AROMA_DIM), dim=-1)
    with torch.no_grad():
        assert torch.allclose(chemix(m_single, torch.ones(1, 1, dtype=torch.bool)), m_single.squeeze(1), atol=1e-5)
    m0 = torch.nn.functional.normalize(torch.randn(1, 3, AROMA_DIM), dim=-1)
    m0_perm = m0[:, [2, 0, 1], :]
    mask = torch.ones(1, 3, dtype=torch.bool)
    with torch.no_grad():
        o1 = chemix(m0, mask)
        o2 = chemix(m0_perm, mask)
        assert torch.allclose(o1, o2, atol=1e-4)

        # Adding padded garbage token must not change output.
        m_pad = torch.cat([m0, torch.randn(1, 1, AROMA_DIM) * 100.0], dim=1)
        mask_pad = torch.tensor([[True, True, True, False]])
        o3 = chemix(m_pad, mask_pad)
        assert torch.allclose(o1, o3, atol=1e-4)

    sim_model = CheMixSimilarityModel(chemix)
    d = sim_model(m0, mask, m0_perm, mask)
    assert d.shape == (1,) and 0.0 <= float(d.item()) <= 1.0


def test_inverse_formulator_filters_non_gras_and_off_notes() -> None:
    rng = np.random.default_rng(123)
    descs = ["strawberry", "sweet", "creamy", "tea", "floral", "fecal", "gasoline", "lemon"]
    rows = [
        {"smiles": "CC1=C(O)C(=O)C(C)O1", "cid": 19309, "name": "furaneol", "is_gras": True},
        {"smiles": "CCCCCC1CCCC(=O)O1", "cid": 12810, "name": "delta-decalactone", "is_gras": True},
        {"smiles": "CC(C)=CCC[C@](C)(O)C=C", "cid": 6549, "name": "linalool", "is_gras": True},
        {"smiles": "C=Cc1ccccc1", "cid": 7501, "name": "styrene_bad", "is_gras": False},
        {"smiles": "Cc1c[nH]c2ccccc12", "cid": 6736, "name": "skatole_off", "is_gras": True},
    ]
    # Include remaining anchor molecules referenced by strawberry boba preset.
    df = pd.DataFrame(rows)
    aroma = l2_normalize(rng.standard_normal((len(df), AROMA_DIM)))
    # Make styrene almost identical to target to verify GRAS filtering blocks it.
    target_aroma = l2_normalize(0.7 * aroma[0] + 0.3 * aroma[2])
    aroma[3] = target_aroma.copy()
    aroma[4] = target_aroma.copy()

    mol_desc = np.zeros((len(df), len(descs)), dtype=np.float32)
    mol_desc[0, [0, 1]] = 0.9
    mol_desc[1, [2, 1]] = 0.9
    mol_desc[2, [3, 4]] = 0.9
    mol_desc[3, [0]] = 0.9
    mol_desc[4, [5]] = 0.95  # fecal off-note

    mol_taste = np.zeros((len(df), TASTE_DIM), dtype=np.float32)
    mol_taste[0, 0] = 0.5

    lib = FlavorLibrary(df, aroma, mol_desc, mol_taste, descs)
    formulator = InverseFormulator(lib)
    target = UnifiedFlavorVector(
        aroma=target_aroma,
        taste=make_taste_array({"sweet": 0.7, "sour": 0.25}),
        texture=make_texture_array({"temperature": 0.1, "chewiness": 0.8}),
        has_aroma=True,
        has_taste=True,
        has_texture=True,
    )
    res = formulator.formulate(target, top_k_molecules=3, gras_only=True, exclude_off_notes=True)
    names = {m.name for m in res.molecules}
    assert "styrene_bad" not in names
    assert "skatole_off" not in names
    assert "furaneol" in names and "linalool" in names
    assert res.cosine_similarity > 0.99
    assert len(res.taste_backbone) == 2

    # Preset builder works cleanly in pure-molecule mode.
    boba = make_strawberry_boba_preset(lib, "classic")
    assert boba.has_aroma and boba.has_taste and boba.has_texture
