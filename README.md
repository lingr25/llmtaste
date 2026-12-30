# LLMTaste

**A bidirectional chemical-flavor & multimodal "digital tongue" for Qwen3.5.**
**为多模态大模型（Qwen3.5）接入真实化学风味空间的双向「数字舌头」。**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)](pyproject.toml)
[![Base Model](https://img.shields.io/badge/Base-Qwen3.5--2B-purple.svg)](https://huggingface.co/Qwen/Qwen3.5-2B)
[![HuggingFace Weights](https://img.shields.io/badge/🤗_Weights-love--harry%2FLLMTaste--Qwen3.5--2B-yellow.svg)](https://huggingface.co/love-harry/LLMTaste-Qwen3.5-2B)

LLMTaste gives a multimodal LLM both **taste input** (reading continuous chemical-flavor vectors synthesized from molecules/ingredients) and **taste output** (imagining or visually estimating a dish's continuous flavor vector from text or food photos, then inverting it into interpretable aroma notes, flavor radar cards, and indicative FEMA GRAS molecule recipes).

---

## Highlights / 核心特性

* **Pure-PyTorch Layer 1 Chemistry Engine (Zero DGL / PyG conflicts)**
  * **POM-MPNN** (`256D` volatile aroma hypersphere + `138D` odor descriptor head, val macro-AUC `0.845`) trained on OpenPOM GS-LF.
  * **Taste-MPNN** (`8D` non-volatile basic taste head: `sweet`, `sour`, `bitter`, `salty`, `umami`, `tasteless`, `astringent`, `pungent`, val macro-AUC `0.904`) trained on ChemTastesDB v2.1 + FlavorDB anchors.
  * **CheMix Set-Attention** (`val Pearson r = 0.552`) for non-linear odor mixture fusion, anchored to the POM coordinate frame.
  * Encoded offline library of **31,573 unique molecules** (**1,845 FEMA GRAS**) and **400 FlavorGraph hub ingredients**.
* **Unified 270D Flavor Vector + Missing-Modality Mask**
  * `[0:256]` L2-normalized aroma embedding + `[256:264]` basic taste + `[264:270]` physical mouthfeel (`temperature`, `viscosity`, `chewiness`, `crispness`, `carbonation`, `richness`), plus a 3D `segment_mask` so missing texture on single molecules never collapses to "ice-cold / zero-chew".
* **Zero-Invasive Bidirectional Qwen3.5 Integration (Layer 2)**
  * Attaches via lightweight PyTorch `embed_tokens` and `lm_head` forward hooks—preserving Qwen3.5's native vision encoder, 3D M-RoPE, KV cache, and Gated DeltaNet recurrent states.
  * **Slot-Factored `TasteEncoder`**: maps `270D` vectors into `K = 8` physically partitioned soft tokens (`4 aroma + 2 basic taste + 2 texture`) for `<|taste_in|>`.
  * **Think-First `TasteDecoder`**: model reasons through sensory impressions before emitting `<|taste_out|>`, then decodes its final hidden state back into `270D`.
  * Compact adapter footprint: **~66 MB** (`LoRA r=8` + `TasteEncoder` + `TasteDecoder` + 4 special token rows).
* **FEMA GRAS Inverse Formulation & Flavor Cards**
  * Sparse regularized NNLS decomposes any predicted `270D` vector into FEMA GRAS aroma molecules, nearest FlavorGraph ingredients, an indicative taste backbone, and a 3-panel matplotlib flavor card.
* **Production-Ready Lazy Server**
  * FastAPI server (`llmtaste.server`) with lazy MPS/CUDA/CPU loading, idle auto-unload watchdog, local-first HuggingFace cache loading, and hot-swappable checkpoints (`checkpoints/active.json`), plus a zero-torch pure-NumPy Layer-1 bundle exporter (`export_bundle.py`).

---

## Architecture / 系统架构

```text
                    ┌───────────────────────────────────────────┐
                    │       Layer 1: Chemical Flavor Engine     │
                    │     (Pure PyTorch + RDKit, no DGL/PyG)    │
                    └───────────────────────────────────────────┘
  SMILES / Molecules ─► POM-MPNN (256D Aroma)  ─┐
                     ─► Taste-MPNN (8D Taste)  ─┼─► CheMix Set-Attention ─► UnifiedFlavorVector (270D)
  Mouthfeel Scalars  ───────────────────────────┘                                ▲             │
                                                                                 │             │
                                                                 FEMA GRAS NNLS  │             │ K=8 Slot-Factored
                                                              Inverse Formulation│             │ Soft Tokens
                    ┌───────────────────────────────────────────┐                │             ▼
  Food Photo + Text ─►        Layer 2: Qwen3.5 + LoRA           ◄────────────────┘   ┌──────────────────┐
                    │  - <|taste_in|>  -> scatter soft tokens   │                    │   TasteEncoder   │
                    │  - <|taste_out|> -> capture hidden state  │──► TasteDecoder ──►└──────────────────┘
                    └───────────────────────────────────────────┘          │
                                                                           ▼
                                                        Flavor Radar Card / GRAS Recipe / Agent Memory
```

### Sample Flavor Cards / 实测风味卡片

*Strawberry Boba (Classic preset, Layer 1 synthesis):*
![Strawberry Boba Flavor Card](assets/strawberry_boba_classic.png)

*Unseen Dish Photo Inference (`Qwen3.5-2B v3_balanced` + photo of jujube-goji chicken soup & rice):*
![Chicken Soup Flavor Card](assets/chicken_soup_v3_balanced.png)

---

## Quickstart / 快速开始

### 1. Install / 安装

```bash
git clone https://github.com/lingr25/llmtaste.git
cd llmtaste
python -m venv .venv && source .venv/bin/activate

# Base chemistry engine + Qwen3.5 bidirectional inference + FastAPI server
pip install -e ".[qwen,serve]"
```

### 2. Run the Demo (Auto-downloads Pretrained Adapters from HuggingFace)

Pretrained lightweight weights (~199 MB) are hosted at [`love-harry/LLMTaste-Qwen3.5-2B`](https://huggingface.co/love-harry/LLMTaste-Qwen3.5-2B) and downloaded automatically by `examples/demo.py`:

```bash
# Imagine flavor from text (or add --image path/to/food.jpg)
python examples/demo.py imagine "红枣枸杞青菜炖鸡汤配白米饭" --card out_soup.png

# Blind-taste a counterfactual "dark coriander spicy strawberry boba" vector
python examples/demo.py blind-taste --preset dark_coriander
```

If you already have local checkpoints under `checkpoints/qwen35_2b_taste_v3_balanced/stage2` and `data/processed`, `examples/demo.py` uses them automatically without downloading.

### 3. Run the Lazy-Loading Inference Server / 启动本地推理服务

```bash
./scripts/run_taste_server.sh
# Listening on http://127.0.0.1:18766 (lazy loads on first request, auto-unloads after 600s idle)
```

Example API call:
```bash
curl -X POST http://127.0.0.1:18766/v1/taste/imagine \
  -H "Content-Type: application/json" \
  -d '{"query": "清炖老母鸡汤配白米饭", "include_formulation": true}'
```

---

## Training from Scratch / 从零复现训练

```bash
# Step 1: Download public chemistry datasets & train Layer 1 (POM, TasteNet, CheMix)
python -m llmtaste.chemistry.download --out-dir data/raw
python -m llmtaste.chemistry.train --raw-dir data/raw --out-dir data/processed

# Step 2: Build v3 Think-First & Slot-Decoupled SFT dataset
python -m llmtaste.data.builder --processed-dir data/processed --out-dir data/sft_v3

# Step 3: Two-stage Qwen3.5-2B training (Apple Silicon MPS or CUDA)
python scripts/train_local_2b_v3.py

# (Optional) Savory/broth balancing & WiSE-FT merge
python scripts/tune_2b_v3_savory.py
```

For full architectural details, loss equations, and ablation notes, see [DESIGN.md](DESIGN.md).

---

## Checkpoints & Benchmarks / 评测概览

| Checkpoint | Base | Validation `aroma_cos` | `taste_mae` | `texture_mae` | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `qwen35_4b_taste_v2` | `Qwen3.5-4B` | 0.9376 | — | — | v2 baseline (Colab L4) |
| `qwen35_2b_taste_v3` | `Qwen3.5-2B` | 0.9629 | 0.0478 | 0.0643 | Think-First + Slot-Factored v3 |
| `qwen35_2b_taste_v3_polished` | `Qwen3.5-2B` | 0.9520 | 0.0480 | 0.0793 | Texture input sensitivity polish |
| **`qwen35_2b_taste_v3_balanced`** | `Qwen3.5-2B` | **0.9596** | **0.0459** | **0.0697** | **Recommended**: WiSE-FT merge (`α=0.55`) balancing sweet drinks + savory Chinese broths; zero general-chat forgetting (`0/2` spurious `<|taste_out|>`) |

---

## Upstream Datasets & Attribution / 数据集与致谢

LLMTaste builds upon publicly available scientific flavor datasets and models:

* **Qwen/Qwen3.5-2B** — Apache-2.0
* **OpenPOM GS-LF** (`BioMachineLearning/openpom`) — MIT
* **POMMix Mixtures** (`chemcognition-lab/pom-mix`) — MIT
* **Pyrfume FlavorDB & FEMA GRAS** (`pyrfume/pyrfume-data`) — MIT
* **FlavorGraph** (`lamypark/FlavorGraph`) — Apache-2.0
* **ChemTastesDB v2.1** (Zenodo `15051366`, Rojas et al.) — CC BY 4.0

---

## Safety Disclaimer / 安全免责声明

> **Computational sensory estimate only.** Even though inverse formulations are filtered against FEMA GRAS lists and known regulated/hazardous compounds, outputs are **NOT** food-safety-certified or directly consumable laboratory recipes. Trace aroma chemicals can be irritating or hazardous at improper concentrations and require professional flavorist dilution and regulatory ppm compliance.

---

## License

Released under the [Apache License 2.0](LICENSE).
