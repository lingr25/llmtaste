---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
language:
  - zh
  - en
pipeline_tag: image-text-to-text
tags:
  - qwen3_5
  - lora
  - multimodal
  - chemistry
  - flavor
  - olfaction
  - food-science
  - peft
---

# LLMTaste-Qwen3.5-2B (`v3_balanced`)

**Bidirectional chemical-flavor & multimodal taste adapter + pure-PyTorch chemistry engine for [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B).**

* **Code & Docs**: [github.com/lingr25/llmtaste](https://github.com/lingr25/llmtaste)
* **Adapter Size**: ~66 MB (`LoRA r=8` + Slot-Factored `TasteEncoder` + 3-Head `TasteDecoder` + 4 special taste token rows)
* **Chemistry Library Size**: ~81 MB (`POM-MPNN` + `Taste-MPNN` + `CheMix` + 31,573 encoded molecules / 1,845 FEMA GRAS / 400 FlavorGraph hub ingredients)

## What's Inside

| Directory | Contents | Purpose |
| :--- | :--- | :--- |
| `adapter/` | `lora_adapter/`, `taste_encoder.pt`, `taste_decoder.pt`, `new_token_embeds.pt`, `taste_config.json` | Layer-2 bidirectional taste adapter (`v3_balanced`, WiSE-FT merge `α=0.55` of `v3_polished` and `v3_savory`) |
| `chemistry/` | `pom_model.pt`, `taste_model.pt`, `chemix_model.pt`, `molecules_encoded.parquet`, `ingredients_encoded.parquet`, `*.npy`, `metadata.json` | Layer-1 pure-PyTorch molecular flavor engine & FEMA GRAS inverse formulator |
| `bundle/` | `arrays.npz`, `molecules.json.gz`, `ingredients.json.gz`, `metadata.json` | Zero-PyTorch pure-NumPy Layer-1 bundle for lightweight serverless/CPU deployment |

## Quick Usage

```bash
git clone https://github.com/lingr25/llmtaste.git
cd llmtaste
pip install -e ".[qwen,serve]"

# Text or food photo -> 270D flavor vector + radar card + FEMA GRAS formula
python examples/demo.py imagine "红枣枸杞青菜炖鸡汤配白米饭" --card soup_card.png

# Counterfactual blind tasting (claim strawberry boba, inject spicy coriander vector)
python examples/demo.py blind-taste --preset dark_coriander
```

## Architecture Summary

1. **Unified 270D Flavor Vector**:
   * `[0:256]`: L2-normalized `POM-MPNN` / `CheMix` volatile aroma embedding (138 odor descriptors, val macro-AUC `0.845`)
   * `[256:264]`: 8D non-volatile basic taste (`sweet`, `sour`, `bitter`, `salty`, `umami`, `tasteless`, `astringent`, `pungent`, val macro-AUC `0.904`)
   * `[264:270]`: 6D physical mouthfeel (`temperature`, `viscosity`, `chewiness`, `crispness`, `carbonation`, `richness`)
   * `+ 3D segment_mask` to cleanly distinguish missing segments from zero values.
2. **Bidirectional Qwen3.5 Hooks**:
   * `<|taste_in|>`: `TasteEncoder` maps `270D + 3D mask` into `K = 8` physically partitioned soft tokens (`4 aroma + 2 basic taste + 2 texture`) via `embed_tokens` forward hook.
   * `<|taste_out|>`: Think-First sensory description followed by `<|taste_out|>`; final hidden state decoded back to `270D` by `TasteDecoder`.

## Evaluation Highlights (`v3_balanced`)

* **Validation**: `aroma_cos = 0.9596`, `taste_mae = 0.0459`, `texture_mae = 0.0697`
* **Classic Strawberry Boba Cycle Consistency**: `sim_to_classic_gt = 0.8545`, `temp = 0.08` (ice-cold), `fruity / green / sweet`
* **Unseen Savory Broth OOD** (*红枣枸杞青菜炖鸡汤配白米饭*): `umami = 0.80`, `salty = 0.39`, `sweet = 0.18`, `temp = 0.92`, `viscosity = 0.21`, Top POM `nutty / roasted / meaty / green / vegetable`
* **Counterfactual Detection**: Correctly rejects fake "classic strawberry boba" label when injected with spicy coriander vector
* **General Chat Forgetting**: `0 / 2` spurious `<|taste_out|>` emissions on non-food prompts

## Limitations & Known Biases

* **No multimodal image-taste SFT yet**: Image inference relies on `Qwen3.5-2B`'s frozen vision encoder aligned to text semantics; while working end-to-end with M-RoPE, visual flavor estimates can still be noisier than explicit text descriptions.
* **Small base model (2B) & dataset priors**: Very niche or regional dishes outside the ~80 curated recipe families may drift toward frequent training priors (e.g., `nutty/green/fruity`).
* **Layer-1 ingredient aggregation**: FlavorGraph hub ingredients aggregate hundreds of co-occurring volatiles, so mild raw ingredients can retain noticeable `green`/`fruity` background scores unless anchored by key odorants.

## Safety Disclaimer

> **Computational sensory estimate only.** Even with FEMA GRAS and hazardous-compound filtering, inverse chemical formulations are **NOT** food-safety-certified or directly consumable recipes. Trace aroma compounds require professional flavorist dilution and regulatory ppm limits.

## Upstream Datasets & Licenses

* `Qwen/Qwen3.5-2B` (Apache-2.0)
* OpenPOM GS-LF (`BioMachineLearning/openpom`, MIT)
* POMMix (`chemcognition-lab/pom-mix`, MIT)
* Pyrfume FlavorDB & FEMA GRAS (`pyrfume/pyrfume-data`, MIT)
* FlavorGraph (`lamypark/FlavorGraph`, Apache-2.0)
* ChemTastesDB v2.1 (Zenodo `15051366`, CC BY 4.0)
