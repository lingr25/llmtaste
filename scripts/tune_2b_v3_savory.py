"""Medium-level (~40-50 min on M4 MPS) savory/broth & text-to-taste fine-tuning for Qwen3.5-2B v3.

Starts from checkpoints/qwen35_2b_taste_v3_polished/stage2 (preserving its sharp taste_to_text
sensitivity) and trains ~62 optimizer steps on a savory-balanced dataset that adds:
  - 16 Chinese clear-broth / home-cooking / rice & noodle dishes (heavy on text_to_taste)
  - Savory broth & meaty ingredient mixes (chicken, soup, pork, beef, mushroom, cabbage, rice, date...)
  - 3-band continuous chewiness/viscosity orthogonal sweeps (fixing the 0.85 chewiness collapse)
  - Full replay of existing Tier 3 drinks/desserts/counterfactuals/edits + general chat (anti-forgetting)

Evaluates both the standard 5-part closed-loop suite AND unseen savory/clear-broth OOD dishes
(including 红枣枸杞青菜炖鸡汤配白米饭, 花蛤豆腐鲜汤, 清炖排骨汤) that never appear in training.
"""

from __future__ import annotations

import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from llmtaste.chemistry.formulator import FlavorLibrary
from llmtaste.chemistry.models import POMModel
from llmtaste.data.builder import (
    BEVERAGE_AND_FOOD_RECIPES,
    HELD_OUT_RECIPE_IDS,
    INGREDIENT_ZH,
    SYSTEM_PROMPT_ANALYST,
    SYSTEM_PROMPT_QQBOT,
    _describe_taste_zh,
    _describe_texture_zh,
    _descriptors_to_zh,
    _jitter_recipe_vector,
    _make_record,
    _write_jsonl,
    generate_orthogonal_decoupled_samples,
    generate_tier3_drinks_and_counterfactuals,
    taste_in_block,
)
from llmtaste.data.general_chat import generate_general_chat_replay
from llmtaste.model.qwen_taste import QwenTasteModel
from llmtaste.model.train_qwen import _tokenize_user_prompt, run_closed_loop_eval, train_stage
from llmtaste.schema import TASTE_OUT_TOKEN, UnifiedFlavorVector

NEW_SAVORY_RECIPE_IDS: frozenset[str] = frozenset(
    {
        "stewed_old_hen_soup",
        "mushroom_chicken_broth",
        "jujube_herbal_duck_soup",
        "winter_melon_rib_soup",
        "corn_carrot_rib_soup",
        "radish_lamb_soup",
        "tomato_beef_brisket_soup",
        "seaweed_egg_drop_soup",
        "pork_wonton_soup",
        "steamed_white_rice",
        "cantonese_chicken_rice",
        "stir_fried_bok_choy",
        "shrimp_veg_congee",
        "steamed_fish_ginger",
        "egg_fried_rice",
        "scallion_oil_noodles",
    }
)

SAVORY_POOL_INGRS: tuple[str, ...] = (
    "chicken",
    "pork",
    "beef",
    "lamb",
    "fish",
    "shrimp",
    "clam",
    "soup",
    "cabbage",
    "spinach",
    "radish",
    "winter_squash",
    "mushroom",
    "oyster_mushroom",
    "rice",
    "tofu",
    "egg",
    "kelp",
    "ginger",
    "garlic",
    "leek",
    "chive",
    "date",
    "sweetcorn",
    "carrot",
    "tomato",
)


def _generate_savory_recipe_focus(
    lib: FlavorLibrary,
    seed: int = 2026,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate focused text_to_taste (2/3) + taste_to_text (1/3) samples for new savory/broth dishes."""
    rng = random.Random(seed + 77)
    np_rng = np.random.default_rng(seed + 77)
    blk = taste_in_block()

    train_recipes = [r for r in BEVERAGE_AND_FOOD_RECIPES if r["id"] in NEW_SAVORY_RECIPE_IDS]
    held_out_savory = [r for r in BEVERAGE_AND_FOOD_RECIPES if r["id"] in ("clam_tofu_soup", "braised_eggplant_rice", "tomato_egg", "sour_spicy_beef_soup")]

    def _emit(recipes: list[dict[str, Any]], n_var: int, prefix: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for rec in recipes:
            for j in range(n_var):
                vec, _, _ = _jitter_recipe_vector(lib, rec, rng, np_rng, jitter=0.12)
                top_d = lib.predict_descriptors(vec.aroma, top_k=6)
                aroma_zh = _descriptors_to_zh(top_d, limit=4)
                use_num = rng.random() < 0.45
                taste_zh = _describe_taste_zh(vec.taste, include_numbers=use_num)
                tex_zh = _describe_texture_zh(vec.texture, mention_no_carb=(rng.random() < 0.25))
                name = rec["name_zh"]
                sys_p = SYSTEM_PROMPT_ANALYST if j % 2 == 0 else SYSTEM_PROMPT_QQBOT

                # 2/3 text_to_taste (matches server.py imagine prompt + natural prompts), 1/3 taste_to_text
                if j % 3 != 2:
                    u_opts = [
                        f"请想象并输出「{name}」的风味表征与感官描述，记得输出 {TASTE_OUT_TOKEN}。",
                        f"说说「{name}」是什么味道呀？",
                        f"如果现在来一份{name}，你脑海里浮现的是什么风味？",
                        f"请给出「{name}」对应的风味向量和描述。",
                    ]
                    a_opts = [
                        f"「{name}」的感官拆解——香气：{aroma_zh}；味觉：{taste_zh}；口感：{tex_zh}；对应风味表征为 {TASTE_OUT_TOKEN}。",
                        f"说到{name}，闻起来主要是{aroma_zh}，尝起来有{taste_zh}，口感{tex_zh}，综合风味就是 {TASTE_OUT_TOKEN}！",
                        f"{name}很有辨识度：{rec['notes_zh']}；香气偏{aroma_zh}，味觉呈{taste_zh}，体感{tex_zh}，对应的风味向量是 {TASTE_OUT_TOKEN}。",
                    ]
                    rows.append(
                        _make_record(
                            sample_id=f"{prefix}_out_{rec['id']}_{j}",
                            tier="tier3_savory_focus",
                            task="text_to_taste",
                            system=sys_p,
                            user=rng.choice(u_opts),
                            assistant=rng.choice(a_opts),
                            taste_out=[vec],
                            meta={"recipe_id": rec["id"], "name_zh": name},
                        )
                    )
                else:
                    u_opts = [
                        f"刚端上来一份「{name}」{blk}，快尝尝香气和口感怎么样？",
                        f"盲测！不告诉你名字，尝一口 {blk} 猜猜是什么菜？",
                    ]
                    a_opts = [
                        f"尝了一口，香气带着{aroma_zh}，入口是{taste_zh}，而且{tex_zh}。{rec['notes_zh']}！",
                        f"闻着有{aroma_zh}，入口{taste_zh}，{tex_zh}，感觉和「{name}」非常接近。",
                    ]
                    rows.append(
                        _make_record(
                            sample_id=f"{prefix}_in_{rec['id']}_{j}",
                            tier="tier3_savory_focus",
                            task="taste_to_text",
                            system=sys_p,
                            user=rng.choice(u_opts),
                            assistant=rng.choice(a_opts),
                            taste_in=[vec],
                            meta={"recipe_id": rec["id"], "name_zh": name},
                        )
                    )
        return rows

    train_rows = _emit(train_recipes, n_var=45, prefix="sav")  # 16 * 45 = 720 (480 out, 240 in)
    val_rows = _emit(held_out_savory, n_var=15, prefix="sav_ood")  # 4 * 15 = 60
    return train_rows, val_rows


def _generate_savory_broth_mixes(
    lib: FlavorLibrary,
    num_samples: int = 180,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Generate random 2-3 savory ingredient + broth anchor mixes to strengthen savory aroma space."""
    rng = random.Random(seed + 99)
    avail = [nm for nm in SAVORY_POOL_INGRS if nm in lib._ingr_to_idx]
    meats = [nm for nm in ("chicken", "pork", "beef", "lamb", "fish", "shrimp", "clam") if nm in lib._ingr_to_idx]
    sides = [nm for nm in ("cabbage", "spinach", "radish", "winter_squash", "mushroom", "oyster_mushroom", "rice", "tofu", "egg", "date", "sweetcorn", "carrot", "tomato", "kelp") if nm in lib._ingr_to_idx]

    rows: list[dict[str, Any]] = []
    for i in range(num_samples):
        meat = rng.choice(meats)
        side = rng.choice(sides)
        ingrs: dict[str, float] = {meat: rng.uniform(0.35, 0.55), side: rng.uniform(0.20, 0.35)}
        if "soup" in lib._ingr_to_idx and rng.random() < 0.7:
            ingrs["soup"] = rng.uniform(0.12, 0.24)
        if "ginger" in lib._ingr_to_idx and rng.random() < 0.5:
            ingrs["ginger"] = 0.06
        mols = {"2-methyl-3-furanthiol": rng.uniform(0.05, 0.09)} if rng.random() < 0.75 else None

        is_broth = "soup" in ingrs
        taste_d = {
            "umami": round(rng.uniform(0.68, 0.90), 2),
            "salty": round(rng.uniform(0.36, 0.58), 2),
            "sweet": round(rng.uniform(0.18, 0.30) if side in ("date", "sweetcorn", "carrot", "tomato") else rng.uniform(0.06, 0.18), 2),
        }
        tex_d = {
            "temperature": round(rng.uniform(0.80, 0.94), 2),
            "viscosity": round(rng.uniform(0.16, 0.34) if is_broth else rng.uniform(0.20, 0.50), 2),
            "chewiness": round(rng.uniform(0.22, 0.46), 2),
            "crispness": round(rng.uniform(0.0, 0.12), 2),
            "carbonation": 0.0,
            "richness": round(rng.uniform(0.26, 0.52), 2),
        }
        vec = lib.mix(ingredients=ingrs, molecules=mols, taste_override=taste_d, texture=tex_d)
        top_d = lib.predict_descriptors(vec.aroma, top_k=6)
        aroma_zh = _descriptors_to_zh(top_d, limit=4)
        taste_zh = _describe_taste_zh(vec.taste, include_numbers=rng.random() < 0.5)
        tex_zh = _describe_texture_zh(vec.texture)

        combo_zh = "炖".join([INGREDIENT_ZH.get(meat, meat), INGREDIENT_ZH.get(side, side)]) + ("清汤" if is_broth else "家常菜")
        sys_p = SYSTEM_PROMPT_ANALYST if i % 2 == 0 else SYSTEM_PROMPT_QQBOT
        rows.append(
            _make_record(
                sample_id=f"sav_mix_{i}",
                tier="tier2_savory_mix",
                task="text_to_taste",
                system=sys_p,
                user=rng.choice([
                    f"请想象并输出「{combo_zh}」的风味表征与感官描述，记得输出 {TASTE_OUT_TOKEN}。",
                    f"如果用{INGREDIENT_ZH.get(meat, meat)}和{INGREDIENT_ZH.get(side, side)}做成{'清汤' if is_broth else '热菜'}，是什么味道？",
                ]),
                assistant=f"「{combo_zh}」闻起来主要是{aroma_zh}，味觉表现为{taste_zh}，口感{tex_zh}，对应风味向量为 {TASTE_OUT_TOKEN}。",
                taste_out=[vec],
                meta={"meat": meat, "side": side, "is_broth": is_broth},
            )
        )
    return rows


def build_savory_tune_dataset(proc_dir: Path, out_dir: Path, seed: int = 2026) -> tuple[Path, Path]:
    lib = FlavorLibrary.load(proc_dir, load_models=True, device="cpu")
    rng = random.Random(seed)

    sav_tr, sav_val = _generate_savory_recipe_focus(lib, seed=seed)
    sav_mix = _generate_savory_broth_mixes(lib, num_samples=180, seed=seed)

    # Orthogonal sweeps with 3-band chewiness & viscosity (balanced out + in)
    ortho_tr, ortho_val = generate_orthogonal_decoupled_samples(lib, num_samples=1200, seed=seed + 11)
    ortho_in = [r for r in ortho_tr if r["task"] == "orthogonal_taste_to_text"]
    ortho_out = [r for r in ortho_tr if r["task"] == "orthogonal_text_to_taste"]

    # Existing Tier 3 drinks/desserts/counterfactuals/edits replay so we never regress beverages!
    t3_tr, t3_val, _, _ = generate_tier3_drinks_and_counterfactuals(
        lib,
        variants_per_recipe=10,
        num_counterfactuals=220,
        num_edit_pairs=160,
        seed=seed + 19,
    )
    t3_non_new = [r for r in t3_tr if r.get("meta", {}).get("recipe_id") not in NEW_SAVORY_RECIPE_IDS]
    t3_in = [r for r in t3_non_new if r["taste_in"] and not r["taste_out"]]
    t3_out = [r for r in t3_non_new if r["taste_out"]]

    gen_chat = generate_general_chat_replay(num_samples=220, seed=seed + 23)

    train_rows = (
        sav_tr  # 720 (480 out, 240 in)
        + sav_mix  # 180 out
        + rng.sample(ortho_out, k=min(220, len(ortho_out)))
        + rng.sample(ortho_in, k=min(220, len(ortho_in)))
        + rng.sample(t3_out, k=min(240, len(t3_out)))
        + rng.sample(t3_in, k=min(200, len(t3_in)))
        + gen_chat  # 220
    )
    rng.shuffle(train_rows)

    val_rows = sav_val + ortho_val[:80] + t3_val[:100]
    tr_path = out_dir / "savory_tune_train.jsonl"
    val_path = out_dir / "savory_tune_val.jsonl"
    _write_jsonl(tr_path, train_rows)
    _write_jsonl(val_path, val_rows)

    n_out = sum(1 for r in train_rows if r["taste_out"])
    n_in = sum(1 for r in train_rows if r["taste_in"] and not r["taste_out"])
    print(
        f"[savory-tune-data] train={len(train_rows)} (taste_out={n_out}, taste_in={n_in}, chat={len(gen_chat)}) | val={len(val_rows)}",
        flush=True,
    )
    return tr_path, val_path


@torch.no_grad()
def eval_unseen_savory_foods(model: QwenTasteModel, lib: FlavorLibrary) -> list[dict[str, Any]]:
    """Evaluate completely unseen savory/broth/home-cooking queries."""
    model.eval()
    queries = [
        "红枣枸杞青菜炖鸡汤配白米饭",
        "红枣枸杞鸡汤",
        "花蛤豆腐鲜汤",
        "鱼香茄子盖饭",
        "排骨莲藕汤",
        "清炒西兰花配米饭",
    ]
    out: list[dict[str, Any]] = []
    for food in queries:
        q = _tokenize_user_prompt(
            model.tokenizer,
            SYSTEM_PROMPT_ANALYST,
            f"请想象并输出「{food}」的风味表征与感官描述，记得输出 {TASTE_OUT_TOKEN}。",
        )
        rep, vecs, _ = model.generate_with_taste(
            q,
            max_new_tokens=160,
            do_sample=False,
            repetition_penalty=1.15,
            force_emit_taste=True,
        )
        entry: dict[str, Any] = {"food": food, "reply": rep, "num_emitted": len(vecs)}
        if vecs:
            v = vecs[0]
            entry["aroma_top6"] = lib.predict_descriptors(v.aroma, top_k=6)
            entry["predicted_taste"] = v.taste_dict()
            entry["predicted_texture"] = v.texture_dict()
        out.append(entry)
    return out


def main() -> None:
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    proc_dir = Path("data/processed")
    base_ckpt = Path("checkpoints/qwen35_2b_taste_v3_polished/stage2")
    out_dir = Path("checkpoints/qwen35_2b_taste_v3_savory")
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_path, val_path = build_savory_tune_dataset(proc_dir, out_dir / "data")

    model_id = "Qwen/Qwen3.5-2B"
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    tokenizer = getattr(processor, "tokenizer", processor)
    base_model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)
    if hasattr(base_model.config, "use_cache"):
        base_model.config.use_cache = False
    if hasattr(base_model.config, "text_config") and hasattr(base_model.config.text_config, "use_cache"):
        base_model.config.text_config.use_cache = False
    if hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    pom_ckpt = torch.load(proc_dir / "pom_model.pt", map_location="cpu", weights_only=False)
    pom_model = POMModel(**pom_ckpt["config"])
    pom_model.load_state_dict(pom_ckpt["state_dict"])

    model = QwenTasteModel(
        base_model=base_model,
        tokenizer=tokenizer,
        frozen_pom_model=pom_model.to(device),
    )
    model.taste_encoder.to(device)
    model.taste_decoder.to(device)
    model.new_token_embeds.data = model.new_token_embeds.data.to(device)

    model.enable_lora_for_stage2(r=8, lora_alpha=16, lora_dropout=0.10)
    model.load_taste_checkpoint(base_ckpt, load_lora=True)
    for n, p in model.base_model.named_parameters():
        p.requires_grad_("lora_" in n)
    for p in model.taste_encoder.parameters():
        p.requires_grad_(True)
    for p in model.taste_decoder.parameters():
        p.requires_grad_(True)
    model.new_token_embeds.requires_grad_(True)

    stats = train_stage(
        model,
        tr_path,
        val_path,
        save_dir=out_dir / "stage2",
        stage_name="Tune-Savory-2B-v3",
        epochs=1,
        batch_size=2,
        grad_accum=16,
        lr_adapter=4.0e-4,
        lr_lora=3.5e-5,
        weight_decay=0.05,
        max_length=352,
        log_every=10,
        eval_every_steps=32,
    )
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    print("\n[eval] Running Closed-Loop + Unseen Savory Evaluation on 2B v3 Savory...", flush=True)
    model.load_taste_checkpoint(out_dir / "stage2", load_lora=True)
    if hasattr(model.base_model, "config") and hasattr(model.base_model.config, "use_cache"):
        model.base_model.config.use_cache = True
    if hasattr(model.base_model, "config") and hasattr(model.base_model.config, "text_config"):
        model.base_model.config.text_config.use_cache = True

    lib = FlavorLibrary.load(proc_dir, load_models=True, device="cpu")
    eval_report = run_closed_loop_eval(model, lib, out_path=None)
    eval_report["ood_unseen_savory_broths"] = eval_unseen_savory_foods(model, lib)
    (out_dir / "eval_report.json").write_text(json.dumps(eval_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== UNSEEN SAVORY BROTH EVAL ===", flush=True)
    print(json.dumps(eval_report["ood_unseen_savory_broths"], indent=2, ensure_ascii=False), flush=True)

    (out_dir / "train_summary.json").write_text(
        json.dumps(
            {"base_ckpt": str(base_ckpt), "tune": stats, "elapsed_min": round((time.time() - t0) / 60.0, 1)},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n[done] Savory-tuned 2B v3 complete in {(time.time() - t0)/60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
