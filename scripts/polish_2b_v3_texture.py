"""Targeted ~25-min texture-input polish for Qwen3.5-2B v3 on Apple Silicon MPS.

Starts from checkpoints/qwen35_2b_taste_v3/stage2 and runs ~57 optimizer steps on a
texture-rich orthogonal + replay mix so TasteEncoder's dedicated texture slots (Token 6-7)
read temperature, carbonation, chewiness, viscosity, crispness, and richness accurately
without regressing OOD text-to-taste or general chat.
"""

from __future__ import annotations

import gc
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from llmtaste.chemistry.formulator import FlavorLibrary
from llmtaste.chemistry.models import POMModel
from llmtaste.data.builder import (
    _write_jsonl,
    generate_orthogonal_decoupled_samples,
    generate_tier3_drinks_and_counterfactuals,
)
from llmtaste.data.general_chat import generate_general_chat_replay
from llmtaste.model.qwen_taste import QwenTasteModel
from llmtaste.model.train_qwen import run_closed_loop_eval, train_stage


def build_polish_dataset(proc_dir: Path, out_dir: Path, seed: int = 2026) -> tuple[Path, Path]:
    lib = FlavorLibrary.load(proc_dir, load_models=True, device="cpu")
    rng = random.Random(seed)

    # 1) Generate rich orthogonal sweep; keep mostly taste_to_text so TasteEncoder's
    #    texture & taste slots get dense direct supervision, plus some text_to_taste replay.
    ortho_tr, ortho_val = generate_orthogonal_decoupled_samples(lib, num_samples=2200, seed=seed)
    ortho_in = [r for r in ortho_tr if r["task"] == "orthogonal_taste_to_text"]
    ortho_out = [r for r in ortho_tr if r["task"] == "orthogonal_text_to_taste"]

    t3_tr, t3_val, _, _ = generate_tier3_drinks_and_counterfactuals(
        lib,
        variants_per_recipe=12,
        num_counterfactuals=300,
        num_edit_pairs=200,
        seed=seed,
    )
    t3_in = [r for r in t3_tr if r["taste_in"] and not r["taste_out"]]
    t3_out = [r for r in t3_tr if r["taste_out"]]
    gen_chat = generate_general_chat_replay(num_samples=300, seed=seed)

    train_rows = (
        rng.sample(ortho_in, k=min(900, len(ortho_in)))
        + rng.sample(t3_in, k=min(300, len(t3_in)))
        + rng.sample(ortho_out, k=min(150, len(ortho_out)))
        + rng.sample(t3_out, k=min(150, len(t3_out)))
        + gen_chat
    )
    rng.shuffle(train_rows)

    val_rows = ortho_val[:120] + t3_val[:120]
    tr_path = out_dir / "polish_train.jsonl"
    val_path = out_dir / "polish_val.jsonl"
    _write_jsonl(tr_path, train_rows)
    _write_jsonl(val_path, val_rows)
    print(
        f"[polish-data] train={len(train_rows)} (ortho_in=900, t3_in=300, out_replay=300, chat=300) | val={len(val_rows)}",
        flush=True,
    )
    return tr_path, val_path


def main() -> None:
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    proc_dir = Path("data/processed")
    base_ckpt = Path("checkpoints/qwen35_2b_taste_v3/stage2")
    out_dir = Path("checkpoints/qwen35_2b_taste_v3_polished")
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_path, val_path = build_polish_dataset(proc_dir, out_dir / "data")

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

    # Enable LoRA with identical config, then load Stage 2 weights into both adapters + LoRA!
    model.enable_lora_for_stage2(r=8, lora_alpha=16, lora_dropout=0.10)
    model.load_taste_checkpoint(base_ckpt, load_lora=True)
    # Ensure adapters + LoRA remain trainable after loading.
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
        stage_name="Polish-Texture-2B-v3",
        epochs=1,
        batch_size=2,
        grad_accum=16,
        lr_adapter=6.0e-4,
        lr_lora=3.0e-5,
        weight_decay=0.05,
        max_length=352,
        log_every=10,
    )
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    print("\n[eval] Running Closed-Loop Evaluation on Polished 2B v3...", flush=True)
    model.load_taste_checkpoint(out_dir / "stage2", load_lora=True)
    if hasattr(model.base_model, "config") and hasattr(model.base_model.config, "use_cache"):
        model.base_model.config.use_cache = True
    if hasattr(model.base_model, "config") and hasattr(model.base_model.config, "text_config"):
        model.base_model.config.text_config.use_cache = True

    lib = FlavorLibrary.load(proc_dir, load_models=True, device="cpu")
    eval_report = run_closed_loop_eval(model, lib, out_path=out_dir / "eval_report.json")
    print("\n=== CLOSED-LOOP EVAL REPORT (2B v3 Polished) ===", flush=True)
    print(json.dumps(eval_report, indent=2, ensure_ascii=False), flush=True)

    (out_dir / "train_summary.json").write_text(
        json.dumps(
            {"base_ckpt": str(base_ckpt), "polish": stats, "elapsed_min": round((time.time() - t0) / 60.0, 1)},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n[done] Polished 2B v3 complete in {(time.time() - t0)/60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
