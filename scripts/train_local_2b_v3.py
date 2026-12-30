"""Local Apple Silicon (MPS) v3 trainer for Qwen/Qwen3.5-2B bidirectional taste model."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from llmtaste.chemistry.formulator import FlavorLibrary
from llmtaste.chemistry.models import POMModel
from llmtaste.data.builder import build_all_datasets
from llmtaste.model.qwen_taste import QwenTasteModel
from llmtaste.model.train_qwen import run_closed_loop_eval, train_stage


def _mps_mem_gb() -> tuple[float, float]:
    if not torch.backends.mps.is_available():
        return 0.0, 0.0
    alloc = torch.mps.current_allocated_memory() / 1e9
    driver = torch.mps.driver_allocated_memory() / 1e9
    return alloc, driver


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Apple Silicon MPS v3 training for Qwen/Qwen3.5-2B.")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--sft-dir", type=str, default="data/sft_v3")
    parser.add_argument("--out-dir", type=str, default="checkpoints/qwen35_2b_taste_v3")
    parser.add_argument("--micro-bs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=352)
    parser.add_argument("--stage1-epochs", type=int, default=1)
    parser.add_argument("--stage2-epochs", type=int, default=1)
    parser.add_argument("--eval-every-steps", type=int, default=80)
    parser.add_argument("--bench-steps", type=int, default=None, help="Run only N steps of Stage 1 to benchmark speed/RAM.")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    proc_dir = Path(args.processed_dir)
    sft_dir = Path(args.sft_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not (sft_dir / "stage1_train.jsonl").exists():
        print(f"[prep] Building v3 SFT dataset -> {sft_dir}...", flush=True)
        build_all_datasets(processed_dir=proc_dir, out_dir=sft_dir)
    sft_summary = json.loads((sft_dir / "dataset_summary.json").read_text(encoding="utf-8"))

    print(
        f"[setup] Device={device} | model={args.model_id} | micro_bs={args.micro_bs} | "
        f"grad_accum={args.grad_accum} (eff_bs={args.micro_bs * args.grad_accum}) | max_len={args.max_length}",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    tokenizer = getattr(processor, "tokenizer", processor)
    base_model = AutoModelForImageTextToText.from_pretrained(
        args.model_id,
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
    # Keep tiny 4-row new_token_embeds on the same device as base_model.
    model.new_token_embeds.data = model.new_token_embeds.data.to(device)

    alloc, driver = _mps_mem_gb()
    print(
        f"[model] hidden={model.hidden_size} | slots={model.taste_encoder.config['slots']} | "
        f"MPS mem: alloc={alloc:.2f}GB, driver={driver:.2f}GB",
        flush=True,
    )

    if args.bench_steps is not None:
        model.freeze_for_stage1()
        stats = train_stage(
            model,
            sft_dir / "stage1_train.jsonl",
            sft_dir / "stage1_val.jsonl",
            save_dir=out_dir / "_bench_tmp",
            stage_name="Bench-MPS-2B",
            epochs=1,
            batch_size=args.micro_bs,
            grad_accum=args.grad_accum,
            lr_adapter=1e-3,
            max_length=args.max_length,
            log_every=1,
            max_steps=args.bench_steps,
        )
        alloc, driver = _mps_mem_gb()
        print(f"[bench] Done! Peak/current MPS mem: alloc={alloc:.2f}GB, driver={driver:.2f}GB | {stats}", flush=True)
        return

    # Stage 1: Modal alignment (auto-resume if stage1 checkpoint already exists)
    s1_dir = out_dir / "stage1"
    if (s1_dir / "taste_encoder.pt").exists():
        print(f"\n[stage1] Found existing checkpoint at {s1_dir}, loading & skipping Stage 1...", flush=True)
        model.load_taste_checkpoint(s1_dir, load_lora=False)
        s1_stats = {"resumed": True}
    else:
        print("\n[stage1] Modal alignment v3 (frozen Qwen3.5-2B, Slot-Factored TasteEncoder)...", flush=True)
        model.freeze_for_stage1()
        s1_stats = train_stage(
            model,
            sft_dir / "stage1_train.jsonl",
            sft_dir / "stage1_val.jsonl",
            save_dir=s1_dir,
            stage_name="Stage1-Align-2B-v3",
            epochs=args.stage1_epochs,
            batch_size=args.micro_bs,
            grad_accum=args.grad_accum,
            lr_adapter=1e-3,
            lr_lora=1e-3,
            max_length=args.max_length,
            log_every=20,
        )
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    # Stage 2: Regularized Joint LoRA SFT v3
    print("\n[stage2] Regularized Joint LoRA SFT v3 (r=8, lr_lora=5e-5, wd=0.05)...", flush=True)
    model.load_taste_checkpoint(s1_dir, load_lora=False)
    model.enable_lora_for_stage2(r=8, lora_alpha=16, lora_dropout=0.10)
    s2_stats = train_stage(
        model,
        sft_dir / "stage2_train.jsonl",
        sft_dir / "stage2_val.jsonl",
        save_dir=out_dir / "stage2",
        stage_name="Stage2-JointSFT-2B-v3",
        epochs=args.stage2_epochs,
        batch_size=args.micro_bs,
        grad_accum=args.grad_accum,
        lr_adapter=2.0e-4,
        lr_lora=5e-5,
        weight_decay=0.05,
        max_length=args.max_length,
        log_every=20,
        eval_every_steps=args.eval_every_steps,
        early_stop_patience=2,
    )
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # Closed-loop 5-part evaluation
    print("\n[eval] Running Closed-Loop Bidirectional Evaluation (2B v3)...", flush=True)
    model.load_taste_checkpoint(out_dir / "stage2", load_lora=True)
    if hasattr(model.base_model, "config") and hasattr(model.base_model.config, "use_cache"):
        model.base_model.config.use_cache = True
    if hasattr(model.base_model, "config") and hasattr(model.base_model.config, "text_config"):
        model.base_model.config.text_config.use_cache = True

    lib = FlavorLibrary.load(proc_dir, load_models=True, device="cpu")
    eval_report = run_closed_loop_eval(model, lib, out_path=out_dir / "eval_report.json")
    print("\n=== CLOSED-LOOP EVAL REPORT (2B v3) ===", flush=True)
    print(json.dumps(eval_report, indent=2, ensure_ascii=False), flush=True)

    (out_dir / "train_summary.json").write_text(
        json.dumps(
            {
                "device": str(device),
                "model_id": args.model_id,
                "sft": sft_summary,
                "stage1": s1_stats,
                "stage2": s2_stats,
                "elapsed_min": round((time.time() - t0) / 60.0, 1),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n[done] Local 2B v3 training complete in {(time.time() - t0)/60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
