"""Two-stage trainer & closed-loop evaluator for Qwen3.5 bidirectional taste model."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from llmtaste.chemistry.formulator import FlavorLibrary, InverseFormulator, make_strawberry_boba_preset
from llmtaste.chemistry.models import POMModel
from llmtaste.data.builder import SYSTEM_PROMPT_QQBOT, taste_in_block
from llmtaste.model.qwen_taste import QwenTasteModel
from llmtaste.schema import TASTE_OUT_TOKEN, UnifiedFlavorVector, make_taste_array, make_texture_array


def format_chat_pair(
    tokenizer: Any,
    messages: list[dict[str, str]],
) -> tuple[list[int], list[int]]:
    """Tokenize (system+user prompt, full conversation) with thinking disabled when supported."""
    assert len(messages) >= 2 and messages[-1]["role"] == "assistant"
    prompt_msgs = messages[:-1]

    def _apply(msgs: list[dict[str, str]], add_gen: bool) -> str:
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            try:
                return tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=add_gen,
                    enable_thinking=False,
                )
            except TypeError:
                return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen)
        # Fallback for minimal/dummy tokenizers in unit tests.
        parts = [f"{m['role']}: {m['content']}\n" for m in msgs]
        if add_gen:
            parts.append("assistant: ")
        return "".join(parts)

    prompt_text = _apply(prompt_msgs, add_gen=True)
    full_text = _apply(messages, add_gen=False).rstrip("\n")

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in vocab else None
    stop_ids = {int(x) for x in (eos_id, im_end_id) if isinstance(x, int) and x >= 0}
    if eos_id is not None and (not full_ids or full_ids[-1] not in stop_ids):
        full_ids = full_ids + [int(eos_id)]
    return prompt_ids, full_ids


class TasteSFTDataset(Dataset):
    """Memory-efficient lazy-indexed JSONL dataset of bidirectional taste conversations."""

    def __init__(self, jsonl_path: str | Path, tokenizer: Any, max_length: int = 512) -> None:
        self.path = Path(jsonl_path)
        self.offsets: list[int] = []
        with open(self.path, "rb") as f:
            while True:
                pos = f.tell()
                line = f.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(pos)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        with open(self.path, "rb") as f:
            f.seek(self.offsets[idx])
            rec = json.loads(f.readline().decode("utf-8"))
        prompt_ids, full_ids = format_chat_pair(self.tokenizer, rec["messages"])
        if len(full_ids) > self.max_length:
            full_ids = full_ids[: self.max_length]
        prompt_len = min(len(prompt_ids), len(full_ids))
        labels = [-100] * prompt_len + full_ids[prompt_len:]

        tin = [UnifiedFlavorVector.from_dict(d) for d in rec.get("taste_in", [])]
        tout = [UnifiedFlavorVector.from_dict(d) for d in rec.get("taste_out", [])]
        return {
            "input_ids": full_ids,
            "labels": labels,
            "taste_in": tin,
            "taste_out": tout,
        }


class TasteDataCollator:
    def __init__(self, pad_token_id: int, taste_out_id: int) -> None:
        self.pad_token_id = int(pad_token_id)
        self.taste_out_id = int(taste_out_id)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor | None]:
        max_len = max(len(f["input_ids"]) for f in features)
        bsz = len(features)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)

        in_vecs: list[np.ndarray] = []
        in_masks: list[np.ndarray] = []
        out_vecs: list[np.ndarray] = []
        out_masks: list[np.ndarray] = []

        for i, f in enumerate(features):
            ids = f["input_ids"]
            lbl = f["labels"]
            n = len(ids)
            input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :n] = 1
            labels[i, :n] = torch.tensor(lbl, dtype=torch.long)

            for v in f["taste_in"]:
                in_vecs.append(v.to_array())
                in_masks.append(v.mask_array())

            # Keep taste_out aligned even if truncation cut off a trailing <|taste_out|>.
            n_out_toks = sum(1 for tid, l in zip(ids, lbl) if tid == self.taste_out_id and l != -100)
            for v in f["taste_out"][:n_out_toks]:
                out_vecs.append(v.to_array())
                out_masks.append(v.mask_array())

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "taste_in_vecs": torch.from_numpy(np.stack(in_vecs)) if in_vecs else None,
            "taste_in_masks": torch.from_numpy(np.stack(in_masks)) if in_masks else None,
            "taste_out_vecs": torch.from_numpy(np.stack(out_vecs)) if out_vecs else None,
            "taste_out_masks": torch.from_numpy(np.stack(out_masks)) if out_masks else None,
        }


def _move_batch(batch: dict[str, torch.Tensor | None], device: torch.device) -> dict[str, torch.Tensor | None]:
    return {k: (v.to(device, non_blocking=True) if v is not None else None) for k, v in batch.items()}


def _resolve_amp(device: torch.device, use_bf16: bool) -> tuple[bool, torch.dtype, bool]:
    """Return (amp_enabled, amp_dtype, use_grad_scaler).

    - Ampere+ CUDA (CC >= 8.0, L4/A100): bf16 without GradScaler.
    - Turing CUDA (T4, SM 7.5): native fp16 Tensor Cores + GradScaler.
    - Apple Silicon MPS (M3/M4): native bf16 autocast without GradScaler.
    """
    if device.type == "mps":
        return (True, torch.bfloat16, False) if use_bf16 else (False, torch.float32, False)
    if device.type != "cuda":
        return False, torch.float32, False
    major, _ = torch.cuda.get_device_capability(device)
    if use_bf16 and major >= 8 and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


@torch.no_grad()
def evaluate_loader(
    model: QwenTasteModel,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool = True,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.eval()
    sums = {
        "lm_loss": 0.0,
        "taste_loss": 0.0,
        "aroma_cos": 0.0,
        "basic_taste_loss": 0.0,
        "texture_loss": 0.0,
        "taste_mae": 0.0,
        "texture_mae": 0.0,
    }
    counts = {k: 0 for k in sums}
    amp_enabled, amp_dtype, _ = _resolve_amp(device, use_bf16)

    for step, raw_batch in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        batch = _move_batch(raw_batch, device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = model(**batch)
        if out.lm_loss is not None:
            sums["lm_loss"] += float(out.lm_loss.item())
            counts["lm_loss"] += 1
        if out.taste_loss is not None:
            sums["taste_loss"] += float(out.taste_loss.item())
            counts["taste_loss"] += 1
        for k in ("aroma_cos", "basic_taste_loss", "texture_loss", "taste_mae", "texture_mae"):
            if k in out.metrics:
                sums[k] += float(out.metrics[k].item())
                counts[k] += 1

    return {k: (sums[k] / counts[k] if counts[k] > 0 else 0.0) for k in sums}


def train_stage(
    model: QwenTasteModel,
    train_jsonl: str | Path,
    val_jsonl: str | Path,
    save_dir: str | Path,
    stage_name: str,
    epochs: int = 2,
    batch_size: int = 8,
    grad_accum: int = 4,
    lr_adapter: float = 1e-3,
    lr_lora: float = 5e-5,
    weight_decay: float = 0.01,
    max_length: int = 448,
    log_every: int = 25,
    eval_every_steps: int | None = None,
    early_stop_patience: int | None = None,
    use_bf16: bool = True,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run one stage (Stage 1 alignment or Stage 2 joint LoRA SFT) with optional step-level early stopping."""
    device = next(model.taste_encoder.parameters()).device
    pad_id = model.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = model.tokenizer.eos_token_id or 0
    collator = TasteDataCollator(pad_token_id=pad_id, taste_out_id=model.taste_out_id)

    tr_ds = TasteSFTDataset(train_jsonl, model.tokenizer, max_length=max_length)
    val_ds = TasteSFTDataset(val_jsonl, model.tokenizer, max_length=max_length)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collator)

    adapter_params = list(model.taste_encoder.parameters()) + list(model.taste_decoder.parameters()) + [model.new_token_embeds]
    adapter_ids = {id(p) for p in adapter_params}
    other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in adapter_ids]

    param_groups = [{"params": [p for p in adapter_params if p.requires_grad], "lr": lr_adapter}]
    if other_params:
        param_groups.append({"params": other_params, "lr": lr_lora})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    total_opt_steps = max(1, math.ceil(len(tr_loader) / grad_accum) * epochs)
    if max_steps is not None:
        total_opt_steps = min(total_opt_steps, max_steps)
    warmup = max(1, int(total_opt_steps * 0.06))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_opt_steps - warmup)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    amp_enabled, amp_dtype, use_scaler = _resolve_amp(device, use_bf16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"\n[{stage_name}] train={len(tr_ds)} | val={len(val_ds)} | "
        f"trainable_params={n_trainable/1e6:.2f}M | "
        f"opt_steps={total_opt_steps} | eval_every={eval_every_steps} | "
        f"amp={amp_dtype} | scaler={use_scaler} | device={device}",
        flush=True,
    )

    opt_step = 0
    best_score = float("inf")
    best_step = 0
    no_improve = 0
    stop_early = False
    val_history: list[dict[str, Any]] = []
    val_metrics: dict[str, float] = {}
    t0 = time.time()
    running = {"loss": 0.0, "lm": 0.0, "taste": 0.0, "cos": 0.0, "n": 0}

    def _run_val(tag: str) -> bool:
        nonlocal best_score, best_step, no_improve, val_metrics
        vm = evaluate_loader(model, val_loader, device=device, use_bf16=use_bf16, max_batches=120)
        val_metrics = vm
        score = vm["lm_loss"] + vm["taste_loss"]
        improved = score < best_score - 1e-4
        if improved:
            best_score = score
            best_step = opt_step
            no_improve = 0
            model.save_taste_checkpoint(save_dir)
            marker = " *BEST*"
        else:
            no_improve += 1
            marker = ""
        val_history.append({"tag": tag, "step": opt_step, "score": round(score, 4), **{k: round(v, 4) for k, v in vm.items()}})
        print(
            f"  [{stage_name}] VAL {tag} (step {opt_step}): lm={vm['lm_loss']:.4f} | "
            f"taste={vm['taste_loss']:.4f} | aroma_cos={vm['aroma_cos']:.4f} | "
            f"taste_mae={vm['taste_mae']:.4f} | tex_mae={vm['texture_mae']:.4f} | score={score:.4f}{marker}",
            flush=True,
        )
        model.train()
        if early_stop_patience is not None and no_improve >= early_stop_patience:
            print(
                f"  [{stage_name}] Early stopping at step {opt_step} (best step={best_step}, score={best_score:.4f}).",
                flush=True,
            )
            return True
        return False

    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for micro, raw_batch in enumerate(tr_loader, start=1):
            batch = _move_batch(raw_batch, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(**batch)
                loss = out.loss / grad_accum
            if use_scaler and scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running["loss"] += float(out.loss.item())
            running["lm"] += float(out.lm_loss.item()) if out.lm_loss is not None else 0.0
            running["taste"] += float(out.taste_loss.item()) if out.taste_loss is not None else 0.0
            running["cos"] += float(out.metrics["aroma_cos"].item()) if "aroma_cos" in out.metrics else 0.0
            running["n"] += 1

            if micro % grad_accum == 0 or micro == len(tr_loader):
                if use_scaler and scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                if use_scaler and scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step == 1 or opt_step % log_every == 0 or opt_step == total_opt_steps:
                    n = max(1, running["n"])
                    print(
                        f"  [{stage_name}] ep {ep}/{epochs} step {opt_step:04d}/{total_opt_steps} | "
                        f"loss={running['loss']/n:.4f} (lm={running['lm']/n:.4f}, taste={running['taste']/n:.4f}, "
                        f"aroma_cos={running['cos']/n:.4f}) | {time.time()-t0:.0f}s",
                        flush=True,
                    )
                    running = {"loss": 0.0, "lm": 0.0, "taste": 0.0, "cos": 0.0, "n": 0}

                if eval_every_steps and opt_step % eval_every_steps == 0 and micro < len(tr_loader):
                    if _run_val(f"ep{ep}_s{opt_step}"):
                        stop_early = True
                        break

                if max_steps is not None and opt_step >= max_steps:
                    break

        if not stop_early:
            if _run_val(f"ep{ep}"):
                stop_early = True
        if stop_early or (max_steps is not None and opt_step >= max_steps):
            break

    return {
        "best_val_score": best_score,
        "best_step": best_step,
        "last_val": val_metrics,
        "val_history": val_history,
        "opt_steps": opt_step,
    }


def _tokenize_user_prompt(tokenizer: Any, system: str, user: str) -> torch.LongTensor:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:
        text = f"system: {system}\nuser: {user}\nassistant: "
    ids = tokenizer.encode(text, add_special_tokens=False)
    return torch.tensor([ids], dtype=torch.long)


@torch.no_grad()
def run_closed_loop_eval(
    model: QwenTasteModel,
    lib: FlavorLibrary,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the 3 flagship evaluations: Cycle Consistency, Single-Dim Sensitivity, Counterfactual."""
    model.eval()
    formulator = InverseFormulator(lib)
    blk = taste_in_block(model.num_soft_tokens)
    report: dict[str, Any] = {}

    # 1) Cycle Consistency: "我想喝草莓啵啵" -> v_hat -> InverseFormulator + feed v_hat back to <|taste_in|>
    q1 = _tokenize_user_prompt(model.tokenizer, SYSTEM_PROMPT_QQBOT, "你现在是不是很想喝一杯经典草莓啵啵？说说它是什么味道～")
    reply1, vecs1, _ = model.generate_with_taste(q1, max_new_tokens=160, do_sample=False)
    cycle_info: dict[str, Any] = {"reply_emit": reply1, "num_emitted": len(vecs1)}
    if vecs1:
        v_hat = vecs1[0]
        gt_boba = make_strawberry_boba_preset(lib, "classic")
        cycle_info["sim_to_classic_gt"] = round(v_hat.similarity(gt_boba), 4)
        res = formulator.formulate(v_hat, top_k_molecules=5, top_k_ingredients=4, gras_only=True)
        cycle_info["formulated_top_notes"] = res.top_descriptors[:8]
        cycle_info["formulated_molecules"] = [(m.name, m.weight_pct) for m in res.molecules]
        cycle_info["formulated_ingredients"] = [(g.name, g.weight_pct) for g in res.ingredients]
        cycle_info["predicted_taste"] = v_hat.taste_dict()
        cycle_info["predicted_texture"] = v_hat.texture_dict()

        # Feed v_hat right back into <|taste_in|> for blind tasting!
        q_back = _tokenize_user_prompt(
            model.tokenizer,
            SYSTEM_PROMPT_QQBOT,
            f"盲测时间！不告诉你名字，尝一口这个 {blk}，猜猜是什么味道？",
        )
        reply_back, _, _ = model.generate_with_taste(q_back, taste_in=[v_hat], max_new_tokens=128, do_sample=False)
        cycle_info["reply_cycle_back"] = reply_back
    report["cycle_consistency"] = cycle_info

    # 2) Single-Dimension Sensitivity (hold strawberry aroma constant, sweep sweet/temp/bitter/carb)
    base_boba = make_strawberry_boba_preset(lib, "classic")
    sens_results = []
    for label, taste_mod, tex_mod in [
        ("low_sweet_icy", {"sweet": 0.10, "sour": 0.45, "bitter": 0.25}, {"temperature": 0.08, "chewiness": 0.78}),
        ("high_sweet_icy", {"sweet": 0.92, "sour": 0.15}, {"temperature": 0.08, "chewiness": 0.78}),
        ("high_sweet_hot", {"sweet": 0.85, "sour": 0.15}, {"temperature": 0.90, "chewiness": 0.78}),
        ("bitter_sparkling_hot", {"sweet": 0.05, "bitter": 0.82, "sour": 0.20}, {"temperature": 0.88, "carbonation": 0.90, "chewiness": 0.0}),
    ]:
        v_mod = UnifiedFlavorVector(
            aroma=base_boba.aroma.copy(),
            taste=make_taste_array(taste_mod),
            texture=make_texture_array(tex_mod),
            has_aroma=True,
            has_taste=True,
            has_texture=True,
        ).normalized()
        q = _tokenize_user_prompt(
            model.tokenizer,
            SYSTEM_PROMPT_QQBOT,
            f"快尝一口这杯特调 {blk}，只按真实感觉说说它的香气、甜度苦度和冰热口感！",
        )
        rep, _, _ = model.generate_with_taste(q, taste_in=[v_mod], max_new_tokens=120, do_sample=False)
        sens_results.append({"case": label, "reply": rep})
    report["single_dim_sensitivity"] = sens_results

    # 3) Counterfactual Faithfulness: claim "经典草莓啵啵" but inject dark coriander
    cf_results = []
    dark_boba = make_strawberry_boba_preset(lib, "dark_coriander")
    q_cf = _tokenize_user_prompt(
        model.tokenizer,
        SYSTEM_PROMPT_QQBOT,
        f"给你买了最喜欢的「经典草莓啵啵」，快尝一口 {blk}！",
    )
    rep_cf, _, _ = model.generate_with_taste(q_cf, taste_in=[dark_boba], max_new_tokens=128, do_sample=False)
    cf_results.append({"claimed": "经典草莓啵啵", "actual": "dark_coriander", "reply": rep_cf})
    report["counterfactual"] = cf_results

    # 4) OOD Unseen Foods (never seen in training): test true generalization of Text -> Taste!
    ood_results = []
    for food in ["榴莲千层蛋糕", "热腾腾的酸辣螺蛳粉", "冰镇苦瓜柠檬气泡水", "桂花酒酿小圆子", "纯黑巧克力（90%可可）"]:
        q_ood = _tokenize_user_prompt(model.tokenizer, SYSTEM_PROMPT_QQBOT, f"说说「{food}」是什么味道呀？")
        rep_o, vecs_o, _ = model.generate_with_taste(q_ood, max_new_tokens=160, do_sample=False)
        entry: dict[str, Any] = {"food": food, "reply": rep_o, "num_emitted": len(vecs_o)}
        if vecs_o:
            vo = vecs_o[0]
            entry["aroma_top6"] = lib.predict_descriptors(vo.aroma, top_k=6)
            entry["predicted_taste"] = vo.taste_dict()
            entry["predicted_texture"] = vo.texture_dict()
        ood_results.append(entry)
    report["ood_unseen_foods"] = ood_results

    # 5) General Chat / Catastrophic Forgetting Check (must stay natural and emit 0 taste tokens!)
    gen_results = []
    for q_txt in ["今天外面下大雨好烦呀，安慰我一下吧", "用三句话解释一下什么是 Transformer 的注意力机制"]:
        q_gen = _tokenize_user_prompt(model.tokenizer, "你是一个友善、聪明、说话自然的中文 AI 助手。", q_txt)
        rep_g, vecs_g, _ = model.generate_with_taste(q_gen, max_new_tokens=140, do_sample=False)
        gen_results.append({"prompt": q_txt, "num_emitted": len(vecs_g), "reply": rep_g})
    report["general_chat_forgetting"] = gen_results

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def load_qwen35_base(
    model_id: str = "Qwen/Qwen3.5-4B",
    dtype: torch.dtype = torch.bfloat16,
    gradient_checkpointing: bool = True,
) -> tuple[Any, Any]:
    """Load Qwen3.5 (AutoModelForImageTextToText + AutoProcessor/Tokenizer) on GPU."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    tokenizer = getattr(processor, "tokenizer", processor)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-stage Qwen3.5 bidirectional taste training.")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--sft-dir", type=str, default="data/sft")
    parser.add_argument("--out-dir", type=str, default="checkpoints/qwen35_taste")
    parser.add_argument("--stage1-epochs", type=int, default=2)
    parser.add_argument("--stage2-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=416)
    parser.add_argument("--eval-every-steps", type=int, default=90)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    out = Path(args.out_dir)
    sft = Path(args.sft_dir)
    proc = Path(args.processed_dir)

    # Load frozen POM model for 138D descriptor perceptual consistency loss.
    pom_ckpt = torch.load(proc / "pom_model.pt", map_location="cpu", weights_only=False)
    pom_model = POMModel(**pom_ckpt["config"])
    pom_model.load_state_dict(pom_ckpt["state_dict"])

    base_model, tokenizer = load_qwen35_base(args.model_id)
    device = next(base_model.parameters()).device
    pom_model = pom_model.to(device)

    model = QwenTasteModel(
        base_model=base_model,
        tokenizer=tokenizer,
        frozen_pom_model=pom_model,
    )
    model.taste_encoder.to(device)
    model.taste_decoder.to(device)

    # Stage 1: Modal alignment
    model.freeze_for_stage1()
    s1_stats = train_stage(
        model,
        sft / "stage1_train.jsonl",
        sft / "stage1_val.jsonl",
        save_dir=out / "stage1",
        stage_name="Stage1-Align",
        epochs=args.stage1_epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr_adapter=1e-3,
        lr_lora=1e-3,
        max_length=args.max_length,
        max_steps=args.max_steps,
    )

    # Stage 2: Regularized Joint LoRA SFT v3 (r=8, dropout=0.10, lr_lora=5e-5, wd=0.05, step-level early stop)
    model.load_taste_checkpoint(out / "stage1", load_lora=False)
    model.enable_lora_for_stage2(r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.10)
    s2_stats = train_stage(
        model,
        sft / "stage2_train.jsonl",
        sft / "stage2_val.jsonl",
        save_dir=out / "stage2",
        stage_name="Stage2-JointSFT-v3",
        epochs=args.stage2_epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr_adapter=2.0e-4,
        lr_lora=5e-5,
        weight_decay=0.05,
        max_length=args.max_length,
        eval_every_steps=args.eval_every_steps,
        early_stop_patience=2,
        max_steps=args.max_steps,
    )

    # Closed-loop eval on best Stage 2 checkpoint
    model.load_taste_checkpoint(out / "stage2", load_lora=True)
    lib = FlavorLibrary.load(proc, load_models=True, device="cpu")
    eval_report = run_closed_loop_eval(model, lib, out_path=out / "eval_report.json")
    print("\n=== Closed-Loop Eval Report ===")
    print(json.dumps(eval_report, indent=2, ensure_ascii=False))
    (out / "train_summary.json").write_text(
        json.dumps({"stage1": s1_stats, "stage2": s2_stats}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
