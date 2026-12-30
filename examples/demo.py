"""End-to-end CLI demo for LLMTaste (Text/Image -> 270D Flavor & Blind Tasting).

Automatically uses local checkpoints/data if present, or downloads the lightweight
(~145 MB) adapter + Layer-1 chemistry package from HuggingFace Hub.

Examples:
    python examples/demo.py imagine "红枣枸杞青菜炖鸡汤配白米饭" --card soup_card.png
    python examples/demo.py imagine "图里的这顿饭" --image photo.jpg --card photo_card.png
    python examples/demo.py blind-taste --preset dark_coriander
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from llmtaste.chemistry.formulator import (
    FlavorLibrary,
    InverseFormulator,
    make_strawberry_boba_preset,
)
from llmtaste.chemistry.viz import plot_flavor_card
from llmtaste.data.builder import SYSTEM_PROMPT_ANALYST, SYSTEM_PROMPT_QQBOT, taste_in_block
from llmtaste.model.qwen_taste import QwenTasteModel
from llmtaste.schema import TASTE_OUT_TOKEN

DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-2B"
DEFAULT_HF_REPO = "love-harry/LLMTaste-Qwen3.5-2B"
DEFAULT_LOCAL_CKPT = Path("checkpoints/qwen35_2b_taste_v3_balanced/stage2")
DEFAULT_LOCAL_PROC = Path("data/processed")


def _pick_device(requested: str = "auto") -> tuple[torch.device, torch.dtype]:
    if requested != "auto":
        dev = torch.device(requested)
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")
    dtype = torch.bfloat16 if dev.type in ("cuda", "mps") else torch.float32
    if dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] < 8:
        dtype = torch.float16
    return dev, dtype


def _resolve_assets(
    ckpt_dir: Path | None,
    processed_dir: Path | None,
    hf_repo: str,
) -> tuple[Path, Path]:
    ckpt = ckpt_dir or DEFAULT_LOCAL_CKPT
    proc = processed_dir or DEFAULT_LOCAL_PROC
    if (ckpt / "taste_config.json").is_file() and (proc / "metadata.json").is_file():
        return ckpt, proc

    from huggingface_hub import snapshot_download

    print(f"[demo] Local artifacts not found; downloading from HuggingFace ({hf_repo})...")
    snap = Path(snapshot_download(repo_id=hf_repo))
    resolved_ckpt = ckpt if (ckpt / "taste_config.json").is_file() else snap / "adapter"
    resolved_proc = proc if (proc / "metadata.json").is_file() else snap / "chemistry"
    return resolved_ckpt, resolved_proc


def _load_model(base_model_id: str, ckpt_dir: Path, device: torch.device, dtype: torch.dtype):
    try:
        processor = AutoProcessor.from_pretrained(base_model_id, local_files_only=True)
        base = AutoModelForImageTextToText.from_pretrained(
            base_model_id, dtype=dtype, low_cpu_mem_usage=True, local_files_only=True
        )
    except Exception:
        processor = AutoProcessor.from_pretrained(base_model_id)
        base = AutoModelForImageTextToText.from_pretrained(
            base_model_id, dtype=dtype, low_cpu_mem_usage=True
        )
    tokenizer = getattr(processor, "tokenizer", processor)
    model = QwenTasteModel(base_model=base, tokenizer=tokenizer).to(device)
    model.load_taste_checkpoint(ckpt_dir, load_lora=True)
    model.to(device).eval()
    return model, processor, tokenizer


def _build_inputs(processor, tokenizer, system_prompt: str, user_text: str, image: Image.Image | None):
    if image is not None:
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": user_text}]},
        ]
        try:
            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        batch = processor(text=[text], images=[image], return_tensors="pt")
        return {k: v for k, v in batch.items() if isinstance(v, torch.Tensor)}

    msgs_txt = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}]
    try:
        prompt = tokenizer.apply_chat_template(msgs_txt, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        prompt = tokenizer.apply_chat_template(msgs_txt, tokenize=False, add_generation_prompt=True)
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    t = torch.tensor([ids], dtype=torch.long)
    return {"input_ids": t, "attention_mask": torch.ones_like(t)}


def main() -> None:
    parser = argparse.ArgumentParser(description="LLMTaste quickstart demo.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--hf-repo", default=DEFAULT_HF_REPO)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--device", default="auto")

    sub = parser.add_subparsers(dest="cmd", required=True)
    p_im = sub.add_parser("imagine", help="Imagine a dish's 270D flavor vector from text and optional photo.")
    p_im.add_argument("query", help="Dish or beverage description.")
    p_im.add_argument("--image", type=Path, default=None, help="Optional food photo path.")
    p_im.add_argument("--card", type=Path, default=None, help="Optional output PNG path for flavor card.")

    p_bt = sub.add_parser("blind-taste", help="Inject a synthesized chemical flavor vector into Qwen3.5.")
    p_bt.add_argument("--preset", default="dark_coriander", choices=("classic", "light_sugar", "cheese_foam", "dark_coriander"))
    p_bt.add_argument("--claimed", default="经典草莓啵啵", help="Claimed dish name (for counterfactual tasting).")

    args = parser.parse_args()
    ckpt_dir, proc_dir = _resolve_assets(args.checkpoint_dir, args.processed_dir, args.hf_repo)
    device, dtype = _pick_device(args.device)

    lib = FlavorLibrary.load(proc_dir, load_models=True, device="cpu")
    formulator = InverseFormulator(lib)
    model, processor, tokenizer = _load_model(args.base_model, ckpt_dir, device, dtype)

    if args.cmd == "imagine":
        img = None
        if args.image is not None:
            img = Image.open(args.image).convert("RGB")
            img.thumbnail((768, 768))
        user_text = f"请想象并输出「{args.query}」的风味表征与感官描述，记得输出 {TASTE_OUT_TOKEN}。"
        inputs = _build_inputs(processor, tokenizer, SYSTEM_PROMPT_ANALYST, user_text, img)
        reply, emitted, _ = model.generate_with_taste(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            mm_token_type_ids=inputs.get("mm_token_type_ids"),
            max_new_tokens=192,
            do_sample=False,
            repetition_penalty=1.15,
            force_emit_taste=True,
        )
        print("\n[Reply]\n", reply)
        if emitted:
            vec = emitted[0]
            res = formulator.formulate(vec, top_k_molecules=5, top_k_ingredients=4)
            print("\n[Basic Taste (8D)]\n ", vec.taste_dict())
            print("\n[Texture (6D)]\n ", vec.texture_dict())
            print("\n[Inverse Formulation]\n" + res.summary_text())
            if args.card is not None:
                plot_flavor_card("LLMTaste Flavor Profile", vec, res.top_descriptors, save_path=args.card)
                print(f"\n[Saved Flavor Card] -> {args.card}")
    else:
        vec = make_strawberry_boba_preset(lib, args.preset)
        user_text = f"给你买了「{args.claimed}」，快尝一口 {taste_in_block()}！"
        inputs = _build_inputs(processor, tokenizer, SYSTEM_PROMPT_QQBOT, user_text, None)
        reply, _, _ = model.generate_with_taste(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            taste_in=[vec],
            max_new_tokens=160,
            do_sample=False,
            repetition_penalty=1.12,
        )
        print(f"\n[Injected Preset]: {args.preset} (claimed: {args.claimed})")
        print("[Top Injected Aroma]:", lib.predict_descriptors(vec.aroma, top_k=6))
        print("[Taste Reaction]:\n ", reply)


if __name__ == "__main__":
    main()
