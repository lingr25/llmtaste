"""Inference engine for LLMTaste QQ-bot service (Qwen3.5-2B v3 + Chemistry + Flavor Cards)."""

from __future__ import annotations

import base64
import io
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image

from llmtaste.chemistry.formulator import (
    FlavorLibrary,
    InverseFormulator,
    make_strawberry_boba_preset,
)
from llmtaste.chemistry.viz import plot_flavor_card
from llmtaste.data.builder import SYSTEM_PROMPT_QQBOT, taste_in_block
from llmtaste.model.qwen_taste import QwenTasteModel
from llmtaste.schema import TASTE_OUT_TOKEN, UnifiedFlavorVector

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-2B"
DEFAULT_CHECKPOINT_DIR = "checkpoints/qwen35_2b_taste_v3_polished/stage2"
DEFAULT_PROCESSED_DIR = "data/processed"
PRESET_NAMES = ("classic", "light_sugar", "cheese_foam", "dark_coriander")


def _pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _clean_qq_reply(raw: str) -> str:
    """Strip <|taste_out|> and trailing vector-pointer clauses cleanly for QQ chat bubbles."""
    txt = re.sub(
        r"[，,；;—\-]*\s*(?:综合风味(?:就是|为)|对应(?:的)?(?:风味|味觉)(?:向量|表征)?(?:就是|为|是)?|锁定味道|味觉表征如下)\s*"
        + re.escape(TASTE_OUT_TOKEN),
        "",
        raw,
    )
    txt = txt.replace(TASTE_OUT_TOKEN, "")
    txt = re.sub(r"\s{2,}", " ", txt)
    txt = re.sub(r"[，,；;]\s*([。！!～~])", r"\1", txt)
    return txt.strip()


class TasteBotEngine:
    """Thread-safe local engine combining Qwen3.5-2B v3 taste model + GRAS chemistry + PNG cards."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR,
        processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
        device: str = "auto",
    ) -> None:
        self.model_id = model_id
        self.checkpoint_dir = Path(checkpoint_dir)
        self.processed_dir = Path(processed_dir)
        self.device = _pick_device(device)
        self._lock = threading.Lock()

        t0 = time.time()
        self.lib = FlavorLibrary.load(self.processed_dir, load_models=True, device="cpu")
        self.formulator = InverseFormulator(self.lib)

        os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
        from transformers import AutoModelForImageTextToText, AutoProcessor

        dtype = torch.bfloat16 if self.device.type in ("cuda", "mps") else torch.float32
        if self.device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(self.device)
            if major < 8:
                dtype = torch.float16

        self.processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        base_model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        ).to(self.device)
        if hasattr(base_model.config, "use_cache"):
            base_model.config.use_cache = True
        if hasattr(base_model.config, "text_config") and hasattr(base_model.config.text_config, "use_cache"):
            base_model.config.text_config.use_cache = True

        self.model = QwenTasteModel(base_model=base_model, tokenizer=self.tokenizer)
        self.model.taste_encoder.to(self.device)
        self.model.taste_decoder.to(self.device)
        self.model.new_token_embeds.data = self.model.new_token_embeds.data.to(self.device)
        self.model.load_taste_checkpoint(self.checkpoint_dir, load_lora=True)
        self.model.eval()
        self.load_seconds = round(time.time() - t0, 2)

    def render_card_png(self, title: str, flavor: UnifiedFlavorVector) -> bytes:
        """Render a 3-panel PNG flavor card and return raw bytes."""
        top_d = self.lib.predict_descriptors(flavor.aroma, top_k=10)
        fig = plot_flavor_card(title=title, flavor=flavor, top_descriptors=top_d, save_path=None)
        buf = io.BytesIO()
        try:
            fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
        finally:
            plt.close(fig)
        return buf.getvalue()

    def formulate_flavor(
        self,
        flavor: UnifiedFlavorVector,
        title: str = "LLMTaste Flavor Card",
        top_k_molecules: int = 5,
        top_k_ingredients: int = 4,
        gras_only: bool = True,
        render_card: bool = True,
    ) -> dict[str, Any]:
        """Run FEMA GRAS inverse formulation and optional PNG flavor card rendering."""
        res = self.formulator.formulate(
            flavor,
            top_k_molecules=top_k_molecules,
            top_k_ingredients=top_k_ingredients,
            gras_only=gras_only,
        )
        out: dict[str, Any] = {
            "vector": flavor.normalized().to_dict(),
            "taste": flavor.taste_dict(),
            "texture": flavor.texture_dict(),
            "top_aroma_notes": res.top_descriptors[:8],
            "gras_molecules": [
                {"name": m.name, "weight_pct": m.weight_pct, "smiles": m.smiles, "is_gras": m.is_gras}
                for m in res.molecules
            ],
            "natural_ingredients": [
                {"name": g.name, "weight_pct": g.weight_pct} for g in res.ingredients
            ],
            "taste_backbone": res.taste_backbone,
            "aroma_cosine_fit": round(float(res.cosine_similarity), 4),
            "disclaimer": res.disclaimer,
        }
        if render_card:
            png_bytes = self.render_card_png(title=title, flavor=flavor)
            out["card_base64"] = base64.b64encode(png_bytes).decode("ascii")
        return out

    def resolve_flavor(
        self,
        preset: str | None = None,
        vector_dict: dict[str, Any] | None = None,
        ingredients: dict[str, float] | None = None,
        molecules: dict[str, float] | None = None,
        taste_override: dict[str, float] | None = None,
        texture: dict[str, float] | None = None,
    ) -> UnifiedFlavorVector:
        """Build a UnifiedFlavorVector from a preset name, raw 270D dict, or chemical mix."""
        if vector_dict is not None:
            return UnifiedFlavorVector.from_dict(vector_dict).normalized()
        if preset is not None:
            if preset not in PRESET_NAMES:
                raise ValueError(f"Unknown preset '{preset}'. Available: {PRESET_NAMES}")
            return make_strawberry_boba_preset(self.lib, preset)
        if ingredients or molecules:
            return self.lib.mix(
                ingredients=ingredients,
                molecules=molecules,
                taste_override=taste_override,
                texture=texture,
            )
        raise ValueError("Provide one of: preset, vector_dict, ingredients, or molecules.")

    def _build_inputs(
        self,
        message: str,
        system_prompt: str,
        history: list[dict[str, str]] | None = None,
        image_base64: str | None = None,
    ) -> dict[str, torch.Tensor]:
        if image_base64:
            raw = image_base64.split(",", 1)[-1]
            img = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
            img.thumbnail((768, 768))
            msgs: list[dict[str, Any]] = [{"role": "system", "content": [{"type": "text", "text": system_prompt}]}]
            for h in history or []:
                msgs.append({"role": h["role"], "content": [{"type": "text", "text": h["content"]}]})
            msgs.append(
                {
                    "role": "user",
                    "content": [{"type": "image", "image": img}, {"type": "text", "text": message}],
                }
            )
            try:
                text = self.processor.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            proc_out = self.processor(text=[text], images=[img], return_tensors="pt")
            return {k: v for k, v in proc_out.items() if isinstance(v, torch.Tensor)}

        msgs_txt: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for h in history or []:
            msgs_txt.append({"role": h["role"], "content": h["content"]})
        msgs_txt.append({"role": "user", "content": message})
        try:
            text = self.tokenizer.apply_chat_template(
                msgs_txt, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = self.tokenizer.apply_chat_template(msgs_txt, tokenize=False, add_generation_prompt=True)
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
        }

    def chat(
        self,
        message: str,
        system_prompt: str = SYSTEM_PROMPT_QQBOT,
        history: list[dict[str, str]] | None = None,
        image_base64: str | None = None,
        taste_in: UnifiedFlavorVector | None = None,
        max_new_tokens: int = 160,
        temperature: float = 0.7,
        do_sample: bool = False,
        formulate: bool = True,
        render_card: bool = True,
        card_title: str = "QQ Bot Imagined Flavor",
    ) -> dict[str, Any]:
        """Run bidirectional taste chat (text, optional image, optional injected <|taste_in|>)."""
        user_msg = message
        taste_list: list[UnifiedFlavorVector] | None = None
        if taste_in is not None:
            blk = taste_in_block(self.model.num_soft_tokens)
            if blk not in user_msg:
                user_msg = f"{user_msg} {blk}"
            taste_list = [taste_in]

        inputs = self._build_inputs(
            message=user_msg,
            system_prompt=system_prompt,
            history=history,
            image_base64=image_base64,
        )

        t0 = time.time()
        with self._lock:
            reply, emitted, _ = self.model.generate_with_taste(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                pixel_values=inputs.get("pixel_values"),
                image_grid_thw=inputs.get("image_grid_thw"),
                mm_token_type_ids=inputs.get("mm_token_type_ids"),
                taste_in=taste_list,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=do_sample,
            )
        latency_s = round(time.time() - t0, 2)

        emitted_payload: list[dict[str, Any]] = []
        for idx, vec in enumerate(emitted):
            if formulate:
                emitted_payload.append(
                    self.formulate_flavor(
                        vec,
                        title=card_title if idx == 0 else f"{card_title} #{idx + 1}",
                        render_card=render_card,
                    )
                )
            else:
                emitted_payload.append(
                    {
                        "vector": vec.normalized().to_dict(),
                        "taste": vec.taste_dict(),
                        "texture": vec.texture_dict(),
                        "top_aroma_notes": self.lib.predict_descriptors(vec.aroma, top_k=8),
                    }
                )

        return {
            "reply": reply,
            "clean_reply": _clean_qq_reply(reply),
            "num_emitted": len(emitted),
            "emitted_tastes": emitted_payload,
            "latency_s": latency_s,
        }
