"""Lazy-loading FastAPI inference server for LLMTaste Layer 2 (Qwen3.5 bidirectional taste).

Features:
- Lazy loads Qwen3.5 + LoRA/TasteEncoder/TasteDecoder on first request (MPS / CUDA / CPU).
- Idle auto-unload watchdog (default 600s) to free Apple Silicon unified memory when unused.
- Hot-swappable checkpoint registry (`checkpoints/active.json` + `/v1/admin/reload`) so new
  versions (e.g. v3 Think-First or Qwen3.5-9B) can be activated without editing code.
"""

from __future__ import annotations

import asyncio
import base64
import gc
import io
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import Depends, FastAPI, Header, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

from llmtaste.chemistry.formulator import FlavorLibrary, InverseFormulator
from llmtaste.data.builder import SYSTEM_PROMPT_ANALYST, SYSTEM_PROMPT_QQBOT, taste_in_block
from llmtaste.schema import TASTE_OUT_TOKEN, UnifiedFlavorVector

logger = logging.getLogger("llmtaste.server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROCESSED_DIR = Path(os.environ.get("LLMTASTE_PROCESSED_DIR", str(REPO_ROOT / "data" / "processed")))
DEFAULT_CHECKPOINTS_ROOT = Path(os.environ.get("LLMTASTE_CHECKPOINTS_DIR", str(REPO_ROOT / "checkpoints")))
ACTIVE_CONFIG_PATH = Path(
    os.environ.get("LLMTASTE_ACTIVE_CONFIG", str(DEFAULT_CHECKPOINTS_ROOT / "active.json"))
)
DEFAULT_BASE_MODEL = os.environ.get("LLMTASTE_BASE_MODEL", "Qwen/Qwen3.5-2B")
DEFAULT_IDLE_UNLOAD_SEC = float(os.environ.get("LLMTASTE_IDLE_UNLOAD_SEC", "600"))
SERVER_TOKEN = os.environ.get("LLMTASTE_TOKEN", "").strip()


@dataclass
class ActiveModelConfig:
    version: str = "v3"
    checkpoint_dir: str = str(DEFAULT_CHECKPOINTS_ROOT / "qwen35_2b_taste_v3_polished" / "stage2")
    base_model: str = DEFAULT_BASE_MODEL
    prompt_style: str = "auto"  # "auto" | "v2" | "v3_think_first"
    idle_unload_sec: float = DEFAULT_IDLE_UNLOAD_SEC

    def resolved_checkpoint_path(self) -> Path:
        p = Path(self.checkpoint_dir).expanduser()
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        # Allow passing either the run dir (containing stage2/) or the stage2 dir itself.
        if (p / "stage2" / "taste_config.json").is_file():
            return p / "stage2"
        return p

    def effective_prompt_style(self) -> str:
        if self.prompt_style and self.prompt_style != "auto":
            return self.prompt_style
        text = f"{self.version} {self.checkpoint_dir}".lower()
        if "v3" in text or "think" in text:
            return "v3_think_first"
        return "v2"


def discover_checkpoints(root: Path = DEFAULT_CHECKPOINTS_ROOT) -> list[dict[str, Any]]:
    """Scan checkpoints/ for valid stage2 (or direct) taste checkpoints."""
    found: list[dict[str, Any]] = []
    if not root.exists():
        return found
    for cfg_file in sorted(root.rglob("taste_config.json")):
        ckpt_dir = cfg_file.parent
        rel = str(ckpt_dir.relative_to(REPO_ROOT)) if ckpt_dir.is_relative_to(REPO_ROOT) else str(ckpt_dir)
        run_name = ckpt_dir.parent.name if ckpt_dir.name in ("stage1", "stage2") else ckpt_dir.name
        try:
            meta = json.loads(cfg_file.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
        found.append(
            {
                "name": run_name,
                "stage": ckpt_dir.name,
                "checkpoint_dir": rel,
                "hidden_size": meta.get("hidden_size"),
                "is_peft": meta.get("is_peft"),
                "mtime": int(cfg_file.stat().st_mtime),
            }
        )
    return found


def load_active_config() -> ActiveModelConfig:
    env_ckpt = os.environ.get("LLMTASTE_CHECKPOINT", "").strip()
    if ACTIVE_CONFIG_PATH.is_file():
        try:
            raw = json.loads(ACTIVE_CONFIG_PATH.read_text(encoding="utf-8"))
            cfg = ActiveModelConfig(
                version=str(raw.get("version") or "v2"),
                checkpoint_dir=str(raw.get("checkpoint_dir") or ActiveModelConfig.checkpoint_dir),
                base_model=str(raw.get("base_model") or DEFAULT_BASE_MODEL),
                prompt_style=str(raw.get("prompt_style") or "auto"),
                idle_unload_sec=float(raw.get("idle_unload_sec", DEFAULT_IDLE_UNLOAD_SEC)),
            )
            if env_ckpt:
                cfg.checkpoint_dir = env_ckpt
            return cfg
        except Exception as exc:
            logger.warning("Failed to parse %s, using defaults: %s", ACTIVE_CONFIG_PATH, exc)
    cfg = ActiveModelConfig()
    if env_ckpt:
        cfg.checkpoint_dir = env_ckpt
    return cfg


def save_active_config(cfg: ActiveModelConfig) -> None:
    ACTIVE_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    ACTIVE_CONFIG_PATH.write_text(
        json.dumps(asdict(cfg), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _select_device_and_dtype() -> tuple[torch.device, torch.dtype]:
    forced = os.environ.get("LLMTASTE_DEVICE", "").strip().lower()
    if forced == "cpu":
        return torch.device("cpu"), torch.float32
    if (forced == "cuda" or not forced) and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        dtype = torch.bfloat16 if major >= 8 and torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), dtype
    if (forced == "mps" or not forced) and torch.backends.mps.is_available():
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def _empty_device_cache(device: torch.device | None) -> None:
    gc.collect()
    if device is None:
        return
    if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


class TasteModelManager:
    """Thread/async-safe lazy loader & idle unloader for QwenTasteModel + Layer 1."""

    def __init__(self) -> None:
        self.cfg: ActiveModelConfig = load_active_config()
        self._lock = asyncio.Lock()
        self._model: Any = None
        self._processor: Any = None
        self._tokenizer: Any = None
        self._device: torch.device | None = None
        self._dtype: torch.dtype | None = None
        self._loaded_at: float = 0.0
        self._last_used_at: float = 0.0
        self._flavor_lib: FlavorLibrary | None = None
        self._formulator: InverseFormulator | None = None

    def get_layer1(self) -> tuple[FlavorLibrary, InverseFormulator]:
        if self._flavor_lib is None:
            self._flavor_lib = FlavorLibrary.load(DEFAULT_PROCESSED_DIR, load_models=True, device="cpu")
            self._formulator = InverseFormulator(self._flavor_lib)
        return self._flavor_lib, self._formulator  # type: ignore[return-value]

    def status_dict(self) -> dict[str, Any]:
        now = time.monotonic()
        idle = round(now - self._last_used_at, 1) if self._model is not None and self._last_used_at > 0 else None
        return {
            "ok": True,
            "model_loaded": self._model is not None,
            "device": str(self._device) if self._device is not None else "unloaded",
            "dtype": str(self._dtype) if self._dtype is not None else None,
            "active_version": self.cfg.version,
            "base_model": self.cfg.base_model,
            "checkpoint_dir": str(self.cfg.resolved_checkpoint_path()),
            "checkpoint_exists": (self.cfg.resolved_checkpoint_path() / "taste_config.json").is_file(),
            "prompt_style": self.cfg.effective_prompt_style(),
            "idle_seconds": idle,
            "idle_unload_sec": self.cfg.idle_unload_sec,
            "available_checkpoints": discover_checkpoints(),
        }

    def _load_sync(self) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        from llmtaste.model.qwen_taste import QwenTasteModel

        ckpt_path = self.cfg.resolved_checkpoint_path()
        if not (ckpt_path / "taste_config.json").is_file():
            raise FileNotFoundError(f"Checkpoint not found or missing taste_config.json: {ckpt_path}")

        device, dtype = _select_device_and_dtype()
        t0 = time.perf_counter()
        logger.info(
            "Loading LLMTaste Layer 2: base=%s ckpt=%s device=%s dtype=%s",
            self.cfg.base_model,
            ckpt_path,
            device,
            dtype,
        )
        try:
            processor = AutoProcessor.from_pretrained(self.cfg.base_model, local_files_only=True)
            base_model = AutoModelForImageTextToText.from_pretrained(
                self.cfg.base_model,
                dtype=dtype,
                low_cpu_mem_usage=True,
                local_files_only=True,
            )
        except Exception:
            processor = AutoProcessor.from_pretrained(self.cfg.base_model)
            base_model = AutoModelForImageTextToText.from_pretrained(
                self.cfg.base_model,
                dtype=dtype,
                low_cpu_mem_usage=True,
            )
        tokenizer = getattr(processor, "tokenizer", processor)
        model = QwenTasteModel(base_model=base_model, tokenizer=tokenizer)
        model.to(device=device)
        model.load_taste_checkpoint(ckpt_path, load_lora=True)
        model.to(device=device)
        model.eval()

        self._model = model
        self._processor = processor
        self._tokenizer = tokenizer
        self._device = device
        self._dtype = dtype
        self._loaded_at = time.monotonic()
        self._last_used_at = self._loaded_at
        logger.info("Loaded LLMTaste Layer 2 in %.1fs on %s", time.perf_counter() - t0, device)

    def _unload_sync(self) -> bool:
        if self._model is None:
            return False
        dev = self._device
        self._model = None
        self._processor = None
        self._tokenizer = None
        self._device = None
        self._dtype = None
        self._loaded_at = 0.0
        self._last_used_at = 0.0
        _empty_device_cache(dev)
        logger.info("Unloaded LLMTaste Layer 2 and freed %s cache.", dev)
        return True

    async def unload(self) -> bool:
        async with self._lock:
            return await asyncio.to_thread(self._unload_sync)

    async def maybe_unload_idle(self) -> bool:
        if self._model is None or self.cfg.idle_unload_sec <= 0:
            return False
        if (time.monotonic() - self._last_used_at) < self.cfg.idle_unload_sec:
            return False
        async with self._lock:
            if self._model is not None and (time.monotonic() - self._last_used_at) >= self.cfg.idle_unload_sec:
                return await asyncio.to_thread(self._unload_sync)
        return False

    async def reload_config(
        self,
        *,
        checkpoint_dir: str | None = None,
        base_model: str | None = None,
        version: str | None = None,
        prompt_style: str | None = None,
        idle_unload_sec: float | None = None,
        warmup: bool = False,
    ) -> dict[str, Any]:
        async with self._lock:
            await asyncio.to_thread(self._unload_sync)
            if checkpoint_dir is not None:
                self.cfg.checkpoint_dir = checkpoint_dir.strip()
            if base_model is not None:
                self.cfg.base_model = base_model.strip()
            if version is not None:
                self.cfg.version = version.strip()
            if prompt_style is not None:
                self.cfg.prompt_style = prompt_style.strip()
            if idle_unload_sec is not None:
                self.cfg.idle_unload_sec = max(0.0, float(idle_unload_sec))
            save_active_config(self.cfg)
            if warmup:
                await asyncio.to_thread(self._load_sync)
            return self.status_dict()

    def _prepare_inputs(
        self,
        *,
        system_prompt: str,
        user_text: str,
        image: Image.Image | None = None,
    ) -> dict[str, torch.Tensor]:
        if image is not None and hasattr(self._processor, "apply_chat_template"):
            messages = [
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": user_text},
                    ],
                },
            ]
            try:
                text = self._processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                text = self._processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            batch = self._processor(text=[text], images=[image], return_tensors="pt")
            return {k: v for k, v in batch.items() if isinstance(v, torch.Tensor)}

        messages_txt = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]
        try:
            prompt_text = self._tokenizer.apply_chat_template(
                messages_txt, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_text = self._tokenizer.apply_chat_template(
                messages_txt, tokenize=False, add_generation_prompt=True
            )
        ids = self._tokenizer.encode(prompt_text, add_special_tokens=False)
        input_ids = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}

    async def imagine(self, req: "ImagineRequest") -> dict[str, Any]:
        t0 = time.perf_counter()
        async with self._lock:
            if self._model is None:
                await asyncio.to_thread(self._load_sync)
            self._last_used_at = time.monotonic()

            image: Image.Image | None = None
            if req.image_base64:
                raw_b64 = req.image_base64.split(",", 1)[-1]
                raw = base64.b64decode(raw_b64)
                image = Image.open(io.BytesIO(raw)).convert("RGB")
                image.thumbnail((768, 768))

            sys_prompt = SYSTEM_PROMPT_QQBOT if req.persona == "qqbot" else SYSTEM_PROMPT_ANALYST
            user_text = (
                f"请想象并输出「{req.query}」的风味表征与感官描述，记得输出 {TASTE_OUT_TOKEN}。"
                if TASTE_OUT_TOKEN not in req.query
                else req.query
            )

            def _run() -> tuple[str, list[UnifiedFlavorVector]]:
                inputs = self._prepare_inputs(system_prompt=sys_prompt, user_text=user_text, image=image)
                reply, emitted, _ = self._model.generate_with_taste(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                    pixel_values=inputs.get("pixel_values"),
                    image_grid_thw=inputs.get("image_grid_thw"),
                    mm_token_type_ids=inputs.get("mm_token_type_ids"),
                    max_new_tokens=req.max_new_tokens,
                    temperature=req.temperature,
                    do_sample=req.temperature > 0.0,
                    repetition_penalty=1.15,
                    force_emit_taste=True,
                )
                return reply, emitted

            reply, emitted = await asyncio.to_thread(_run)
            self._last_used_at = time.monotonic()

        result: dict[str, Any] = {
            "ok": True,
            "mode": "layer2_qwen",
            "version": self.cfg.version,
            "prompt_style": self.cfg.effective_prompt_style(),
            "reply": reply,
            "num_emitted": len(emitted),
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }
        if emitted:
            vec = emitted[0]
            result["flavor_vector"] = vec.to_dict()
            result["predicted_taste"] = vec.taste_dict()
            result["predicted_texture"] = vec.texture_dict()
            if req.include_formulation:
                lib, formulator = self.get_layer1()
                form = formulator.formulate(vec, top_k_molecules=6, top_k_ingredients=5)
                result["top_descriptors"] = form.top_descriptors[:10]
                result["formulation"] = {
                    "cosine_similarity": round(form.cosine_similarity, 4),
                    "molecules": [asdict(m) for m in form.molecules],
                    "ingredients": [asdict(g) for g in form.ingredients],
                    "taste_backbone": form.taste_backbone,
                    "disclaimer": form.disclaimer,
                }
        return result

    async def sample(self, req: "SampleRequest") -> dict[str, Any]:
        t0 = time.perf_counter()
        lib, _ = self.get_layer1()
        if req.flavor_vector is not None:
            vec = UnifiedFlavorVector.from_dict(req.flavor_vector).normalized()
        else:
            vec = lib.mix(
                ingredients=req.ingredients or None,
                molecules=req.molecules or None,
                taste_override=req.taste_override or None,
                texture=req.texture or None,
            )

        async with self._lock:
            if self._model is None:
                await asyncio.to_thread(self._load_sync)
            self._last_used_at = time.monotonic()

            sys_prompt = SYSTEM_PROMPT_QQBOT if req.persona == "qqbot" else SYSTEM_PROMPT_ANALYST
            ctx = (req.context_text or "请你闭眼尝一口这个味道，说说闻起来、尝起来和口感怎么样？").strip()
            user_text = f"{ctx}\n{taste_in_block()}"

            def _run() -> str:
                inputs = self._prepare_inputs(system_prompt=sys_prompt, user_text=user_text, image=None)
                reply, _, _ = self._model.generate_with_taste(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                    taste_in=[vec],
                    max_new_tokens=req.max_new_tokens,
                    temperature=req.temperature,
                    do_sample=req.temperature > 0.0,
                )
                return reply

            reply = await asyncio.to_thread(_run)
            self._last_used_at = time.monotonic()

        return {
            "ok": True,
            "mode": "layer2_qwen",
            "version": self.cfg.version,
            "reply": reply,
            "flavor_vector": vec.to_dict(),
            "top_descriptors": lib.predict_descriptors(vec.aroma, top_k=10),
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }


manager = TasteModelManager()


class ImagineRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=600)
    image_base64: str | None = None
    persona: str = Field(default="analyst", pattern="^(analyst|qqbot)$")
    max_new_tokens: int = Field(default=192, ge=32, le=512)
    temperature: float = Field(default=0.35, ge=0.0, le=1.5)
    include_formulation: bool = False


class SampleRequest(BaseModel):
    flavor_vector: dict[str, Any] | None = None
    ingredients: dict[str, float] | None = None
    molecules: dict[str, float] | None = None
    taste_override: dict[str, float] | None = None
    texture: dict[str, float] | None = None
    context_text: str = ""
    persona: str = Field(default="qqbot", pattern="^(analyst|qqbot)$")
    max_new_tokens: int = Field(default=192, ge=32, le=512)
    temperature: float = Field(default=0.45, ge=0.0, le=1.5)


class ReloadRequest(BaseModel):
    checkpoint_dir: str | None = None
    base_model: str | None = None
    version: str | None = None
    prompt_style: str | None = None
    idle_unload_sec: float | None = None
    warmup: bool = False


def _verify_auth(authorization: str | None = Header(default=None)) -> None:
    if not SERVER_TOKEN:
        return
    if authorization != f"Bearer {SERVER_TOKEN}":
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer token")


async def _idle_watchdog() -> None:
    while True:
        await asyncio.sleep(30)
        try:
            await manager.maybe_unload_idle()
        except Exception as exc:
            logger.warning("Idle watchdog error: %s", exc)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    task = asyncio.create_task(_idle_watchdog())
    try:
        yield
    finally:
        task.cancel()
        await manager.unload()


app = FastAPI(title="LLMTaste Layer-2 Inference Server", version="1.0.0", lifespan=_lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    return manager.status_dict()


@app.post("/v1/taste/imagine", dependencies=[Depends(_verify_auth)])
async def api_imagine(req: ImagineRequest) -> dict[str, Any]:
    try:
        return await manager.imagine(req)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("imagine failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/taste/sample", dependencies=[Depends(_verify_auth)])
async def api_sample(req: SampleRequest) -> dict[str, Any]:
    try:
        return await manager.sample(req)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("sample failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/admin/reload", dependencies=[Depends(_verify_auth)])
async def api_reload(req: ReloadRequest) -> dict[str, Any]:
    try:
        return await manager.reload_config(
            checkpoint_dir=req.checkpoint_dir,
            base_model=req.base_model,
            version=req.version,
            prompt_style=req.prompt_style,
            idle_unload_sec=req.idle_unload_sec,
            warmup=req.warmup,
        )
    except Exception as exc:
        logger.exception("reload failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/admin/unload", dependencies=[Depends(_verify_auth)])
async def api_unload() -> dict[str, Any]:
    unloaded = await manager.unload()
    return {"ok": True, "unloaded": unloaded, **manager.status_dict()}


def main() -> None:
    import uvicorn

    host = os.environ.get("LLMTASTE_HOST", "127.0.0.1")
    port = int(os.environ.get("LLMTASTE_PORT", "18766"))
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
