"""FastAPI HTTP server exposing LLMTaste (Qwen3.5-2B v3) for QQ bots."""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from llmtaste.data.builder import SYSTEM_PROMPT_QQBOT
from llmtaste.serve.engine import (
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_MODEL_ID,
    DEFAULT_PROCESSED_DIR,
    PRESET_NAMES,
    TasteBotEngine,
)


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User message from QQ bot.")
    system_prompt: str = Field(default=SYSTEM_PROMPT_QQBOT)
    history: list[ChatMessage] = Field(default_factory=list)
    image_base64: str | None = Field(default=None, description="Optional base64-encoded image (food/drink photo).")
    taste_preset: str | None = Field(default=None, description=f"Optional preset to inject: {PRESET_NAMES}")
    taste_vector: dict[str, Any] | None = Field(default=None, description="Optional raw 270D UnifiedFlavorVector dict.")
    max_new_tokens: int = Field(default=160, ge=16, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=1.5)
    do_sample: bool = Field(default=False)
    formulate: bool = Field(default=True, description="Run GRAS inverse formulation on emitted <|taste_out|>.")
    render_card: bool = Field(default=True, description="Render base64 PNG flavor radar card.")
    card_title: str = Field(default="LLMTaste Flavor Card")


class TasteMixRequest(BaseModel):
    prompt: str = Field(
        default="快尝一口我刚给你特调的饮品，说说你实际尝到的香气、酸甜苦咸辣和冷热口感！",
        min_length=1,
    )
    preset: str | None = None
    ingredients: dict[str, float] | None = None
    molecules: dict[str, float] | None = None
    taste_override: dict[str, float] | None = None
    texture: dict[str, float] | None = None
    system_prompt: str = Field(default=SYSTEM_PROMPT_QQBOT)
    max_new_tokens: int = Field(default=160, ge=16, le=512)
    do_sample: bool = Field(default=False)
    render_card: bool = Field(default=True)
    card_title: str = Field(default="Custom Taste Mix")


class FormulateRequest(BaseModel):
    preset: str | None = None
    vector: dict[str, Any] | None = None
    ingredients: dict[str, float] | None = None
    molecules: dict[str, float] | None = None
    taste_override: dict[str, float] | None = None
    texture: dict[str, float] | None = None
    top_k_molecules: int = Field(default=5, ge=1, le=12)
    top_k_ingredients: int = Field(default=4, ge=1, le=10)
    gras_only: bool = Field(default=True)
    render_card: bool = Field(default=True)
    card_title: str = Field(default="LLMTaste Chemical Formula")


def create_app(
    engine: TasteBotEngine | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR,
    processed_dir: str = DEFAULT_PROCESSED_DIR,
    device: str = "auto",
) -> FastAPI:
    state: dict[str, Any] = {"engine": engine}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["engine"] is None:
            state["engine"] = TasteBotEngine(
                model_id=model_id,
                checkpoint_dir=checkpoint_dir,
                processed_dir=processed_dir,
                device=device,
            )
        yield

    app = FastAPI(
        title="LLMTaste QQ-Bot Flavor Service",
        version="0.3.0",
        description="Bidirectional chemical-flavor & multimodal taste API powered by Qwen3.5-2B v3.",
        lifespan=lifespan,
    )

    def _get_engine() -> TasteBotEngine:
        eng = state.get("engine")
        if eng is None:
            raise HTTPException(status_code=503, detail="TasteBotEngine is still loading.")
        return eng

    @app.get("/health")
    def health() -> dict[str, Any]:
        eng = _get_engine()
        return {
            "status": "ok",
            "model_id": eng.model_id,
            "checkpoint_dir": str(eng.checkpoint_dir),
            "device": str(eng.device),
            "load_seconds": eng.load_seconds,
            "presets": list(PRESET_NAMES),
        }

    @app.get("/v1/presets")
    def list_presets() -> dict[str, Any]:
        return {"presets": list(PRESET_NAMES)}

    @app.post("/v1/chat")
    def chat(req: ChatRequest) -> dict[str, Any]:
        eng = _get_engine()
        taste_in = None
        if req.taste_vector is not None or req.taste_preset is not None:
            try:
                taste_in = eng.resolve_flavor(preset=req.taste_preset, vector_dict=req.taste_vector)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
        return eng.chat(
            message=req.message,
            system_prompt=req.system_prompt,
            history=[m.model_dump() for m in req.history],
            image_base64=req.image_base64,
            taste_in=taste_in,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            do_sample=req.do_sample,
            formulate=req.formulate,
            render_card=req.render_card,
            card_title=req.card_title,
        )

    @app.post("/v1/taste_mix")
    def taste_mix(req: TasteMixRequest) -> dict[str, Any]:
        eng = _get_engine()
        try:
            flavor = eng.resolve_flavor(
                preset=req.preset,
                ingredients=req.ingredients,
                molecules=req.molecules,
                taste_override=req.taste_override,
                texture=req.texture,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        chat_res = eng.chat(
            message=req.prompt,
            system_prompt=req.system_prompt,
            taste_in=flavor,
            max_new_tokens=req.max_new_tokens,
            do_sample=req.do_sample,
            formulate=False,
            render_card=False,
        )
        formula_res = eng.formulate_flavor(flavor, title=req.card_title, render_card=req.render_card)
        return {
            "reply": chat_res["reply"],
            "clean_reply": chat_res["clean_reply"],
            "latency_s": chat_res["latency_s"],
            "injected_flavor": formula_res,
        }

    @app.post("/v1/formulate")
    def formulate(req: FormulateRequest) -> dict[str, Any]:
        eng = _get_engine()
        try:
            flavor = eng.resolve_flavor(
                preset=req.preset,
                vector_dict=req.vector,
                ingredients=req.ingredients,
                molecules=req.molecules,
                taste_override=req.taste_override,
                texture=req.texture,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return eng.formulate_flavor(
            flavor,
            title=req.card_title,
            top_k_molecules=req.top_k_molecules,
            top_k_ingredients=req.top_k_ingredients,
            gras_only=req.gras_only,
            render_card=req.render_card,
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LLMTaste FastAPI server for QQ bots.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--checkpoint-dir", type=str, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--processed-dir", type=str, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    import uvicorn

    app = create_app(
        model_id=args.model_id,
        checkpoint_dir=args.checkpoint_dir,
        processed_dir=args.processed_dir,
        device=args.device,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
