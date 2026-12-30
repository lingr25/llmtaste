"""Offline FastAPI smoke tests for LLMTaste QQ-bot service."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from llmtaste.schema import AROMA_DIM, UnifiedFlavorVector, l2_normalize, make_taste_array, make_texture_array
from llmtaste.serve.app import create_app
from llmtaste.serve.engine import _clean_qq_reply


class _MockEngine:
    model_id = "Qwen/Qwen3.5-2B-mock"
    checkpoint_dir = Path("checkpoints/mock")
    device = "cpu"
    load_seconds = 0.01

    def _dummy_vec(self) -> UnifiedFlavorVector:
        return UnifiedFlavorVector(
            aroma=l2_normalize(np.ones(AROMA_DIM, dtype=np.float32)),
            taste=make_taste_array({"sweet": 0.72, "sour": 0.28}),
            texture=make_texture_array({"temperature": 0.12, "chewiness": 0.80}),
            has_aroma=True,
            has_taste=True,
            has_texture=True,
        )

    def resolve_flavor(self, preset=None, vector_dict=None, ingredients=None, molecules=None, **_kwargs):
        if preset == "unknown":
            raise ValueError("Unknown preset 'unknown'")
        if vector_dict is not None:
            return UnifiedFlavorVector.from_dict(vector_dict).normalized()
        return self._dummy_vec()

    def formulate_flavor(self, flavor: UnifiedFlavorVector, title: str = "Card", render_card: bool = True, **_kwargs):
        out: dict[str, Any] = {
            "vector": flavor.normalized().to_dict(),
            "taste": flavor.taste_dict(),
            "texture": flavor.texture_dict(),
            "top_aroma_notes": [("fruity", 0.75), ("sweet", 0.40)],
            "gras_molecules": [{"name": "furaneol", "weight_pct": 60.0, "smiles": "CC1OC(C)=C(O)C1=O", "is_gras": True}],
            "natural_ingredients": [{"name": "strawberry", "weight_pct": 100.0}],
            "aroma_cosine_fit": 0.96,
        }
        if render_card:
            out["card_base64"] = base64.b64encode(b"\x89PNG\r\n\x1a\nMOCK").decode("ascii")
        return out

    def chat(self, message: str, taste_in=None, formulate: bool = True, render_card: bool = True, **_kwargs):
        if taste_in is not None:
            raw = "尝出来了，冰凉酸甜带 Q 弹嚼劲！"
            return {"reply": raw, "clean_reply": _clean_qq_reply(raw), "num_emitted": 0, "emitted_tastes": [], "latency_s": 0.1}
        raw = "好想喝草莓啵啵，综合风味就是 <|taste_out|>！"
        vec = self._dummy_vec()
        emitted = [self.formulate_flavor(vec, render_card=render_card)] if formulate else []
        return {
            "reply": raw,
            "clean_reply": _clean_qq_reply(raw),
            "num_emitted": 1,
            "emitted_tastes": emitted,
            "latency_s": 0.1,
        }


def test_serve_endpoints_and_clean_reply() -> None:
    cleaned = _clean_qq_reply("好想喝草莓啵啵，综合风味就是 <|taste_out|>！")
    assert cleaned == "好想喝草莓啵啵！"
    assert "<|taste_out|>" not in cleaned
    app = create_app(engine=_MockEngine())  # type: ignore[arg-type]
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    c = client.post("/v1/chat", json={"message": "想喝草莓啵啵吗？"})
    assert c.status_code == 200
    body = c.json()
    assert body["num_emitted"] == 1
    assert "<|taste_out|>" not in body["clean_reply"]
    assert body["emitted_tastes"][0]["card_base64"]

    m = client.post("/v1/taste_mix", json={"preset": "classic"})
    assert m.status_code == 200
    assert "injected_flavor" in m.json()

    f = client.post("/v1/formulate", json={"preset": "classic"})
    assert f.status_code == 200
    assert f.json()["gras_molecules"][0]["is_gras"] is True

    bad = client.post("/v1/chat", json={"message": "hi", "taste_preset": "unknown"})
    assert bad.status_code == 400
