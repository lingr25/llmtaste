"""Tests for pure-NumPy Layer-1 bundle export and FastAPI Layer-2 server lifecycle/hot-reload."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from llmtaste import server
from llmtaste.export_bundle import export_layer1_bundle


def test_bundle_exists_and_valid(tmp_path: Path) -> None:
    processed = Path(__file__).resolve().parents[1] / "data" / "processed"
    if not (processed / "metadata.json").is_file():
        return
    summary = export_layer1_bundle(processed, tmp_path)
    assert summary["num_molecules"] > 1000
    assert summary["num_ingredients"] >= 400
    assert summary["has_pom_head"] is True
    assert (tmp_path / "arrays.npz").is_file()
    assert (tmp_path / "molecules.json.gz").is_file()
    assert (tmp_path / "ingredients.json.gz").is_file()


def test_server_health_and_hot_reload(tmp_path: Path, monkeypatch) -> None:
    fake_active = tmp_path / "active.json"
    monkeypatch.setattr(server, "ACTIVE_CONFIG_PATH", fake_active)
    client = TestClient(server.app)

    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True
    assert data["model_loaded"] is False

    # Hot-switch config to a simulated v3 checkpoint (warmup=False so no HF download)
    r2 = client.post(
        "/v1/admin/reload",
        json={
            "version": "v3",
            "checkpoint_dir": "checkpoints/qwen35_4b_taste_v3/stage2",
            "prompt_style": "auto",
            "idle_unload_sec": 300,
            "warmup": False,
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["active_version"] == "v3"
    assert d2["prompt_style"] == "v3_think_first"
    assert d2["idle_unload_sec"] == 300.0
    saved = json.loads(fake_active.read_text(encoding="utf-8"))
    assert saved["version"] == "v3"

    r3 = client.post("/v1/admin/unload")
    assert r3.status_code == 200
    assert r3.json()["ok"] is True
