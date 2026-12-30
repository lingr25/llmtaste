#!/usr/bin/env python3
"""Switch active LLMTaste checkpoint (e.g., v2 -> v3) and optionally hot-reload the running server."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ACTIVE_PATH = REPO_ROOT / "checkpoints" / "active.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Switch active LLMTaste checkpoint for Layer-2 server.")
    parser.add_argument("checkpoint_dir", help="Path to checkpoint dir (e.g. checkpoints/qwen35_4b_taste_v3/stage2)")
    parser.add_argument("--version", default="", help="Human-readable version tag (e.g. v3)")
    parser.add_argument("--base-model", default="", help="Optional HuggingFace base model override (e.g. Qwen/Qwen3.5-9B)")
    parser.add_argument("--prompt-style", default="auto", choices=["auto", "v2", "v3_think_first"])
    parser.add_argument("--server-url", default=os.environ.get("LLMTASTE_SERVER_URL", "http://127.0.0.1:18766"))
    parser.add_argument("--warmup", action="store_true", help="Immediately load the new checkpoint into memory")
    args = parser.parse_args()

    ckpt = Path(args.checkpoint_dir)
    if not ckpt.is_absolute():
        ckpt = (REPO_ROOT / ckpt).resolve()
    if (ckpt / "stage2" / "taste_config.json").is_file():
        ckpt = ckpt / "stage2"
    if not (ckpt / "taste_config.json").is_file():
        raise SystemExit(f"Error: taste_config.json not found under {ckpt}")

    rel = str(ckpt.relative_to(REPO_ROOT)) if ckpt.is_relative_to(REPO_ROOT) else str(ckpt)
    version = args.version or ckpt.parent.name
    payload: dict = {
        "version": version,
        "checkpoint_dir": rel,
        "prompt_style": args.prompt_style,
        "warmup": args.warmup,
    }
    if args.base_model:
        payload["base_model"] = args.base_model

    # Try live hot-reload first; fall back to writing checkpoints/active.json directly.
    try:
        headers = {"Content-Type": "application/json"}
        tok = os.environ.get("LLMTASTE_TOKEN", "").strip()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        req = urllib.request.Request(
            f"{args.server_url.rstrip('/')}/v1/admin/reload",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            print("Hot-reloaded running server:")
            print(resp.read().decode("utf-8"))
            return
    except Exception as exc:
        print(f"Server not reachable ({exc}); updating {ACTIVE_PATH} directly.")

    existing = json.loads(ACTIVE_PATH.read_text(encoding="utf-8")) if ACTIVE_PATH.is_file() else {}
    existing.update({k: v for k, v in payload.items() if k != "warmup"})
    existing.setdefault("base_model", "Qwen/Qwen3.5-4B")
    existing.setdefault("idle_unload_sec", 600.0)
    ACTIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    ACTIVE_PATH.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Updated {ACTIVE_PATH}:")
    print(json.dumps(existing, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
