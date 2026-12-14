"""Thin wrapper around the Claude API with a persistent response cache.

Design choices:
* Every LLM feature has a deterministic fallback, so the app and the tests run with no
  API key and the deployed demo never breaks if the API is slow or out of credit.
* Responses are cached on disk by a hash of the request. Precomputing once
  (scripts/build_demo.py) means reviewers see real LLM output without waiting.
* The LLM never controls the drone directly: it reads, reasons and recommends. A
  deterministic policy with safety interlocks issues the commands.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

MODEL = os.getenv("VIGIL_MODEL", "claude-opus-5-5")
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE_PATH = DATA_DIR / "llm_cache.json"
# Server-side fallback when a request is declined by a safety classifier.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

T = TypeVar("T", bound=BaseModel)
_lock = threading.Lock()
_cache: dict | None = None
_client = None


def api_key() -> str | None:
    key = os.getenv("ANTHROPIC_API_KEY")
    if key:
        return key
    try:  # Streamlit Community Cloud secrets
        import streamlit as st

        return st.secrets.get("ANTHROPIC_API_KEY")  # type: ignore[no-any-return]
    except Exception:
        return None


def enabled() -> bool:
    return os.getenv("VIGIL_DISABLE_LLM") != "1" and bool(api_key())


def client():
    global _client
    if _client is None:
        import anthropic

        _client = anthropic.Anthropic(api_key=api_key(), timeout=90.0, max_retries=2)
    return _client


def _load_cache() -> dict:
    global _cache
    if _cache is None:
        _cache = json.loads(CACHE_PATH.read_text("utf-8")) if CACHE_PATH.exists() else {}
    return _cache


def _save_cache() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    CACHE_PATH.write_text(json.dumps(_load_cache(), indent=1, sort_keys=True), "utf-8")


def cache_key(*parts: str) -> str:
    h = hashlib.sha256()
    for p in (MODEL, *parts):
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:24]


def cached(key: str) -> dict | None:
    with _lock:
        return _load_cache().get(key)


def store(key: str, value: dict) -> None:
    with _lock:
        _load_cache()[key] = value
        _save_cache()


def structured(system: str, prompt: str, schema: type[T], *, effort: str = "medium",
               max_tokens: int = 8000, images: list[dict] | None = None,
               use_cache: bool = True) -> T | None:
    """One Claude call that must return an instance of `schema`. None if unavailable."""
    key = cache_key("structured", schema.__name__, system, prompt, json.dumps(images or [])[:2000])
    if use_cache and (hit := cached(key)) is not None:
        return schema.model_validate(hit)
    if not enabled():
        return None
    content: list[dict] = [*(images or []), {"type": "text", "text": prompt}]
    try:
        resp = client().beta.messages.parse(
            model=MODEL,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
            output_format=schema,
            output_config={"effort": effort},
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
    except Exception as e:  # network, auth, rate limit: the caller falls back
        print(f"[vigil.llm] structured call failed: {type(e).__name__}: {e}")
        return None
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        return None
    out = resp.parsed_output
    if use_cache:
        store(key, out.model_dump(mode="json"))
    return out
