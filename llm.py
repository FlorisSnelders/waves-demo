"""The one place that talks to the model provider.

Uses the OpenAI client with an optional base_url, so Azure OpenAI (EU), an OpenAI EU project or a
local Ollama server can be used by changing .env only. Every call is cached on disk (cache/), keyed
by a hash of model + input, so the demo can run without network.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import openai
from openai import OpenAI

import config

_client: OpenAI | None = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        if not config.OPENAI_API_KEY and not config.OPENAI_BASE_URL:
            raise RuntimeError("OPENAI_API_KEY ontbreekt. Zet hem in .env (zie .env.example).")
        _client = OpenAI(
            api_key=config.OPENAI_API_KEY or "local",  # Ollama ignores the key
            base_url=config.OPENAI_BASE_URL,
            timeout=60,
            max_retries=2,
            # Avoid brotli responses: the brotli/httpx2 versions on the demo laptop disagree on its API.
            default_headers={"Accept-Encoding": "gzip, deflate"},
        )
    return _client


def _hash(*parts) -> str:
    raw = json.dumps(parts, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _cache_path(kind: str, key: str, suffix: str) -> Path:
    folder = config.CACHE_DIR / kind
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{key}{suffix}"


def estimate_cost(model: str, input_tokens: int, output_tokens: int = 0) -> float | None:
    for name, (p_in, p_out) in config.PRICES_PER_1M.items():
        if model == name or model.startswith(name + "-"):
            return (input_tokens * p_in + output_tokens * p_out) / 1_000_000
    return None


def chat_json(messages: list[dict], model: str | None = None, temperature: float | None = 0.0,
              use_cache: bool = True) -> tuple[str, dict]:
    """Chat call in JSON mode. Returns (raw JSON text, meta). Parsing/validation is the caller's job."""
    model = model or config.LLM_MODEL
    key = _hash("chat", model, temperature, messages)
    path = _cache_path("llm", key, ".json")
    if use_cache and path.exists():
        rec = json.loads(path.read_text(encoding="utf-8"))
        return rec["content"], {**rec["meta"], "cached": True}

    kwargs = dict(model=model, messages=messages, response_format={"type": "json_object"})
    if temperature is not None:
        kwargs["temperature"] = temperature
    t0 = time.perf_counter()
    try:
        resp = get_client().chat.completions.create(**kwargs)
    except openai.BadRequestError as e:
        # Some newer models only accept the default temperature; retry without it.
        if "temperature" in str(e).lower() and "temperature" in kwargs:
            kwargs.pop("temperature")
            resp = get_client().chat.completions.create(**kwargs)
        else:
            raise
    latency = time.perf_counter() - t0

    content = resp.choices[0].message.content or ""
    usage = resp.usage
    in_tok = getattr(usage, "prompt_tokens", 0) or 0
    out_tok = getattr(usage, "completion_tokens", 0) or 0
    meta = {
        "model": model,
        "latency_s": round(latency, 3),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cost_usd": estimate_cost(model, in_tok, out_tok),
        "cached": False,
    }
    path.write_text(json.dumps({"content": content, "meta": meta}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    return content, meta


def embed(texts: list[str], model: str | None = None, use_cache: bool = True) -> tuple[np.ndarray, dict]:
    """Embeds texts (one cache file per text). Returns (L2-normalised matrix, meta)."""
    model = model or config.EMBED_MODEL
    vectors: list[np.ndarray | None] = [None] * len(texts)
    missing = []
    for i, text in enumerate(texts):
        path = _cache_path("emb", _hash("emb", model, text), ".npy")
        if use_cache and path.exists():
            vectors[i] = np.load(path)
        else:
            missing.append(i)

    meta = {"model": model, "latency_s": 0.0, "input_tokens": 0, "cost_usd": 0.0,
            "cached": not missing, "n_api": len(missing)}
    if missing:
        t0 = time.perf_counter()
        resp = get_client().embeddings.create(model=model, input=[texts[i] for i in missing])
        meta["latency_s"] = round(time.perf_counter() - t0, 3)
        meta["input_tokens"] = getattr(resp.usage, "prompt_tokens", 0) or 0
        meta["cost_usd"] = estimate_cost(model, meta["input_tokens"])
        for i, item in zip(missing, resp.data):
            vec = np.asarray(item.embedding, dtype=np.float32)
            np.save(_cache_path("emb", _hash("emb", model, texts[i]), ".npy"), vec)
            vectors[i] = vec

    mat = np.vstack(vectors)
    mat = mat / np.linalg.norm(mat, axis=1, keepdims=True)
    return mat, meta
