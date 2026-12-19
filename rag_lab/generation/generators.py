"""OpenAI (gpt-6-luna) and local Ollama (HTTP localhost:11434) generators with latency & VRAM tracking."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from typing import Any, Dict, Optional

from rag_lab.secrets import get_openai_key


def query_gpu_vram_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return 0.0


class OpenAIGenerator:
    def __init__(self, model: str = "gpt-6-luna", in_price: float = 0.10, out_price: float = 0.50) -> None:
        from openai import OpenAI  # type: ignore

        key = get_openai_key()
        if not key:
            raise RuntimeError("OpenAI API key not found via rag_lab/secrets.py")
        self.model = model
        self.in_price = in_price
        self.out_price = out_price
        self.client = OpenAI(api_key=key, timeout=60)

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 256) -> Dict[str, Any]:
        t0 = time.perf_counter()
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if not self.model.lower().startswith(("gpt-5", "gpt-6", "o1", "o3", "o4")):
            kwargs["temperature"] = 0.0
            kwargs["max_tokens"] = max_tokens
        else:
            kwargs["max_completion_tokens"] = max(1536, max_tokens)

        try:
            resp = self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            if "max_tokens" in str(exc) and "max_completion_tokens" in kwargs:
                kwargs["max_completion_tokens"] = 3072
                resp = self.client.chat.completions.create(**kwargs)
            else:
                raise
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        text = (resp.choices[0].message.content or "").strip()
        usage = getattr(resp, "usage", None)
        in_t = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_t = int(getattr(usage, "completion_tokens", 0) or 0)
        cost = (in_t / 1_000_000) * self.in_price + (out_t / 1_000_000) * self.out_price
        return {
            "answer": text,
            "latency_ms": elapsed_ms,
            "input_tokens": in_t,
            "output_tokens": out_t,
            "tokens_per_s": round(out_t / (elapsed_ms / 1000.0), 1) if elapsed_ms > 0 and out_t > 0 else 0.0,
            "cost_usd": round(cost, 6),
            "vram_mb": 0.0,
        }


class OllamaGenerator:
    def __init__(self, model: str, base_url: str = "http://127.0.0.1:11434") -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 256) -> Dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": max_tokens, "seed": 42},
        }
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        text = ((data.get("message") or {}).get("content") or "").strip()
        in_t = int(data.get("prompt_eval_count", 0) or 0)
        out_t = int(data.get("eval_count", 0) or 0)
        eval_ns = int(data.get("eval_duration", 0) or 0)
        tps = round(out_t / (eval_ns / 1e9), 1) if eval_ns > 0 and out_t > 0 else 0.0
        return {
            "answer": text,
            "latency_ms": elapsed_ms,
            "input_tokens": in_t,
            "output_tokens": out_t,
            "tokens_per_s": tps,
            "cost_usd": 0.0,
            "vram_mb": query_gpu_vram_mb(),
        }
