"""Real DeepSeek provider (OpenAI-compatible streaming chat completions).

Uses only the Python standard library.  Reads ``DEEPSEEK_API_KEY`` (or
``FRUGAL_API_KEY``) from the environment; never stores credentials.

Pricing (CNY per 1M tokens, official DeepSeek docs, checked 2026-12-29):
                     input miss  input hit  output
  deepseek-flash       1.00        0.02      4.00   (off-peak)
  deepseek-v4-pro      4.50        0.15     13.50   (off-peak)
  Peak hours are exactly 2x for all three fields.

We stream requests because non-streaming responses were observed to stall
behind the local HTTPS proxy, while SSE chunks arrive immediately.  The final
chunk carries true ``usage`` including cache hits and reasoning tokens.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator

from ..accounting import TokenLedger
from ..eval.runner import normalize_answer
from ..methods.base import Method
from ..types import ModelResponse, Price, Task, TokenUsage

DEFAULT_SYSTEM = (
    "Answer the question with ONLY the bare final answer wrapped in "
    "<answer>...</answer> tags. No explanation, no units, no extra words "
    "inside the tags."
)
from .base import ModelProfile, ModelProvider
from .simulated import estimate_tokens

DEEPSEEK_PRICES_CNY: dict[str, dict[str, tuple[float, float, float]]] = {
    # model -> tier -> (input_miss, input_hit, output)
    "deepseek-flash": {
        "offpeak": (1.00, 0.02, 4.00),
        "peak": (2.00, 0.04, 8.00),
    },
    "deepseek-v4-pro": {
        "offpeak": (4.50, 0.15, 13.50),
        "peak": (9.00, 0.30, 27.00),
    },
}


def deepseek_profile(
    model_id: str,
    *,
    peak: bool = True,
    effort: str = "low",
    thinking: bool = True,
) -> ModelProfile:
    miss, hit, out = DEEPSEEK_PRICES_CNY[model_id]["peak" if peak else "offpeak"]
    label = f"{model_id}:{effort if thinking else 'none'}"
    return ModelProfile(
        model_id=label,
        price=Price(input_per_m=miss, cached_input_per_m=hit, output_per_m=out),
        input_tokens_base=0,
        output_tokens_base=0,
        verbosity=1.0,
        confidence_noise=0.0,
    )


def _stream_chunks(payload: dict[str, Any], *, api_key: str, base_url: str,
                   timeout: float, max_retries: int = 3) -> Iterator[dict[str, Any]]:
    url = base_url.rstrip("/") + "/chat/completions"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url, data=data, method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data: "):
                        continue
                    body = line[6:].strip()
                    if body == "[DONE]":
                        return
                    yield json.loads(body)
                return
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                m = re.search(r"Retry after\s+([0-9.]+)\s*s", detail, re.IGNORECASE)
                wait = max(float(m.group(1)) + 1.0 if m else 0.0, 2.0 * (attempt + 1))
                time.sleep(min(wait, 90.0))
                continue
            raise RuntimeError(f"DeepSeek HTTP {exc.code}: {detail[:400]}") from exc
        except Exception as exc:
            if attempt + 1 < max_retries:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise RuntimeError(f"DeepSeek request failed: {exc}") from exc
    raise RuntimeError("DeepSeek request exhausted retries")


class DeepSeekProvider(ModelProvider):
    """DeepSeek flash / v4-pro with true streaming usage accounting."""

    def __init__(
        self,
        profile: ModelProfile,
        *,
        effort: str = "low",
        thinking: bool = True,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 240.0,
        max_tokens: int = 1024,
        cache_path: str | Path | None = None,
        cache_by_attempt: bool = False,
    ) -> None:
        super().__init__(profile)
        self.model_name = profile.model_id.split(":")[0]
        self.effort = effort
        self.thinking = thinking
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY") or os.getenv("FRUGAL_API_KEY") or ""
        self.base_url = base_url or os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache_by_attempt = cache_by_attempt
        self.cache: dict[str, dict[str, Any]] = {}
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    self.cache[row["key"]] = row
                except (ValueError, KeyError):
                    continue
            # Migrate pre-temperature cache entries (produced with the API
            # default temperature=0 in non-thinking mode, attempt=0).
            if self.cache_by_attempt:
                migrated = {}
                for rec in list(self.cache.values()):
                    p = dict(rec["payload"])
                    if p.get("thinking", {}).get("type") == "disabled" and "temperature" not in p:
                        p["temperature"] = 0.0
                        k = hashlib.sha256(json.dumps(
                            {"payload": p, "attempt": 0}, sort_keys=True, ensure_ascii=False
                        ).encode()).hexdigest()
                        migrated[k] = {**rec, "payload": p}
                self.cache.update(migrated)
        self.calls = 0
        self.cache_hits = 0
        self.last_usage: dict[str, Any] = {}
        self.last_latency: float = 0.0
        self.last_finish_reason: str | None = None
        if not self.api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is required for DeepSeekProvider")

    @staticmethod
    def extract(text: str) -> str:
        """Public, model-agnostic answer extraction from a response."""
        m = re.search(r"<answer>(.*?)</answer>", text, re.IGNORECASE | re.DOTALL)
        if m:
            return m.group(1).strip()
        return Method.final_line(text)

    @staticmethod
    def real_normalize(text: str) -> str:
        """Symmetric canonicalisation for real API outputs (no gold access)."""
        s = text.strip().lower()
        s = re.sub(r"^final answer:\s*", "", s)
        m = re.search(r"<answer>(.*?)</answer>", s, re.DOTALL)
        if m:
            s = m.group(1).strip()
        s = s.split(",")[0].strip()
        s = re.sub(r"^\s*[-+]?\d+(?:\.\d+)?\s*(?:years?|pages?|people|items|km|miles?|percent|%)?\b",
                   lambda mm: re.match(r"^\s*[-+]?\d+(?:\.\d+)?", mm.group(0)).group(0), s)
        s = re.sub(r"[。.,;；:：\"'\[\]\s]+", "", s)
        return s

    def generate(
        self,
        prompt: str,
        ledger: TokenLedger,
        *,
        task: Task | None = None,
        stage: str = "model",
        max_tokens: int = 512,
        temperature: float = 0.0,
        meta: dict[str, Any] | None = None,
    ) -> ModelResponse:
        meta = meta or {}
        system = meta.get("system", DEFAULT_SYSTEM)
        thinking = bool(meta.get("thinking", self.thinking))
        effort = str(meta.get("reasoning_effort", self.effort))
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": int(min(max_tokens, self.max_tokens)),
            "stream": True,
            "stream_options": {"include_usage": True},
            "thinking": {"type": "enabled" if thinking else "disabled"},
        }
        if thinking:
            payload["reasoning_effort"] = effort
        else:
            # Thinking mode ignores temperature; non-thinking mode honours it.
            payload["temperature"] = float(meta.get("temperature", 0.0))
        if meta.get("response_format"):
            payload["response_format"] = meta["response_format"]
        if meta.get("assistant_prefill"):
            payload["messages"].append({"role": "assistant", "content": meta["assistant_prefill"]})

        key_material = {"payload": payload}
        if self.cache_by_attempt:
            key_material["attempt"] = meta.get("attempt", 0)
        key = hashlib.sha256(
            json.dumps(key_material, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        hit = None if meta.get("no_cache") else self.cache.get(key)
        if hit is not None:
            text = hit["text"]
            reasoning = hit.get("reasoning", "")
            usage = hit["usage"]
            self.last_latency = 0.0
            self.last_finish_reason = hit.get("finish_reason")
            self.cache_hits += 1
        else:
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            usage = {}
            finish_reason = None
            t0 = time.time()
            for chunk in _stream_chunks(payload, api_key=self.api_key, base_url=self.base_url,
                                        timeout=self.timeout):
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                if choices[0].get("finish_reason"):
                    finish_reason = choices[0]["finish_reason"]
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    content_parts.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
            self.last_latency = time.time() - t0
            text = "".join(content_parts)
            reasoning = "".join(reasoning_parts)
            rec = {"key": key, "payload": payload, "text": text,
                   "reasoning": reasoning[:400], "usage": usage,
                   "finish_reason": finish_reason,
                   "latency_s": round(self.last_latency, 3)}
            self.last_finish_reason = finish_reason
            self.cache[key] = rec
            if self.cache_path is not None and not meta.get("no_cache"):
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with self.cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.calls += 1
        in_tok = int(usage.get("prompt_tokens", estimate_tokens(system + prompt)))
        out_tok = int(usage.get("completion_tokens", estimate_tokens(text + reasoning)))
        cached = int(usage.get("prompt_cache_hit_tokens") or
                     (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        cached = min(cached, in_tok)
        self.last_usage = {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cached_tokens": cached,
            "reasoning_tokens": int(
                (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
            ),
            "latency_s": round(self.last_latency, 3),
            "cache_hit": hit is not None,
        }
        ledger.add("model_input", in_tok, cached_tokens=cached,
                   stage=stage, label=self.model_id, price=self.price, detail="deepseek-real")
        ledger.add("model_output", 0, out_tok,
                   stage=stage, label=self.model_id, price=self.price, detail="deepseek-real")

        conf = 0.5
        for marker in ("confidence:", "confidence ="):
            if marker in text.lower():
                tail = text.lower().split(marker, 1)[1].split()[0].rstrip(".,%;")
                try:
                    conf = max(0.01, min(0.99, float(tail)))
                except ValueError:
                    pass
                break
        return ModelResponse(
            text=text,
            usage=TokenUsage(input_tokens=in_tok, output_tokens=out_tok, cached_tokens=cached),
            confidence=conf,
            model_id=self.model_id,
            meta={"raw_usage": usage, "reasoning_chars": len(reasoning),
                  "latency_s": self.last_latency},
        )

    def verify(
        self,
        candidate: str,
        task: Task | None,
        ledger: TokenLedger,
        *,
        meta: dict[str, Any] | None = None,
    ) -> tuple[bool, float]:
        """Selective short judge on a public prompt + candidate answer.

        ``task`` is deliberately ignored: only ``meta["public_prompt"]`` and
        ``meta["candidate"]`` (already presentation-normalised when requested)
        enter the judge message, preserving the information boundary.
        """
        meta = meta or {}
        public_prompt = str(meta.get("public_prompt", ""))
        bare = bool(meta.get("judge_bare_answer", False))
        shown = normalize_answer(candidate) if bare else candidate
        judge_sys = (
            "You are a strict verifier. Judge whether the candidate answer is "
            "correct for the question. Reply with ONLY one JSON object: "
            '{"verdict":"YES"} or {"verdict":"NO"}. '
            "Say YES only when you are certain the candidate is correct; "
            "otherwise say NO. Do not solve the question in prose."
        )
        user = (
            f"Question:\n{public_prompt}\n\n"
            f"Candidate answer:\n{shown}\n\n"
            "Is the candidate answer correct? Return only the JSON verdict."
        )
        jm = {k: v for k, v in meta.items() if k in ("thinking", "reasoning_effort")}
        jm["system"] = judge_sys
        jm.setdefault("thinking", False)
        jm.setdefault("reasoning_effort", "low")
        resp = self.generate(user, ledger, stage="judge", max_tokens=32, meta=jm)
        m = re.search(r'\{\s*"verdict"\s*:\s*"(YES|NO)"\s*\}', resp.text, re.IGNORECASE)
        if m:
            return m.group(1).upper() == "YES", 0.0
        # Protocol non-compliance is treated as rejection (conservative).
        return False, 0.0
