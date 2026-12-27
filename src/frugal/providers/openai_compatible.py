"""Real-model provider for any OpenAI-compatible Chat Completions endpoint.

Works with OpenAI, DeepSeek, DashScope/Qwen, Together, vLLM, Ollama's
OpenAI-compatible server, LM Studio, etc.  Uses only the Python standard
library so the repository has zero mandatory third-party dependencies.

Set ``FRUGAL_API_KEY`` (or pass ``api_key``) and ``FRUGAL_BASE_URL``.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from ..accounting import TokenLedger
from ..types import ModelResponse, Price, Task, TokenUsage
from .base import ModelProfile, ModelProvider
from .simulated import estimate_tokens


class OpenAICompatibleProvider(ModelProvider):
    def __init__(
        self,
        profile: ModelProfile,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 90.0,
        max_retries: int = 3,
        chat_path: str = "/chat/completions",
        min_interval: float = 0.0,
        throttle: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(profile)
        self.base_url = (base_url or os.getenv("FRUGAL_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.getenv("FRUGAL_API_KEY") or ""
        self.timeout = timeout
        self.max_retries = max_retries
        self.chat_path = chat_path
        self.min_interval = min_interval
        self.throttle = throttle
        self._last_request = 0.0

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
        system = meta.get("system", "Answer concisely and end with 'Final Answer: <answer>'.")
        payload = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if meta.get("stop"):
            payload["stop"] = meta["stop"]
        if meta.get("response_format"):
            payload["response_format"] = meta["response_format"]
        if meta.get("logit_bias"):
            payload["logit_bias"] = meta["logit_bias"]
        if meta.get("assistant_prefill"):
            messages = list(payload["messages"])
            messages.append({"role": "assistant", "content": meta["assistant_prefill"]})
            payload["messages"] = messages

        body = self._post(self.chat_path, payload)
        text = ""
        try:
            text = body["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"unexpected chat completion response: {str(body)[:300]}") from exc

        raw_usage = body.get("usage") or {}
        in_tok = int(raw_usage.get("prompt_tokens", estimate_tokens(system + prompt)))
        out_tok = int(raw_usage.get("completion_tokens", estimate_tokens(text)))
        cached = int(raw_usage.get("prompt_tokens_details", {}).get("cached_tokens", 0))
        cached = min(cached, in_tok)

        ledger.add(
            "model_input", in_tok, cached_tokens=cached,
            stage=stage, label=self.model_id, price=self.price, detail="real API",
        )
        ledger.add(
            "model_output", 0, out_tok,
            stage=stage, label=self.model_id, price=self.price, detail="real API",
        )
        # Heuristic confidence from explicit self-report when present.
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
            meta={"raw_usage": raw_usage},
        )

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = self.base_url + path
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            if self.throttle is not None:
                self.throttle()
            elif self.min_interval > 0:
                wait = self.min_interval - (time.time() - self._last_request)
                if wait > 0:
                    time.sleep(wait)
            self._last_request = time.time()
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                # 402 with FREE_LIMIT is used by some anonymous endpoints for
                # rate limiting, not billing; honour Retry-after-Ns when present.
                retryable = exc.code in (402, 429, 500, 502, 503, 504)
                if retryable and attempt + 1 < self.max_retries:
                    import re
                    m = re.search(r"Retry after\s+([0-9.]+)\s*s", body, re.IGNORECASE)
                    wait = max(float(m.group(1)) + 2.0 if m else 0.0, 2.0 * (attempt + 1))
                    time.sleep(min(wait, 90.0))
                    last_error = exc
                    continue
                raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:400]}") from exc
            except Exception as exc:
                last_error = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"request failed after {self.max_retries} attempts: {last_error}")


def default_profile(model_id: str, *, price: Price | None = None, **kwargs: Any) -> ModelProfile:
    return ModelProfile(model_id=model_id, price=price or Price(), **kwargs)
