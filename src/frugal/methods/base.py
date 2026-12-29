"""Method interface and the strict information boundary.

No method may read ground truth, latent capability requirements, or difficulty.
``MethodContext.task`` is a ``PublicTask`` containing only ``id`` and ``prompt``.
The runner keeps the full ``Task`` in ``MethodContext.env.latent_task``, which is
used *only* by the mechanistic environment (``SimulatedProvider``) to generate
outcomes, never by a solving method.  See ``tests/test_no_oracle_leakage.py``.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..accounting import TokenLedger
from ..providers.base import ModelProvider
from ..providers.simulated import SimulatedProvider
from ..resources import BM25Retriever, EvidenceCompressor, PlanCache, SkillSelector, ToolRegistry
from ..types import Task, TokenUsage


@dataclass(frozen=True)
class PublicTask:
    """The only task information legally available to a solving method."""

    id: str
    prompt: str


@dataclass
class Environment:
    """Hidden generative state; ONLY providers/environment may consult it."""

    latent_task: Task | None = None
    relevant_docs: set[str] = field(default_factory=set)
    seed: int = 20261225
    spent_tokens: int = 0
    solved_tasks: int = 0


@dataclass
class MethodContext:
    weak: ModelProvider
    strong: ModelProvider | None
    task: PublicTask
    ledger: TokenLedger
    retriever: BM25Retriever
    skill_selector: SkillSelector
    tools: ToolRegistry
    cache: PlanCache
    env: Environment = field(default_factory=Environment)
    params: dict[str, Any] = field(default_factory=dict)
    last_retrieved: list[str] = field(default_factory=list)
    compressor: EvidenceCompressor | None = None
    distillate_bank: Any = None
    verifier_bank: Any = None

    def call_model(
        self,
        provider: ModelProvider,
        prompt: str,
        *,
        stage: str = "model",
        max_tokens: int = 512,
        temperature: float = 0.0,
        boost: dict[str, float] | None = None,
        thinking_tokens: int = 0,
        cached_prefix_tokens: int = 0,
        attempt: int = 0,
        system: str | None = None,
        meta: dict[str, Any] | None = None,
    ):
        """Invoke a provider; inject latent task ONLY into the simulator."""
        m = dict(meta or {})
        if boost:
            eff_boost = dict(boost)
            # Environment-side retrieval quality: the method never sees
            # relevant_docs, but the information actually delivered by
            # retrieval determines how much capability it can confer.
            if self.env.relevant_docs and (
                "knowledge" in eff_boost or "multi_hop" in eff_boost
            ):
                recall = len(set(self.last_retrieved) & self.env.relevant_docs) / max(
                    1, len(self.env.relevant_docs)
                )
                for cap in ("knowledge", "multi_hop"):
                    if cap in eff_boost:
                        eff_boost[cap] *= 0.20 + 0.80 * recall
                m["retrieval_recall"] = recall
            m["boost"] = eff_boost
        if thinking_tokens:
            m["thinking_tokens"] = thinking_tokens
        if cached_prefix_tokens:
            m["cached_prefix_tokens"] = cached_prefix_tokens
        m["attempt"] = attempt
        if system:
            m["system"] = system
        latent = self.env.latent_task if isinstance(provider, SimulatedProvider) else None
        return provider.generate(
            prompt,
            self.ledger,
            task=latent,
            stage=stage,
            max_tokens=max_tokens,
            temperature=temperature,
            meta=m,
        )

    def call_verifier(
        self,
        provider: ModelProvider,
        candidate: str,
        *,
        oracle: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> tuple[bool, float]:
        """Verify a candidate; latent task is visible only to the simulator."""
        m = dict(meta or {})
        m["oracle"] = oracle
        latent = self.env.latent_task if isinstance(provider, SimulatedProvider) else None
        # SimulatedProvider.verify receives the latent task only for its own
        # environment model; real providers ignore it and must implement verify.
        return provider.verify(candidate, latent, self.ledger, meta=m)  # type: ignore[arg-type]


class Method(ABC):
    name: str = "abstract"

    @abstractmethod
    def solve(self, ctx: MethodContext) -> str:
        """Return the final answer string; all costs must be in ``ctx.ledger``."""

    @staticmethod
    def final_line(text: str) -> str:
        cleaned = text.strip()
        # Real API models may wrap the bare answer in an explicit tag contract.
        m = re.search(r"<answer>(.*?)</answer>", cleaned, re.IGNORECASE | re.DOTALL)
        if m:
            cleaned = m.group(1).strip()
        # Strip optional "[reasoning steps: N] " scratchpad prefix.
        if cleaned.startswith("[") and "]" in cleaned:
            cleaned = cleaned.split("]", 1)[1].strip()
        for marker in ("Final Answer:", "最终答案：", "答案："):
            if marker in cleaned:
                return cleaned.split(marker)[-1].strip().splitlines()[0].strip()
        return cleaned.splitlines()[-1].strip() if cleaned else ""


def budget_left(ctx: MethodContext, limit: int | None) -> int | None:
    if limit is None:
        return None
    return max(0, limit - ctx.ledger.strict_tokens)


def within_mean_budget(ctx: MethodContext, extra: int, target_mean: float) -> bool:
    """Budget-governor check for a *mean* (batch-level) token budget."""
    n = ctx.env.solved_tasks + 1
    projected = (ctx.env.spent_tokens + ctx.ledger.strict_tokens + extra) / n
    return projected <= target_mean


def add_overhead(ctx: MethodContext, category: str, tokens: int, label: str, detail: str = "") -> None:
    if tokens > 0:
        ctx.ledger.add(category, tokens, 0, stage=category, label=label, detail=detail)
