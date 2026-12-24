"""Strict, once-only, full-system token accounting.

The most common error in "small model beats big model" claims is
under-counting (omitting router / verification calls).  The second most common
error is *double-counting*: charging retrieved passages both as "retrieval
tokens" and again as part of the model prompt.  ``TokenLedger`` avoids both:

  Counted events (actual tokens processed by a model call):
      model_input, model_output, verification, router
  Attribution-only entries (information injected into a later prompt, or CPU
  work; NOT added again to ``strict_tokens``):
      retrieval, skill, tool, cache, scratchpad

``strict_tokens`` is therefore the exact number of tokens a billing API would
see for the entire scaffolded system, including extra verification / router
calls.  ``attributed_tokens`` tells the researcher *where* the input tokens
came from, without inflating the total.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from .types import Price, TokenUsage, TraceEvent


COUNTED_CATEGORIES = ("model_input", "model_output", "verification", "router")
ATTRIBUTION_CATEGORIES = ("retrieval", "skill", "tool", "cache", "scratchpad")
CATEGORIES = COUNTED_CATEGORIES + ATTRIBUTION_CATEGORIES


@dataclass
class LedgerEntry:
    category: str
    stage: str
    label: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    detail: str = ""
    price: Price | None = None

    @property
    def counted(self) -> bool:
        return self.category in COUNTED_CATEGORIES


@dataclass
class TokenLedger:
    """Mutable per-task token ledger. Never silently drops or double-counts."""

    price: Price = field(default_factory=Price)
    output_weight: float = 1.0
    entries: list[LedgerEntry] = field(default_factory=list)
    by_category: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    events: list[TraceEvent] = field(default_factory=list)

    def add(
        self,
        category: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        *,
        stage: str = "",
        label: str = "",
        detail: str = "",
        cached_tokens: int = 0,
        price: Price | None = None,
    ) -> None:
        if category not in CATEGORIES:
            raise ValueError(f"unknown accounting category: {category}")
        inp = max(0, int(input_tokens))
        out = max(0, int(output_tokens))
        cached = min(inp, max(0, int(cached_tokens)))
        self.entries.append(
            LedgerEntry(category, stage, label, inp, out, cached, detail, price)
        )
        self.by_category[category] += inp + out
        if category in COUNTED_CATEGORIES:
            self.events.append(
                TraceEvent(
                    stage=stage or category,
                    label=label or category,
                    tokens=inp + out,
                    detail=detail,
                )
            )

    @property
    def strict_tokens(self) -> int:
        """Exact total tokens processed by model calls (primary constraint)."""
        return sum(
            e.input_tokens + e.output_tokens
            for e in self.entries
            if e.counted
        )

    @property
    def weighted_tokens(self) -> int:
        return sum(
            e.input_tokens + int(round(self.output_weight * e.output_tokens))
            for e in self.entries
            if e.counted
        )

    @property
    def model_tokens(self) -> int:
        return sum(
            e.input_tokens + e.output_tokens
            for e in self.entries
            if e.category in ("model_input", "model_output")
        )

    @property
    def control_tokens(self) -> int:
        """Extra model calls: router + verification."""
        return sum(
            e.input_tokens + e.output_tokens
            for e in self.entries
            if e.category in ("router", "verification")
        )

    @property
    def attributed_tokens(self) -> int:
        """Information injected into prompts (already inside model_input)."""
        return sum(
            e.input_tokens + e.output_tokens
            for e in self.entries
            if e.category in ATTRIBUTION_CATEGORIES
        )

    @property
    def overhead_tokens(self) -> int:
        return self.control_tokens + self.attributed_tokens

    @property
    def cached_tokens(self) -> int:
        return sum(e.cached_tokens for e in self.entries)

    @property
    def cost_usd(self) -> float:
        """Price-weighted USD, counting only real model-token events."""
        return sum(
            (e.price or self.price).usd(e.input_tokens, e.output_tokens, e.cached_tokens)
            for e in self.entries
            if e.counted
        )

    @property
    def usage(self) -> TokenUsage:
        u = TokenUsage()
        for e in self.entries:
            if e.category in COUNTED_CATEGORIES:
                u.input_tokens += e.input_tokens
                u.output_tokens += e.output_tokens
                u.cached_tokens += e.cached_tokens
                if e.category == "router":
                    u.router_tokens += e.input_tokens + e.output_tokens
            elif e.category == "tool":
                u.tool_tokens += e.input_tokens + e.output_tokens
            elif e.category == "retrieval":
                u.retrieved_tokens += e.input_tokens + e.output_tokens
            elif e.category in ("skill", "cache"):
                u.skill_tokens += e.input_tokens + e.output_tokens
        return u

    def snapshot(self) -> dict[str, Any]:
        return {
            "strict_tokens": self.strict_tokens,
            "weighted_tokens": self.weighted_tokens,
            "model_tokens": self.model_tokens,
            "control_tokens": self.control_tokens,
            "attributed_tokens": self.attributed_tokens,
            "overhead_tokens": self.overhead_tokens,
            "cached_tokens": self.cached_tokens,
            "cost_usd": round(self.cost_usd, 8),
            "by_category": dict(self.by_category),
        }

    def __str__(self) -> str:  # pragma: no cover
        return (
            f"TokenLedger(strict={self.strict_tokens}, "
            f"control={self.control_tokens}, attributed={self.attributed_tokens})"
        )
