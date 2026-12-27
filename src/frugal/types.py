"""Core data types for the Frugal Intelligence research framework.

All quantities are explicit and serialisable so that every experiment can be
audited down to the individual token.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

CAPABILITIES = (
    "knowledge",     # factual recall / grounding
    "reasoning",     # multi-step inference
    "computation",   # exact arithmetic / symbolic manipulation
    "planning",      # procedure selection and sequencing
    "format",        # protocol / schema compliance
    "multi_hop",     # composing evidence across sources
)


class Capability(str, Enum):
    KNOWLEDGE = "knowledge"
    REASONING = "reasoning"
    COMPUTATION = "computation"
    PLANNING = "planning"
    FORMAT = "format"
    MULTI_HOP = "multi_hop"


@dataclass(frozen=True)
class Price:
    """USD per 1M tokens. Used for the secondary cost metric."""

    input_per_m: float = 0.15
    output_per_m: float = 0.60
    cached_input_per_m: float = 0.015

    def usd(self, input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> float:
        billable_in = max(0, input_tokens - cached_tokens)
        return (
            billable_in * self.input_per_m
            + cached_tokens * self.cached_input_per_m
            + output_tokens * self.output_per_m
        ) / 1_000_000.0


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    tool_tokens: int = 0
    retrieved_tokens: int = 0
    router_tokens: int = 0
    skill_tokens: int = 0

    @property
    def total(self) -> int:
        """Strict total model tokens (equals TokenLedger.strict_tokens).

        ``router_tokens`` / ``attributed_tokens`` are *breakdowns* of the input
        tokens, never additive extra charges.
        """
        return self.input_tokens + self.output_tokens

    @property
    def attributed_tokens(self) -> int:
        """Information injected into prompts; already inside input_tokens."""
        return self.tool_tokens + self.retrieved_tokens + self.skill_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            tool_tokens=self.tool_tokens + other.tool_tokens,
            retrieved_tokens=self.retrieved_tokens + other.retrieved_tokens,
            router_tokens=self.router_tokens + other.router_tokens,
            skill_tokens=self.skill_tokens + other.skill_tokens,
        )


@dataclass
class ModelResponse:
    text: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    confidence: float = 0.5
    model_id: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Task:
    id: str
    prompt: str
    answer: str
    split: str = "test"
    domain: str = "general"
    # Latent capability requirement vector in [0, 1]; 1 = maximum demand.
    requires: dict[str, float] = field(default_factory=dict)
    difficulty: float = 0.5          # higher -> steeper capability threshold
    externalizable: float = 0.5      # how much external structure can substitute for params
    detectability: float = 0.5       # how easily a wrong answer is detectable by a short judge
    reference: str = ""              # supporting fact / passage (for audit, not shown to direct)
    gold_expr: str = ""              # optional exact-arithmetic expression for the tool oracle
    support_docs: list[str] = field(default_factory=list)  # environment-side relevant docs
    tags: list[str] = field(default_factory=list)

    def requirement(self, cap: str) -> float:
        return float(self.requires.get(cap, 0.0))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TraceEvent:
    stage: str
    label: str
    tokens: int
    detail: str = ""


@dataclass
class EvalResult:
    task_id: str
    method: str
    correct: bool
    answer: str
    gold: str
    usage: TokenUsage
    budget_ok: bool
    events: list[TraceEvent] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["usage_total"] = self.usage.total
        return d


@dataclass
class BudgetExceeded(RuntimeError):
    limit: int
    actual: int

    def __str__(self) -> str:  # pragma: no cover - simple formatting
        return f"token budget exceeded: {self.actual} > {self.limit}"
