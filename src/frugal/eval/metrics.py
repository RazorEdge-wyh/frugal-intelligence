"""Evaluation metrics with uncertainty estimates and Pareto analysis."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any

from ..types import EvalResult


def bootstrap_ci(values: list[float], *, n_boot: int = 2000, seed: int = 7) -> tuple[float, float]:
    """Percentile bootstrap 95% CI for a mean (e.g. accuracy)."""
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        s = sum(values[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return lo, hi


@dataclass
class MethodStats:
    method: str
    n: int
    accuracy: float
    ci95: tuple[float, float]
    mean_tokens: float
    mean_model_tokens: float
    mean_overhead_tokens: float
    mean_cost_usd: float
    mean_amortized_usd: float
    mean_cost_allin_usd: float
    token_ratio_vs_strong: float | None
    cost_ratio_vs_strong: float | None
    budget_pass_rate: float
    strong_call_rate: float
    cache_hit_rate: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["ci95"] = [round(x, 4) for x in self.ci95]
        cost_keys = {"mean_cost_usd", "mean_amortized_usd", "mean_cost_allin_usd"}
        return {
            k: (round(v, 8) if k in cost_keys else round(v, 4))
            if isinstance(v, float) else v
            for k, v in d.items()
        }


@dataclass
class ExperimentSummary:
    strong_accuracy: float
    strong_mean_tokens: float
    strong_mean_cost_usd: float
    budget_limit: float
    methods: list[MethodStats] = field(default_factory=list)
    pareto: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strong_accuracy": round(self.strong_accuracy, 4),
            "strong_mean_tokens": round(self.strong_mean_tokens, 2),
            "strong_mean_cost_usd": round(self.strong_mean_cost_usd, 8),
            "budget_limit": round(self.budget_limit, 2),
            "methods": [m.to_dict() for m in self.methods],
            "pareto": self.pareto,
            "meta": self.meta,
        }


def summarize(
    results: dict[str, list[EvalResult]],
    *,
    strong_method: str = "direct_strong",
    budget_limit: float | None = None,
) -> ExperimentSummary:
    strong = results.get(strong_method, [])
    strong_acc = sum(1 for r in strong if r.correct) / len(strong) if strong else 0.0
    strong_tok = sum(r.usage.total for r in strong) / len(strong) if strong else 0.0
    strong_cost = (
        sum(r.meta.get("cost_usd_allin", r.meta.get("cost_usd", 0.0)) for r in strong)
        / len(strong)
        if strong else 0.0
    )
    limit = float(budget_limit) if budget_limit is not None else strong_tok

    stats: list[MethodStats] = []
    for name, rows in results.items():
        if not rows:
            continue
        n = len(rows)
        flags = [1.0 if r.correct else 0.0 for r in rows]
        acc = sum(flags) / n
        lo, hi = bootstrap_ci(flags)
        stats.append(
            MethodStats(
                method=name,
                n=n,
                accuracy=acc,
                ci95=(lo, hi),
                mean_tokens=sum(r.usage.total for r in rows) / n,
                mean_model_tokens=sum(
                    r.usage.input_tokens + r.usage.output_tokens for r in rows
                ) / n,
                mean_overhead_tokens=sum(
                    r.usage.total - r.usage.input_tokens - r.usage.output_tokens
                    for r in rows
                ) / n,
                mean_cost_usd=sum(r.meta.get("cost_usd", 0.0) for r in rows) / n,
                mean_amortized_usd=sum(r.meta.get("amortized_usd", 0.0) for r in rows) / n,
                mean_cost_allin_usd=sum(
                    r.meta.get("cost_usd_allin", r.meta.get("cost_usd", 0.0))
                    for r in rows
                ) / n,
                token_ratio_vs_strong=(
                    (sum(r.usage.total for r in rows) / n) / strong_tok
                    if strong_tok > 0 else None
                ),
                cost_ratio_vs_strong=(
                    (
                        sum(r.meta.get("cost_usd_allin", r.meta.get("cost_usd", 0.0))
                            for r in rows) / n
                    ) / strong_cost if strong_cost > 0 else None
                ),
                budget_pass_rate=sum(1 for r in rows if r.usage.total <= limit) / n,
                strong_call_rate=sum(
                    1.0 for r in rows if r.meta.get("strong_called", False)
                ) / n,
                cache_hit_rate=sum(
                    1.0 for r in rows if r.meta.get("cache_hit", False)
                ) / n,
            )
        )

    summary = ExperimentSummary(
        strong_accuracy=strong_acc,
        strong_mean_tokens=strong_tok,
        strong_mean_cost_usd=strong_cost,
        budget_limit=limit,
        methods=stats,
    )
    summary.pareto = pareto_frontier(stats)
    return summary


def pareto_frontier(stats: list[MethodStats]) -> list[str]:
    """Methods not dominated on (higher accuracy, lower tokens)."""
    frontier: list[str] = []
    for s in stats:
        dominated = any(
            o.method != s.method
            and o.accuracy >= s.accuracy
            and o.mean_tokens <= s.mean_tokens
            and (o.accuracy > s.accuracy or o.mean_tokens < s.mean_tokens)
            for o in stats
        )
        if not dominated:
            frontier.append(s.method)
    return sorted(frontier)


def quality_gap(s: MethodStats, strong_acc: float) -> float:
    return strong_acc - s.accuracy


def is_near_frontier(s: MethodStats, strong_acc: float, tolerance: float = 0.05) -> bool:
    return strong_acc - s.accuracy <= tolerance


def efficiency_gain(s: MethodStats, strong_tok: float) -> float:
    if s.mean_tokens <= 0:
        return float("-inf")
    return strong_tok / s.mean_tokens


def wilson_pvalue(successes: list[int], trials: list[int]) -> float:
    """Simple two-sided normal approximation for paired accuracy difference."""
    if len(successes) != len(trials) or not successes:
        return 1.0
    diffs = [a - b for a, b in zip(successes, trials)]
    n = len(diffs)
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / max(1, n - 1)
    if var <= 0:
        return 0.0 if mean != 0 else 1.0
    z = abs(mean) / math.sqrt(var / n)
    return math.erfc(z / math.sqrt(2))
