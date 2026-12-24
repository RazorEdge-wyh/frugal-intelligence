"""Shared setup for experiment scripts."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from frugal.eval.metrics import summarize
from frugal.eval.runner import (
    ExperimentConfig,
    ExperimentRunner,
    load_benchmark,
    load_concepts,
    load_corpus,
    load_skills,
)
from frugal.types import EvalResult

ALL_METHODS = [
    "direct_weak",
    "prompt_program",
    "external_cot",
    "tools",
    "skills",
    "rag",
    "verification",
    "cascade",
    "exo",
    "direct_strong",
]


def build_runner(config: ExperimentConfig | None = None) -> ExperimentRunner:
    return ExperimentRunner(
        corpus=load_corpus(ROOT / "benchmarks" / "corpus.jsonl"),
        skills=load_skills(ROOT / "benchmarks" / "skills.json"),
        config=config,
    )


def split_tasks(split: str) -> list:
    tasks = load_benchmark(ROOT / "benchmarks" / "tasks.jsonl")
    return [t for t in tasks if t.split == split] if split != "all" else tasks


def with_budget_flags(results: dict[str, list[EvalResult]], limit: float) -> dict[str, list[EvalResult]]:
    for rows in results.values():
        for r in rows:
            r.budget_ok = r.usage.total <= limit
    return results


def markdown_table(results: dict[str, list[EvalResult]]) -> str:
    summary = summarize(results, budget_limit=sum(
        r.usage.total for r in results["direct_strong"]
    ) / max(1, len(results["direct_strong"])))
    strong = summary.strong_accuracy
    lines = [
        "| Method | Accuracy | 95% CI | Delta vs strong | Mean tokens | Ratio vs strong | Overhead | Budget pass | Strong calls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in sorted(summary.methods, key=lambda x: (-x.accuracy, x.mean_tokens)):
        lines.append(
            f"| `{m.method}` | {m.accuracy:.3f} | [{m.ci95[0]:.3f}, {m.ci95[1]:.3f}] | "
            f"{m.accuracy - strong:+.3f} | {m.mean_tokens:.1f} | "
            f"{m.token_ratio_vs_strong:.2f}x | {m.mean_overhead_tokens:.1f} | "
            f"{m.budget_pass_rate:.2f} | {m.strong_call_rate:.2f} |"
        )
    lines.append("")
    lines.append("Pareto frontier: " + ", ".join(f"`{x}`" for x in summary.pareto))
    return "\n".join(lines)
