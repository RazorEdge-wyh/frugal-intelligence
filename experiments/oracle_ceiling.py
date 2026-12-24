#!/usr/bin/env python3
"""Quantify the gap between our prompt-only controller and the optimal policy.

Implements Theorem 8 of ``docs/THEORY.md``: exact 0/1 knapsack over per-query
escalation decisions, using the simulator's latent success probabilities
(ORACLE UPPER BOUND — not deployable).  Comparing this ceiling to EXO
quantifies how much room is left for a better learned capability router.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import build_runner, split_tasks
from frugal.eval.runner import ExperimentConfig


def exact_knapsack(p_gain: list[float], extra_cost: list[int], budget: int) -> list[int]:
    """Exact 0/1 knapsack maximising sum(p_gain) subject to sum(extra_cost)<=budget."""
    n = len(p_gain)
    dp = [[0.0] * (budget + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        g, c = p_gain[i - 1], extra_cost[i - 1]
        for b in range(budget + 1):
            dp[i][b] = dp[i - 1][b]
            if c <= b and dp[i - 1][b - c] + g > dp[i][b]:
                dp[i][b] = dp[i - 1][b - c] + g
    chosen = [0] * n
    b = budget
    for i in range(n, 0, -1):
        g, c = p_gain[i - 1], extra_cost[i - 1]
        if c <= b and abs(dp[i][b] - (dp[i - 1][b - c] + g)) < 1e-12:
            chosen[i - 1] = 1
            b -= c
    return chosen


def main() -> None:
    tasks = split_tasks("test")
    frozen = json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))
    weak_only = {**frozen, "escalation": False, "frontier_routing": False, "verification": False}
    cfg = ExperimentConfig(method_params={"exo": frozen})
    runner = build_runner(cfg)
    exo = runner.run("exo", tasks)
    weak_runner = build_runner(ExperimentConfig(method_params={"exo": weak_only}))
    exo_weak = weak_runner.run("exo", tasks)
    strong = runner.run("direct_strong", tasks)

    p_gain, extra_cost, t_weak = [], [], []
    exo_weak_ok, strong_ok = [], []
    pL_list, pH_list = [], []
    for t, w, s in zip(tasks, exo_weak, strong):
        detail = " ".join(e.detail for e in w.events if e.stage == "exo_weak")
        m = re.search(r"p_correct=([0-9.]+)", detail)
        pL = float(m.group(1)) if m else (1.0 if w.correct else 0.0)
        pH = runner.strong.probability(t)  # type: ignore[attr-defined]
        pL_list.append(pL)
        pH_list.append(pH)
        p_gain.append(max(0.0, pH - pL))
        # Escalation bypasses weak execution (frontier route), so extra cost
        # is strong direct tokens minus weak+scaffold tokens.
        extra_cost.append(max(0, s.usage.total - w.usage.total))
        t_weak.append(w.usage.total)
        exo_weak_ok.append(w.correct)
        strong_ok.append(s.correct)

    n = len(tasks)
    mean_weak = sum(t_weak) / n
    mean_strong = sum(s.usage.total for s in strong) / n
    points = []
    for target in [255, 270, 285, 300, 315, 325, 340, 360]:
        # Budget is the remaining headroom ABOVE the weak+scaffold baseline.
        budget = max(0, int(round(target * n - sum(t_weak))))
        chosen = exact_knapsack(p_gain, extra_cost, budget)
        exp_acc = sum(
            (1 - chosen[i]) * pL_list[i] + chosen[i] * pH_list[i] for i in range(n)
        ) / n
        real_acc = sum(
            (1 - chosen[i]) * exo_weak_ok[i] + chosen[i] * strong_ok[i] for i in range(n)
        ) / n
        real_tok = sum(
            (1 - chosen[i]) * t_weak[i] + chosen[i] * strong[i].usage.total
            for i in range(n)
        ) / n
        points.append({
            "target_mean_tokens": target,
            "escalate_count": sum(chosen),
            "expected_accuracy": round(exp_acc, 4),
            "realized_accuracy": round(real_acc, 4),
            "realized_tokens": round(real_tok, 2),
        })
    exo_acc = sum(r.correct for r in exo) / n
    exo_tok = sum(r.usage.total for r in exo) / n
    strong_acc = sum(s.correct for s in strong) / n
    out = {
        "note": "ORACLE UPPER BOUND using simulator latent probabilities; diagnostic only.",
        "exo_weak_mean_tokens": round(mean_weak, 2),
        "strong_mean_tokens": round(mean_strong, 2),
        "strong_accuracy": round(strong_acc, 4),
        "exo_realized": {"accuracy": round(exo_acc, 4), "tokens": round(exo_tok, 2)},
        "knapsack_oracle": points,
    }
    path = ROOT / "results" / "oracle_ceiling.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"weak+scaffold: {mean_weak:.1f}t | frontier: {mean_strong:.1f}t acc={strong_acc:.3f}")
    print(f"EXO (prompt-only): acc={exo_acc:.3f} @ {exo_tok:.1f}t")
    print("\nOracle 0/1 knapsack escalation ceiling:")
    for p in points:
        print(f"  budget={p['target_mean_tokens']:3d} esc={p['escalate_count']:2d} "
              f"E[acc]={p['expected_accuracy']:.3f} realized={p['realized_accuracy']:.3f} "
              f"@ {p['realized_tokens']:.1f}t")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
