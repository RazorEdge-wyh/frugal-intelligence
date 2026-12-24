#!/usr/bin/env python3
"""Train a public-prompt capability router on DEV only.

The router learns to predict the *recoverable gap* $p_H(x)-p_L(x)$ from public
prompt features, using dev-split preference signal (analogous to RouteLLM's
preference training).  It is then combined with a cost estimate to form the
knapsack priority ratio $\\rho(x)$ of Theorem 8.

Closed-form ridge regression; pure stdlib.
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
from frugal.features import FEATURE_NAMES, extract_features


def solve_linear(A: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        if abs(d) < 1e-12:
            continue
        for j in range(col, n + 1):
            M[col][j] /= d
        for r in range(n):
            if r == col:
                continue
            f = M[r][col]
            if f != 0:
                for j in range(col, n + 1):
                    M[r][j] -= f * M[col][j]
    return [M[i][n] for i in range(n)]


def main() -> None:
    tasks = split_tasks("dev")
    frozen = json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))
    weak_only = {**frozen, "escalation": False, "frontier_routing": False, "verification": False}
    r_weak = build_runner(ExperimentConfig(method_params={"exo": weak_only}))
    r_strong = build_runner(ExperimentConfig(method_params={"exo": frozen}))
    weak_rows = r_weak.run("exo", tasks)
    strong_rows = r_strong.run("direct_strong", tasks)

    X, y, costs = [], [], []
    for t, w, s in zip(tasks, weak_rows, strong_rows):
        detail = " ".join(e.detail for e in w.events if e.stage == "exo_weak")
        m = re.search(r"p_correct=([0-9.]+)", detail)
        pL = float(m.group(1)) if m else (1.0 if w.correct else 0.0)
        pH = r_strong.strong.probability(t)  # type: ignore[attr-defined]
        X.append(extract_features(t.prompt))
        y.append(pH - pL)
        costs.append(max(1, s.usage.total - w.usage.total))
    d = len(FEATURE_NAMES)
    lam = 8.0
    XtX = [[sum(X[k][i] * X[k][j] for k in range(len(X))) + (lam if i == j else 0.0)
            for j in range(d)] for i in range(d)]
    Xty = [sum(X[k][i] * y[k] for k in range(len(X))) for i in range(d)]
    w = solve_linear(XtX, Xty)

    pred = [sum(wi * xi for wi, xi in zip(w, x)) for x in X]
    mse = sum((p - a) ** 2 for p, a in zip(pred, y)) / len(y)
    mean_cost = sum(costs) / len(costs)
    out = {
        "features": list(FEATURE_NAMES),
        "weights": [round(wi, 6) for wi in w],
        "ridge_lambda": lam,
        "dev_n": len(tasks),
        "dev_mse_gain": round(mse, 6),
        "dev_mean_gain": round(sum(y) / len(y), 6),
        "dev_mean_extra_cost": round(mean_cost, 2),
        "note": "Trained on dev split only; public prompt features only.",
    }
    path = ROOT / "benchmarks" / "router_weights.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"trained ridge router on {len(tasks)} dev tasks: MSE={mse:.5f}, "
          f"mean gain={out['dev_mean_gain']:.4f}, mean extra cost={mean_cost:.1f}t")
    print("top weights:")
    for name, wi in sorted(zip(FEATURE_NAMES, w), key=lambda x: -abs(x[1]))[:8]:
        print(f"  {name:20s} {wi:+.4f}")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
