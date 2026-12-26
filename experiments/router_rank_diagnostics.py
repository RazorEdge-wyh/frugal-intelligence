#!/usr/bin/env python3
"""Is the controller gap caused by ranking error or threshold calibration?

Computes true per-task (p_H - p_L) / (t_H - t_L) from latent simulator state
(DIAGNOSTIC ONLY — never available to a solving method) and compares several
public-prompt estimators by rank correlation, precision@k, and the expected
accuracy achievable under a fixed token ceiling by escalating in predicted-ρ
order.  Separates *estimation* error from *threshold* error.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import build_runner, split_tasks
from frugal.eval.runner import ExperimentConfig
from frugal.features import extract_features
from train_budgeted_router import collect, concision_tokens, latent_pweak

FROZEN = json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))


def spearman(a: list[float], b: list[float]) -> float:
    def rank(xs):
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        r = [0.0] * len(xs)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    return pearson(ra, rb)


def pearson(a: list[float], b: list[float]) -> float:
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = math.sqrt(sum((x - ma) ** 2 for x in a))
    db = math.sqrt(sum((y - mb) ** 2 for y in b))
    return num / (da * db) if da > 0 and db > 0 else 0.0


def expected_acc_under_budget(order: list[int], pL, pH, tw, ts, budget: float) -> tuple[float, float, int]:
    """Escalate tasks in `order` while cumulative tokens stay under budget."""
    chosen = [False] * len(pL)
    tot = sum(tw)
    for i in order:
        delta = ts[i] - tw[i]
        if delta > 0 and tot + delta <= budget:
            chosen[i] = True
            tot += delta
    acc = sum((pH[i] if chosen[i] else pL[i]) for i in range(len(pL))) / len(pL)
    return acc, tot, sum(chosen)


def main() -> None:
    dev, test = collect(split_tasks("dev")), collect(split_tasks("test"))
    saved = json.loads((ROOT / "benchmarks" / "budgeted_router.json").read_text(encoding="utf-8"))
    gain_w = saved["router_weights"]
    cost_w = saved["cost_weights"]

    def estimators(d):
        X = d["X"]
        gain_only = [max(0.0, sum(w * x for w, x in zip(gain_w, x))) / 80.0 for x in X]
        dual = [max(0.0, sum(w * x for w, x in zip(gain_w, x))) /
                max(1.0, sum(w * x for w, x in zip(cost_w, x))) for x in X]
        true_rho = [max(0.0, d["gain"][i]) / max(1.0, d["extra"][i]) for i in range(len(X))]
        # Confidence-only baseline: higher pL => less need to escalate.
        conf_only = [1.0 - d["pL"][i] for i in range(len(X))]
        return {"gain_only": gain_only, "dual_rho": dual,
                "confidence_only": conf_only, "oracle_rho": true_rho}

    out = {"dev": {}, "test": {}}
    for split_name, d in (("dev", dev), ("test", test)):
        est = estimators(d)
        true_rho = est["oracle_rho"]
        budget = sum(d["ts"]) - 1.0
        order_true = sorted(range(len(true_rho)), key=lambda i: -true_rho[i])
        oracle_acc, oracle_tok, oracle_n = expected_acc_under_budget(
            order_true, d["pL"], d["pH"], d["tw"], d["ts"], budget
        )
        strong_acc = sum(d["pH"]) / len(d["pH"])
        res = {"budget": round(budget, 1), "strong_expected_acc": round(strong_acc, 4),
               "oracle": {"expected_acc": round(oracle_acc, 4), "tokens": round(oracle_tok, 1),
                          "escalations": oracle_n}}
        for name, scores in est.items():
            if name == "oracle_rho":
                continue
            order = sorted(range(len(scores)), key=lambda i: -scores[i])
            acc, tok, n_esc = expected_acc_under_budget(order, d["pL"], d["pH"], d["tw"], d["ts"], budget)
            k = 10
            prec_at_k = len(set(order[:k]) & set(order_true[:k])) / k
            res[name] = {
                "spearman_vs_true_rho": round(spearman(scores, true_rho), 4),
                "precision_at_10": round(prec_at_k, 4),
                "expected_acc": round(acc, 4),
                "gap_vs_strong": round(strong_acc - acc, 4),
                "tokens": round(tok, 1),
                "escalations": n_esc,
                "under_budget": tok <= budget,
            }
        out[split_name] = res
        print(f"=== {split_name} (budget={budget:.1f}, strong={strong_acc:.4f}, "
              f"oracle={oracle_acc:.4f} @ {oracle_tok:.1f}t) ===")
        for name, v in res.items():
            if name in ("budget", "strong_expected_acc", "oracle"):
                continue
            print(f"  {name:16s} rho={v['spearman_vs_true_rho']:+.3f} P@10={v['precision_at_10']:.2f} "
                  f"E[acc]={v['expected_acc']:.4f} gap={v['gap_vs_strong']:+.4f} tok={v['tokens']:.1f}")

    out["meta_critique"] = (
        "True rho uses latent p_H, p_L and token costs; it is a diagnostic ceiling, "
        "not a deployable estimator.  Scores are evaluated by escalating in predicted "
        "order up to the frontier's token ceiling, which bounds the best achievable "
        "performance of any threshold on that estimator."
    )
    path = ROOT / "results" / "router_rank_diagnostics.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
