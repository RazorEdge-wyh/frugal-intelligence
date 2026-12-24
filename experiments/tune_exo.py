#!/usr/bin/env python3
"""Tune EXO controller hyperparameters on the DEV split only.

The held-out test split is never touched here; see ``experiments/run_ablation.py``
for final evaluation.  This separation prevents hyperparameter leakage.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import build_runner, split_tasks
from frugal.eval.metrics import summarize


def main() -> None:
    tasks = split_tasks("dev")
    runner = build_runner()
    strong = runner.run("direct_strong", tasks)
    strong_tok = sum(r.usage.total for r in strong) / len(strong)
    strong_acc = sum(r.correct for r in strong) / len(strong)

    grid = list(itertools.product(
        [0.25, 0.35],               # escalate_threshold
        [0.45, 0.60],               # verify_threshold
        [True, False],              # verification
        [240, 280, 320, 360],       # target_mean_budget
        [2],                        # top_k fixed: multi-hop needs >=2 passages
        [0.50, 0.70, 0.99],         # frontier_threshold
    ))
    rows = []
    for esc, vth, use_v, budget, top_k, fth in grid:
        cfg = {
            "escalate_threshold": esc,
            "verify_threshold": vth,
            "verification": use_v,
            "escalation": True,
            "target_mean_budget": budget,
            "top_k": top_k,
            "frontier_threshold": fth,
            "bundle_budget": 200,
        }
        runner.cfg.method_params["exo"] = cfg
        res = runner.run("exo", tasks)
        acc = sum(r.correct for r in res) / len(res)
        tok = sum(r.usage.total for r in res) / len(res)
        esc_rate = sum(r.meta.get("strong_called", False) for r in res) / len(res)
        # Objective: near-frontier accuracy with strict token savings.
        gap = strong_acc - acc
        saving = (strong_tok - tok) / strong_tok
        score = saving - 2.0 * max(0.0, gap - 0.05)
        rows.append({
            "params": cfg, "acc": acc, "tokens": tok, "strong_acc": strong_acc,
            "strong_tokens": strong_tok, "gap": gap, "saving": saving,
            "escape_rate": esc_rate, "objective": score,
        })
    rows.sort(key=lambda r: -r["objective"])
    # Primary selection rule: minimum tokens subject to near-parity accuracy.
    parity = [r for r in rows if r["acc"] >= strong_acc - 0.02 and r["tokens"] < strong_tok]
    parity.sort(key=lambda r: (r["tokens"], -r["acc"]))
    best = parity[0] if parity else rows[0]
    out = ROOT / "results" / "exo_dev_tuning.json"
    out.write_text(json.dumps({"top_by_objective": rows[:20], "parity_selected": best}, indent=2), encoding="utf-8")
    (ROOT / "benchmarks" / "exo_config.json").write_text(
        json.dumps(best["params"], indent=2), encoding="utf-8"
    )
    print(f"strong on dev: acc={strong_acc:.3f} tokens={strong_tok:.1f}")
    print("Top 5 by unconstrained objective (dev only):")
    for r in rows[:5]:
        p = r["params"]
        print(
            f"  obj={r['objective']:+.3f} acc={r['acc']:.3f} tok={r['tokens']:.1f} "
            f"({r['saving']:+.1%}) esc={r['escape_rate']:.2f} "
            f"| esc_th={p['escalate_threshold']} v_th={p['verify_threshold']} "
            f"verify={p['verification']} mean_budget={p['target_mean_budget']} top_k={p['top_k']} "
            f"f_th={p['frontier_threshold']}"
        )
    print("\nPARITY-CONSTRAINED SELECTION (min tokens s.t. acc >= strong - 0.02):")
    print(
        f"  acc={best['acc']:.3f} tok={best['tokens']:.1f} "
        f"saving={best['saving']:+.1%} esc={best['escape_rate']:.2f}\n  params={best['params']}"
    )
    print(f"Wrote {out} and benchmarks/exo_config.json")


if __name__ == "__main__":
    main()
