"""Fair-baseline and phase-diagram audit for cost-dominated distillation.

  F1  Give the frontier the *same* external bundle (tools/RAG/skills/cards)
      before claiming weak+distillation wins on cost.
  F2  Stratify by externalisability (the axis theory says should bind).
  F3  Two-dimensional feasibility map: cheap-tier price ratio r x judge input
      length, under the deployable blind_short judge.
  F4  15-seed robustness under the most defensible accounting combination
      (per_card build + blind_short judge).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import build_runner, split_tasks
from frugal.distillation import DistillateBank
from frugal.eval.runner import ExperimentConfig
from frugal.types import Price as TaskPrice

DEV, TEST = split_tasks("dev"), split_tasks("test")
FROZEN = json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))
N_USES, EPS = 60, 0.05
TEACHER_IN, TEACHER_OUT = 140, 24


def bank(seed: int = 20261225, mode: str = "per_card") -> DistillateBank:
    r = build_runner(ExperimentConfig(seed=seed))
    return DistillateBank.build([t.prompt for t in DEV], r.strong, build_mode=mode)


def params(t_in: int = TEACHER_IN, **kw) -> dict:
    base = {
        "n_samples": 6, "teacher_input_tokens": t_in,
        "teacher_output_tokens": TEACHER_OUT,
        "judge_mode": "blind_short",
    }
    base.update(kw)
    return {
        "exo": dict(FROZEN),
        "offline_distill": {},
        "online_teacher_verify": dict(base),
        "hybrid_distill": {**base, "teacher_fallback": True},
        "strong_exo": {**FROZEN, "use_strong_primary": True,
                       "escalation": False, "frontier_routing": False,
                       "verification": False},
    }


def stats(rows: list) -> dict:
    n = len(rows)
    acc = sum(x.correct for x in rows) / n
    tok = sum(x.usage.total for x in rows) / n
    cost = sum(x.meta["cost_usd_allin"] for x in rows) / n
    return {"accuracy": round(acc, 4), "mean_tokens": round(tok, 1),
            "cost_usd_allin": cost}


def run_all(
    b: DistillateBank, p: dict, *, seed: int = 20261225,
    r_price: float | None = None, tasks: list | None = None,
) -> dict:
    cfg = ExperimentConfig(
        seed=seed, distillate_bank=b, distill_n_uses=N_USES, method_params=p,
    )
    if r_price is not None:
        sp = cfg.strong_profile.price
        cfg.weak_profile.price = TaskPrice(
            input_per_m=sp.input_per_m * r_price,
            output_per_m=sp.output_per_m * r_price,
            cached_input_per_m=sp.cached_input_per_m * r_price,
        )
    names = ["direct_strong", "offline_distill", "hybrid_distill"]
    rows = build_runner(cfg).run_all(names, tasks or TEST)
    # Frontier with the same external bundle: run EXO with strong primary.
    fb_cfg = ExperimentConfig(
        seed=seed, distillate_bank=b, distill_n_uses=N_USES,
        method_params={"exo": p["strong_exo"]},
    )
    rows["strong_exo"] = build_runner(fb_cfg).run("exo", tasks or TEST)
    out = {k: stats(v) for k, v in rows.items()}
    s = out["direct_strong"]
    s_acc, s_cost = s["accuracy"], s["cost_usd_allin"]
    for k, v in out.items():
        v["cost_ratio_vs_strong"] = round(v["cost_usd_allin"] / s_cost, 4)
        v["cost_feasible"] = v["accuracy"] >= s_acc - EPS and v["cost_usd_allin"] < s_cost
        v.pop("cost_usd_allin")
    return out


def main() -> None:
    b = bank()

    # F1: fair frontier baselines
    f1 = run_all(b, params())
    print("F1 fair frontier baseline:")
    for k, v in f1.items():
        print(f"  {k:18} acc={v['accuracy']:.3f} tok={v['mean_tokens']:6.1f} "
              f"cost×={v['cost_ratio_vs_strong']:.3f} feasible={v['cost_feasible']}")

    # F2: externalisability strata
    vals = [t.externalizable for t in TEST]
    med = sorted(vals)[len(vals) // 2]
    hi = [t for t in TEST if t.externalizable >= med]
    lo = [t for t in TEST if t.externalizable < med]
    f2 = {
        "median_externalizable": med,
        "high": {"n": len(hi), "results": run_all(b, params(), tasks=hi)},
        "low": {"n": len(lo), "results": run_all(b, params(), tasks=lo)},
    }
    for k in ("high", "low"):
        r = f2[k]["results"]
        h, s = r["hybrid_distill"], r["direct_strong"]
        print(f"F2 {k:4} n={f2[k]['n']} hybrid acc={h['accuracy']:.3f} vs strong={s['accuracy']:.3f} "
              f"cost×={h['cost_ratio_vs_strong']:.3f} ok={h['cost_feasible']}")

    # F3: r x judge input length map
    f3 = []
    for r_price in (0.03, 0.08, 0.15, 0.30, 0.50):
        for t_in in (140, 280, 420, 560):
            res = run_all(b, params(t_in=t_in), r_price=r_price)
            h = res["hybrid_distill"]
            f3.append({"r": r_price, "judge_input_tokens": t_in,
                       "accuracy": h["accuracy"], "strong_accuracy": res["direct_strong"]["accuracy"],
                       "cost_ratio": h["cost_ratio_vs_strong"], "feasible": h["cost_feasible"]})
            print(f"F3 r={r_price:.2f} t_in={t_in:3d} cost×={h['cost_ratio_vs_strong']:.3f} "
                  f"feasible={h['cost_feasible']}")
    feasible_cells = sum(1 for x in f3 if x["feasible"])

    # F4: 15 seeds under per_card + blind_short
    f4 = []
    for i in range(15):
        seed = 20261225 + i
        res = run_all(bank(seed), params(), seed=seed)
        h, s = res["hybrid_distill"], res["direct_strong"]
        f4.append({"seed": seed, "accuracy": h["accuracy"],
                   "strong_accuracy": s["accuracy"],
                   "cost_ratio": h["cost_ratio_vs_strong"],
                   "feasible": h["cost_feasible"]})
    wins = sum(1 for x in f4 if x["feasible"])
    print(f"F4 15-seed per_card+blind_short: acc={sum(x['accuracy'] for x in f4)/15:.4f} "
          f"vs strong={sum(x['strong_accuracy'] for x in f4)/15:.4f} "
          f"cost×={sum(x['cost_ratio'] for x in f4)/15:.3f} feasible={wins}/15")

    out = {
        "claim": "Fair-baseline, externalisability and two-dimensional feasibility audit.",
        "F1_fair_baselines": f1,
        "F2_externalisability_strata": f2,
        "F3_price_by_judge_input_map": {
            "cells": f3, "feasible_cells": feasible_cells, "total_cells": len(f3),
        },
        "F4_multiseed_defensible_accounting": {
            "rows": f4, "feasible_count": wins, "n_seeds": len(f4),
            "mean_accuracy": round(sum(x["accuracy"] for x in f4) / len(f4), 4),
            "mean_strong_accuracy": round(sum(x["strong_accuracy"] for x in f4) / len(f4), 4),
            "mean_cost_ratio": round(sum(x["cost_ratio"] for x in f4) / len(f4), 4),
        },
        "meta_critique": (
            "F1 checks whether the frontier's own external bundle closes the gap; "
            "F3 shows that cost dominance is a joint property of the price ratio "
            "and the judge's input footprint, not of distillation alone.  If a "
            "real judge must read full candidate reasoning traces (t_in >= 560), "
            "the economic advantage disappears in this world model."
        ),
    }
    path = ROOT / "results" / "distillation_fair_baseline.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
