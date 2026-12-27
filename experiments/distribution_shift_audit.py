"""Distribution-shift robustness of the surviving cost-dominated mechanisms.

The main results are on the held-out test split under one world configuration.
This script evaluates the four leading systems under five shifts:
  S1 difficulty (hard vs easy);
  S2 externalisability (low vs high);
  S3 domain (seven domains separately);
  S4 retrieval degradation (top_k / bundle_budget);
  S5 price ratio (r = 0.02 / 0.04 / 0.15 / 0.30).

All parameters are frozen from dev; no test-set tuning is performed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import build_runner, split_tasks
from frugal.distillation import DistillateBank, VerifierBank
from frugal.eval.runner import ExperimentConfig
from frugal.types import Price

DEV, TEST = split_tasks("dev"), split_tasks("test")
EPS = 0.05
NAMES = ["direct_strong", "hybrid_distill", "cert_first_distill", "distilled_verifier_distill"]


def params(scale: float = 1.0, top_k: int = 2, bundle_budget: int = 190) -> dict:
    hy = {"n_samples": 6, "teacher_input_tokens": 140, "teacher_output_tokens": 24,
          "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
          "teacher_fallback": True, "top_k": top_k, "bundle_budget": bundle_budget,
          "boost_scale": scale}
    return {
        "hybrid_distill": hy,
        "cert_first_distill": {
            **hy, "n_samples": 4, "cert_fallback": "judge",
        },
        "distilled_verifier_distill": {
            "n_samples": 4, "judge_compute_alpha": 0.25,
            "top_k": top_k, "bundle_budget": bundle_budget, "boost_scale": scale,
        },
    }


def run(tasks: list, *, seed: int = 20261225, r_price: float | None = None,
        top_k: int = 2, bundle_budget: int = 190) -> dict:
    r0 = build_runner(ExperimentConfig(seed=seed))
    b = DistillateBank.build([t.prompt for t in DEV], r0.strong, build_mode="per_card")
    vb = VerifierBank.build([t.prompt for t in DEV], r0.strong,
                            pairs_per_prompt=2, student_reliability=0.987)
    cfg = ExperimentConfig(seed=seed, distillate_bank=b, verifier_bank=vb,
                           distill_n_uses=600, method_params=params(top_k=top_k,
                                                                    bundle_budget=bundle_budget))
    if r_price is not None:
        sp = cfg.strong_profile.price
        cfg.weak_profile.price = Price(
            input_per_m=sp.input_per_m * r_price,
            output_per_m=sp.output_per_m * r_price,
            cached_input_per_m=sp.cached_input_per_m * r_price,
        )
    rows = build_runner(cfg).run_all(NAMES, tasks)
    out = {}
    for name in NAMES:
        rs = rows[name]
        out[name] = {
            "accuracy": round(sum(x.correct for x in rs) / len(rs), 4),
            "mean_tokens": round(sum(x.usage.total for x in rs) / len(rs), 1),
            "cost": sum(x.meta["cost_usd_allin"] for x in rs) / len(rs),
        }
    s = out["direct_strong"]
    s_cost = s["cost"]
    for name in NAMES:
        v = out[name]
        v["cost_ratio"] = round(v["cost"] / s_cost, 4)
        v["cost_feasible"] = v["accuracy"] >= s["accuracy"] - EPS and v["cost"] < s_cost
        v.pop("cost")
    return out


def main() -> None:
    results = {}
    strata = {
        "all_test": TEST,
        "hard_difficulty_ge_0.6": [t for t in TEST if t.difficulty >= 0.6],
        "easy_difficulty_lt_0.6": [t for t in TEST if t.difficulty < 0.6],
        "low_externalizable_le_0.4": [t for t in TEST if t.externalizable <= 0.4],
        "high_externalizable_gt_0.4": [t for t in TEST if t.externalizable > 0.4],
    }
    for label, subset in strata.items():
        results[label] = {"n": len(subset), "methods": run(subset)}
        print(f"S1/S2 {label:28} n={len(subset):2d} " + " | ".join(
            f"{m}:{results[label]['methods'][m]['accuracy']:.3f}@"
            f"{results[label]['methods'][m]['cost_ratio']:.3f}"
            f"{'OK' if results[label]['methods'][m]['cost_feasible'] else 'NO'}"
            for m in NAMES[1:]))

    domains = {}
    for d in sorted({t.domain for t in TEST}):
        subset = [t for t in TEST if t.domain == d]
        domains[d] = {"n": len(subset), "methods": run(subset)}
        print(f"S3 domain {d:15} n={len(subset):2d} " + " | ".join(
            f"{m}:{domains[d]['methods'][m]['accuracy']:.3f}@"
            f"{domains[d]['methods'][m]['cost_ratio']:.3f}"
            f"{'OK' if domains[d]['methods'][m]['cost_feasible'] else 'NO'}"
            for m in NAMES[1:]))

    retrieval = {}
    for top_k, budget in ((1, 100), (1, 190), (2, 100), (2, 190), (4, 190)):
        r = run(TEST, top_k=top_k, bundle_budget=budget)
        retrieval[f"top_k={top_k}_budget={budget}"] = r
        print(f"S4 top_k={top_k} budget={budget:3d} " + " | ".join(
            f"{m}:{r[m]['accuracy']:.3f}@{r[m]['cost_ratio']:.3f}"
            f"{'OK' if r[m]['cost_feasible'] else 'NO'}" for m in NAMES[1:]))

    price = {}
    for r_price in (0.02, 0.04, 0.15, 0.30, 0.50):
        price[str(r_price)] = run(TEST, r_price=r_price)
        print(f"S5 r={r_price:.2f} " + " | ".join(
            f"{m}:{price[str(r_price)][m]['accuracy']:.3f}@"
            f"{price[str(r_price)][m]['cost_ratio']:.3f}"
            f"{'OK' if price[str(r_price)][m]['cost_feasible'] else 'NO'}" for m in NAMES[1:]))

    out = {
        "claim": "Distribution-shift robustness of certificate + student-verifier cost dominance",
        "S1_S2_strata": results,
        "S3_domains": domains,
        "S4_retrieval_degradation": retrieval,
        "S5_price_ratio": price,
        "meta_critique": (
            "Stratum sizes (especially low-externalisability, n=5) are small; "
            "per-domain accuracy has wide confidence intervals.  These are "
            "stress maps, not significance tests.  No method was retuned per "
            "stratum, so feasibility changes reflect genuine distribution "
            "sensitivity rather than test-set fitting."
        ),
    }
    path = ROOT / "results" / "distribution_shift_audit.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
