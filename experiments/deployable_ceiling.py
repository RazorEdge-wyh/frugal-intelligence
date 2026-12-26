"""Zero-judge deployable ceiling and confidence-miscalibration attack.

``ToolOracleDistill`` never lets a frontier model judge a candidate: it uses
only (a) deterministic calculator verification when the public prompt contains
an extractable expression, and (b) weak self-confidence for routing plus a
frontier fallback.  This is the strictest leak-free, deployable baseline.

The obvious attack is that simulated weak confidence is well calibrated,
whereas real small models are frequently overconfident.  D3 perturbs both
confidence bias and confidence noise to price out that optimism.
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


def bank(seed: int = 20261225) -> DistillateBank:
    r = build_runner(ExperimentConfig(seed=seed))
    return DistillateBank.build([t.prompt for t in DEV], r.strong, build_mode="per_card")


def method_params(n_samples: int = 4, conf_thr: float = 0.75, **kw) -> dict:
    tool = {"n_samples": n_samples, "confidence_threshold": conf_thr}
    tool.update(kw)
    return {
        "exo": dict(FROZEN),
        "offline_distill": {},
        "tool_oracle_distill": tool,
        "adaptive_judge_distill": {
            "n_samples": n_samples, "confidence_threshold": conf_thr,
            "judge_mode": "blind_short",
            "teacher_input_tokens": TEACHER_IN,
            "teacher_output_tokens": TEACHER_OUT,
            "teacher_fallback": True,
        },
        "hybrid_distill": {
            "n_samples": 6, "teacher_input_tokens": TEACHER_IN,
            "teacher_output_tokens": TEACHER_OUT,
            "judge_mode": "blind_short", "teacher_fallback": True,
        },
    }


def run_all(
    b: DistillateBank, p: dict, *, seed: int = 20261225,
    r_price: float | None = None, bias: float = 0.0,
    conf_noise: float | None = None, tasks: list | None = None,
) -> dict:
    cfg = ExperimentConfig(
        seed=seed, distillate_bank=b, distill_n_uses=N_USES,
        method_params=p, weak_confidence_bias=bias,
    )
    if conf_noise is not None:
        cfg.weak_profile.confidence_noise = conf_noise
    if r_price is not None:
        sp = cfg.strong_profile.price
        cfg.weak_profile.price = TaskPrice(
            input_per_m=sp.input_per_m * r_price,
            output_per_m=sp.output_per_m * r_price,
            cached_input_per_m=sp.cached_input_per_m * r_price,
        )
    names = [
        "direct_strong", "offline_distill", "tool_oracle_distill",
        "adaptive_judge_distill", "hybrid_distill",
    ]
    rows = build_runner(cfg).run_all(names, tasks or TEST)
    out = {}
    for name, rs in rows.items():
        n = len(rs)
        out[name] = {
            "accuracy": round(sum(x.correct for x in rs) / n, 4),
            "mean_tokens": round(sum(x.usage.total for x in rs) / n, 1),
            "cost": sum(x.meta["cost_usd_allin"] for x in rs) / n,
            "strong_call_rate": round(sum(
                any(e.stage == "teacher_fallback" for e in x.events) for x in rs) / n, 4),
            "judge_call_rate": round(sum(
                any(e.stage == "teacher_verify" for e in x.events) for x in rs) / n, 4),
            "tool_verified_rate": round(sum(
                x.meta["breakdown"].get("by_category", {}).get("tool", 0) > 0
                for x in rs) / n, 4),
        }
    s_acc, s_cost = out["direct_strong"]["accuracy"], out["direct_strong"]["cost"]
    for k, v in out.items():
        v["cost_ratio_vs_strong"] = round(v["cost"] / s_cost, 4)
        v["cost_feasible"] = v["accuracy"] >= s_acc - EPS and v["cost"] < s_cost
        v.pop("cost")
    return out


def main() -> None:
    b = bank()
    p = method_params()

    d1 = run_all(b, p)
    print("D1 deployable comparison:")
    for k, v in d1.items():
        print(f"  {k:20} acc={v['accuracy']:.3f} tok={v['mean_tokens']:6.1f} "
              f"cost×={v['cost_ratio_vs_strong']:.3f} strong_call={v['strong_call_rate']:.2f} "
              f"tool={v['tool_verified_rate']:.2f} ok={v['cost_feasible']}")

    d2 = {}
    for n in (1, 2, 4, 6):
        for thr in (0.0, 0.50, 0.65, 0.75, 0.85, 1.01):
            r = run_all(b, method_params(n_samples=n, conf_thr=thr))
            h = r["tool_oracle_distill"]
            d2[f"n={n}_thr={thr}"] = h
            print(f"D2 n={n} thr={thr:.2f} acc={h['accuracy']:.3f} "
                  f"cost×={h['cost_ratio_vs_strong']:.3f} "
                  f"strong_call={h['strong_call_rate']:.2f} ok={h['cost_feasible']}")

    d3 = {"bias": {}, "noise": {}}
    for bias in (0.0, 0.10, 0.20, 0.30, 0.50):
        r = run_all(b, p, bias=bias)
        h, j = r["tool_oracle_distill"], r["hybrid_distill"]
        d3["bias"][str(bias)] = {"tool_oracle_distill": h, "hybrid_distill": j}
        print(f"D3 bias={bias:.2f} tool acc={h['accuracy']:.3f} "
              f"cost×={h['cost_ratio_vs_strong']:.3f} ok={h['cost_feasible']} | "
              f"hybrid acc={j['accuracy']:.3f} cost×={j['cost_ratio_vs_strong']:.3f} "
              f"ok={j['cost_feasible']}")
    for noise in (0.11, 0.25, 0.50, 1.00):
        r = run_all(b, p, conf_noise=noise)
        h, j = r["tool_oracle_distill"], r["hybrid_distill"]
        d3["noise"][str(noise)] = {"tool_oracle_distill": h, "hybrid_distill": j}
        print(f"D3 noise={noise:.2f} tool acc={h['accuracy']:.3f} "
              f"cost×={h['cost_ratio_vs_strong']:.3f} ok={h['cost_feasible']} | "
              f"hybrid acc={j['accuracy']:.3f} cost×={j['cost_ratio_vs_strong']:.3f} "
              f"ok={j['cost_feasible']}")

    d4 = {}
    for r_price in (0.03, 0.08, 0.15, 0.30, 0.50, 1.00):
        r = run_all(b, p, r_price=r_price)
        h = r["tool_oracle_distill"]
        d4[str(r_price)] = h
        print(f"D4 r={r_price:.2f} acc={h['accuracy']:.3f} "
              f"cost×={h['cost_ratio_vs_strong']:.3f} ok={h['cost_feasible']}")

    # 15-seed robustness under a realistic overconfidence setting
    d5 = []
    for i in range(15):
        seed = 20261225 + i
        r = run_all(bank(seed), p, seed=seed, bias=0.20, conf_noise=0.25)
        h, j, s = r["tool_oracle_distill"], r["hybrid_distill"], r["direct_strong"]
        d5.append({"seed": seed, "accuracy": h["accuracy"],
                   "strong_accuracy": s["accuracy"],
                   "cost_ratio": h["cost_ratio_vs_strong"],
                   "feasible": h["cost_feasible"],
                   "hybrid_accuracy": j["accuracy"],
                   "hybrid_cost_ratio": j["cost_ratio_vs_strong"],
                   "hybrid_feasible": j["cost_feasible"]})
    wins = sum(1 for x in d5 if x["feasible"])
    hwins = sum(1 for x in d5 if x["hybrid_feasible"])
    print(f"D5 15-seed (bias=0.20, noise=0.25): tool acc="
          f"{sum(x['accuracy'] for x in d5)/15:.4f} cost×="
          f"{sum(x['cost_ratio'] for x in d5)/15:.3f} feasible={wins}/15 | "
          f"hybrid acc={sum(x['hybrid_accuracy'] for x in d5)/15:.4f} "
          f"cost×={sum(x['hybrid_cost_ratio'] for x in d5)/15:.3f} feasible={hwins}/15")

    # D6: can confidence cheaply gate the short judge without inheriting
    # miscalibration?  Sweep the gate threshold, then 15-seed at a fixed
    # prior threshold (0.80) under miscalibration.
    d6 = {"threshold_sweep": {}, "multiseed_miscalibrated": {}}
    for bias in (0.0, 0.20):
        for thr in (0.50, 0.65, 0.80, 0.90, 1.01):
            r = run_all(b, method_params(n_samples=4, conf_thr=thr), bias=bias)
            a = r["adaptive_judge_distill"]
            d6["threshold_sweep"][f"bias={bias}_thr={thr}"] = a
            print(f"D6 bias={bias:.2f} thr={thr:.2f} adaptive acc={a['accuracy']:.3f} "
                  f"cost×={a['cost_ratio_vs_strong']:.3f} "
                  f"judge_call={a['judge_call_rate']:.2f} ok={a['cost_feasible']}")
    d6_rows = []
    for i in range(15):
        seed = 20261225 + i
        r = run_all(bank(seed), method_params(n_samples=4, conf_thr=0.80),
                    seed=seed, bias=0.20, conf_noise=0.25)
        a, s = r["adaptive_judge_distill"], r["direct_strong"]
        d6_rows.append({"seed": seed, "accuracy": a["accuracy"],
                        "strong_accuracy": s["accuracy"],
                        "cost_ratio": a["cost_ratio_vs_strong"],
                        "feasible": a["cost_feasible"]})
    d6["multiseed_miscalibrated"] = {
        "rows": d6_rows, "feasible_count": sum(1 for x in d6_rows if x["feasible"]),
        "n_seeds": len(d6_rows),
        "mean_accuracy": round(sum(x["accuracy"] for x in d6_rows) / len(d6_rows), 4),
        "mean_cost_ratio": round(sum(x["cost_ratio"] for x in d6_rows) / len(d6_rows), 4),
    }
    print(f"D6 15-seed adaptive (thr=0.80, bias=0.20, noise=0.25): "
          f"acc={d6['multiseed_miscalibrated']['mean_accuracy']:.4f} "
          f"cost×={d6['multiseed_miscalibrated']['mean_cost_ratio']:.3f} "
          f"feasible={d6['multiseed_miscalibrated']['feasible_count']}/15")

    out = {
        "claim": "Zero-judge deployable ceiling under confidence miscalibration.",
        "D1_comparison": d1,
        "D2_threshold_by_samples": d2,
        "D3_confidence_miscalibration": d3,
        "D4_price_ratio": d4,
        "D6_confidence_gated_judge": d6,
        "D5_multiseed_miscalibrated": {
            "rows": d5, "feasible_count": wins,
            "hybrid_feasible_count": hwins, "n_seeds": len(d5),
            "mean_accuracy": round(sum(x["accuracy"] for x in d5) / len(d5), 4),
            "mean_strong_accuracy": round(sum(x["strong_accuracy"] for x in d5) / len(d5), 4),
            "mean_cost_ratio": round(sum(x["cost_ratio"] for x in d5) / len(d5), 4),
            "mean_hybrid_accuracy": round(sum(x["hybrid_accuracy"] for x in d5) / len(d5), 4),
            "mean_hybrid_cost_ratio": round(sum(x["hybrid_cost_ratio"] for x in d5) / len(d5), 4),
        },
        "meta_critique": (
            "ToolOracleDistill's apparent superiority over hybrid_distill is "
            "driven by simulated weak confidence being a near-calibrated proxy "
            "for p_correct.  Real small models are often overconfident; D3 "
            "prices out that assumption.  The calculator oracle covers only "
            "prompts with an extractable expression, so the remaining items "
            "still rely on confidence routing or a frontier fallback."
        ),
    }
    path = ROOT / "results" / "deployable_ceiling.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
