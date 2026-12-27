"""Literature-anchored calibration and a Weaver-style cheap student verifier.

Anchors (verified primary sources, 2026-12-26):
  * Singhi et al., COLM 2025, arXiv:2504.01005 — compute-matched SC vs GenRM:
    GenRM needs up to 8x compute to match SC; S_opt ~ C^0.57, V_opt ~ C^0.39.
  * Zhou et al., ICLR 2026, arXiv:2509.17995 ("Variation in Verification") —
    verification ability correlates with the verifier's own solving ability;
    weak generators' errors are easier to detect; Gemma2-9B/27B gap shrinks 75.7%.
  * Zheng et al., ACL 2025, arXiv:2412.06559 (ProcessBench) — prompted general
    critics outperform trained PRMs; correct final answers still contain process
    errors (18.8% MATH, 51.8% Omni-MATH).
  * Saad-Falcon et al., NeurIPS 2025, arXiv:2506.18203 (Weaver) — weighted
    weak-verifier ensemble distilled into a 400M cross-encoder retaining ~98.7%
    of ensemble quality at ~99.97% lower verification FLOPs.

Sections:
  L1 price-weighted verification ratio kappa and sample-count economics;
  L2 Weaver-style DistilledVerifierDistill (Theorem 12) and amortisation;
  L3 ProcessBench-style process-error sensitivity proxy;
  L4 construct validation of the "weak errors are easier to detect" anchor.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import build_runner, split_tasks
from frugal.accounting import TokenLedger
from frugal.distillation import DistillateBank, VerifierBank
from frugal.eval.runner import ExperimentConfig
from frugal.providers.simulated import SimulatedProvider
from frugal.types import Price

DEV, TEST = split_tasks("dev"), split_tasks("test")
EPS = 0.05


def bank(seed: int) -> DistillateBank:
    return DistillateBank.build([t.prompt for t in DEV], build_runner(ExperimentConfig(seed=seed)).strong,
                                build_mode="per_card")


def vbank(seed: int, reliability: float, pairs: int = 2) -> VerifierBank:
    return VerifierBank.build([t.prompt for t in DEV],
                              build_runner(ExperimentConfig(seed=seed)).strong,
                              pairs_per_prompt=pairs, student_reliability=reliability)


def run_method(cfg: ExperimentConfig, names: list[str]) -> dict:
    rows = build_runner(cfg).run_all(names, TEST)
    p_l, p_h = cfg.weak_profile.price, cfg.strong_profile.price

    out = {}
    for name, rs in rows.items():
        n = len(rs)
        def usd(stage: str, price) -> float:
            return sum(
                sum(price.usd(e.tokens // 4, e.tokens - e.tokens // 4)
                    for e in x.events if e.stage == stage)
                for x in rs
            ) / n
        out[name] = {
            "accuracy": round(sum(x.correct for x in rs) / n, 4),
            "mean_tokens": round(sum(x.usage.total for x in rs) / n, 1),
            "cost": sum(x.meta["cost_usd_allin"] for x in rs) / n,
            "judge_usd": round(usd("teacher_verify", p_h), 8),
            "student_usd": round(usd("student_verify", p_l), 8),
            "fallback_usd": round(usd("teacher_fallback", p_h), 8),
            "amortized_usd": sum(x.meta["amortized_usd"] for x in rs) / n,
            "fallback_rate": round(sum(
                any(e.stage == "teacher_fallback" for e in x.events) for x in rs) / n, 4),
        }
    s = out["direct_strong"]
    s_cost = s["cost"]
    for v in out.values():
        v["cost_ratio_vs_strong"] = round(v["cost"] / s_cost, 4)
        v["cost_feasible"] = v["accuracy"] >= s["accuracy"] - EPS and v["cost"] < s_cost
        v.pop("cost")
    return out


def l1_price_weighted_ratio() -> dict:
    """kappa = Cost(one judge call) / Cost(one weak sample), and vs frontier solve."""
    cfg = ExperimentConfig()
    p_l, p_h = cfg.weak_profile.price, cfg.strong_profile.price
    weak_sample = p_l.usd(110, 26)
    judge_call = p_h.usd(140, 24)
    frontier_solve = p_h.usd(45, 279)
    out = {
        "weak_sample_usd": round(weak_sample, 8),
        "frontier_judge_usd": round(judge_call, 8),
        "frontier_solve_usd": round(frontier_solve, 8),
        "kappa_judge_over_weak_sample": round(judge_call / weak_sample, 2),
        "judge_over_frontier_solve": round(judge_call / frontier_solve, 4),
        "interpretation": (
            "Under r=0.04, one frontier judge call costs ~31 cheap weak samples, "
            "but only ~0.203 of a full frontier solve.  The economic lever is NOT "
            "'verification is cheaper than generation' in token terms; it is "
            "price arbitrage plus a ~4.9x cheaper frontier verdict than a full "
            "frontier generation.  This reconciles our result with Singhi et al. "
            "(COLM 2025), whose same-model GenRM has lambda >> 1 and therefore "
            "loses to self-consistency at low budgets."
        ),
    }
    # Sample count sweep with decomposition of frontier spend.
    sweep = {}
    b = bank(20261225)
    for n in (1, 2, 4, 6, 10):
        cfg = ExperimentConfig(distillate_bank=b, distill_n_uses=60, method_params={
            "hybrid_distill": {
                "n_samples": n, "teacher_input_tokens": 140, "teacher_output_tokens": 24,
                "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
                "teacher_fallback": True,
            }
        })
        r = run_method(cfg, ["direct_strong", "hybrid_distill"])["hybrid_distill"]
        sweep[str(n)] = r
        print(f"L1 n={n:2d} acc={r['accuracy']:.3f} cost×={r['cost_ratio_vs_strong']:.3f} "
              f"judge=${r['judge_usd']:.6f} fallback=${r['fallback_usd']:.6f} "
              f"fb_rate={r['fallback_rate']:.2f}")
    out["sample_count_decomposition"] = sweep
    return out


def l2_student_verifier() -> dict:
    """Weaver-style cheap student verifier removes the frontier-price floor."""
    grid = {}
    for rel in (0.50, 0.70, 0.85, 0.987):
        for alpha in (0.0, 0.25, 0.50, 0.75):
            vb = vbank(20261225, rel)
            cfg = ExperimentConfig(seed=20261225, distillate_bank=bank(20261225),
                                   verifier_bank=vb, distill_n_uses=60,
                                   method_params={"distilled_verifier_distill": {
                                       "n_samples": 4, "judge_compute_alpha": alpha,
                                       "teacher_input_tokens": 140, "teacher_output_tokens": 24,
                                   }})
            r = run_method(cfg, ["direct_strong", "distilled_verifier_distill"])
            s, d = r["direct_strong"], r["distilled_verifier_distill"]
            grid[f"rel={rel}_alpha={alpha}"] = d
            print(f"L2 rel={rel:.3f} alpha={alpha:.2f} acc={d['accuracy']:.3f} "
                  f"cost×={d['cost_ratio_vs_strong']:.3f} fb={d['fallback_rate']:.2f} "
                  f"ok={d['cost_feasible']}")
    # Amortisation N at Weaver-like reliability.
    amort = {}
    vb = vbank(20261225, 0.987)
    for n_uses in (1, 10, 60, 600, 6000):
        cfg = ExperimentConfig(seed=20261225, distillate_bank=bank(20261225),
                               verifier_bank=vb, distill_n_uses=n_uses,
                               method_params={"distilled_verifier_distill": {
                                   "n_samples": 4, "judge_compute_alpha": 0.25,
                               }})
        r = run_method(cfg, ["direct_strong", "distilled_verifier_distill"])
        d = r["distilled_verifier_distill"]
        amort[str(n_uses)] = d
        print(f"L2 N={n_uses:4d} acc={d['accuracy']:.3f} cost×={d['cost_ratio_vs_strong']:.3f} "
              f"amort=${d['amortized_usd']:.7f} ok={d['cost_feasible']}")
    # Price-ratio robustness of the cheap student verifier vs frontier judge.
    r_sweep = {}
    vb = vbank(20261225, 0.987)
    for r_price in (0.02, 0.04, 0.15, 0.30, 0.50, 1.00):
        cfg = ExperimentConfig(seed=20261225, distillate_bank=bank(20261225),
                               verifier_bank=vb, distill_n_uses=600,
                               method_params={"distilled_verifier_distill": {
                                   "n_samples": 4, "judge_compute_alpha": 0.25,
                               }, "hybrid_distill": {
                                   "n_samples": 6, "judge_mode": "blind_coupled",
                                   "judge_compute_alpha": 0.25, "teacher_fallback": True,
                               }})
        sp = cfg.strong_profile.price
        cfg.weak_profile.price = Price(
            input_per_m=sp.input_per_m * r_price,
            output_per_m=sp.output_per_m * r_price,
            cached_input_per_m=sp.cached_input_per_m * r_price,
        )
        out = run_method(cfg, ["direct_strong", "distilled_verifier_distill", "hybrid_distill"])
        r_sweep[str(r_price)] = {
            "student": out["distilled_verifier_distill"],
            "frontier_judge": out["hybrid_distill"],
        }
        print(f"L2 r={r_price:.2f} student cost×={out['distilled_verifier_distill']['cost_ratio_vs_strong']:.3f} "
              f"frontier-judge cost×={out['hybrid_distill']['cost_ratio_vs_strong']:.3f}")
    # 15-seed at Weaver-like reliability, N=60 and N=600.
    seeds = {}
    for n_uses in (60, 600):
        rows = []
        for i in range(15):
            seed = 20261225 + i
            vb_i = vbank(seed, 0.987)
            cfg = ExperimentConfig(seed=seed, distillate_bank=bank(seed),
                                   verifier_bank=vb_i, distill_n_uses=n_uses,
                                   method_params={"distilled_verifier_distill": {
                                       "n_samples": 4, "judge_compute_alpha": 0.25,
                                   }, "hybrid_distill": {
                                       "n_samples": 6, "judge_mode": "blind_coupled",
                                       "judge_compute_alpha": 0.25, "teacher_fallback": True,
                                   }})
            o = run_method(cfg, ["direct_strong", "distilled_verifier_distill", "hybrid_distill"])
            rows.append({k: o[k] for k in o})
        seeds[str(n_uses)] = {
            "student_mean_accuracy": round(sum(x["distilled_verifier_distill"]["accuracy"] for x in rows) / 15, 4),
            "student_mean_cost_ratio": round(sum(x["distilled_verifier_distill"]["cost_ratio_vs_strong"] for x in rows) / 15, 4),
            "student_feasible": sum(x["distilled_verifier_distill"]["cost_feasible"] for x in rows),
            "frontier_judge_mean_accuracy": round(sum(x["hybrid_distill"]["accuracy"] for x in rows) / 15, 4),
            "frontier_judge_mean_cost_ratio": round(sum(x["hybrid_distill"]["cost_ratio_vs_strong"] for x in rows) / 15, 4),
            "frontier_judge_feasible": sum(x["hybrid_distill"]["cost_feasible"] for x in rows),
            "n_seeds": 15,
        }
        print("L2 15seed N=", n_uses, seeds[str(n_uses)])
    return {"reliability_by_alpha": grid, "amortisation": amort,
            "price_ratio": r_sweep, "multiseed": seeds}


def l3_process_error_proxy() -> dict:
    """Conservative proxy for ProcessBench's correct-answer/process error rate.

    We scale judge_capability by (1 - p_proc).  This is conservative because it
    also reduces false accepts; it is a sensitivity probe, not a measurement of
    process verification on our final-answer-only benchmark.
    """
    out = {}
    b = bank(20261225)
    for p_proc, label in ((0.0, "ideal_final_answer_only"),
                          (0.188, "MATH_process_error_rate"),
                          (0.351, "midpoint"),
                          (0.518, "OmniMATH_process_error_rate")):
        cap = 1.0 - p_proc
        cfg = ExperimentConfig(distillate_bank=b, distill_n_uses=60, method_params={
            "hybrid_distill": {
                "n_samples": 6, "teacher_input_tokens": 140, "teacher_output_tokens": 24,
                "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
                "judge_capability": cap, "teacher_fallback": True,
            }
        })
        r = run_method(cfg, ["direct_strong", "hybrid_distill"])["hybrid_distill"]
        out[label] = {"p_proc": p_proc, **r}
        print(f"L3 p_proc={p_proc:.3f} acc={r['accuracy']:.3f} cost×={r['cost_ratio_vs_strong']:.3f} "
              f"ok={r['cost_feasible']}")
    return out


def l4_weak_error_detectability() -> dict:
    """Construct check of Zhou et al. (ICLR 2026): weak errors easier to detect."""
    cfg = ExperimentConfig()
    strong = SimulatedProvider(cfg.strong_profile, seed=cfg.seed)
    out = {}
    for judge_cap in (0.6, 1.0):
        weak_fp = strong_fp = weak_n = strong_n = 0
        for t in TEST:
            led = TokenLedger(price=cfg.strong_profile.price)
            meta = {"teacher": True, "judge_mode": "blind_coupled",
                    "judge_compute_alpha": 0.25, "judge_capability": judge_cap,
                    "teacher_input_tokens": 140, "teacher_output_tokens": 24}
            # Weak-tier-style distractor vs strong-tier-style distractor.
            w_bad = strong._distractor(t, strong._rng(f"l4w:{t.id}"), 0)
            s_bad = strong._distractor(t, strong._rng(f"l4s:{t.id}"), 7)
            if w_bad != t.answer:
                weak_n += 1
                weak_fp += int(strong.verify(w_bad, t, led, meta={**meta, "attempt": 0})[0])
            if s_bad != t.answer:
                strong_n += 1
                strong_fp += int(strong.verify(s_bad, t, led, meta={**meta, "attempt": 7})[0])
        out[str(judge_cap)] = {
            "weak_distractor_false_accept": round(weak_fp / max(1, weak_n), 4),
            "strong_distractor_false_accept": round(strong_fp / max(1, strong_n), 4),
        }
    return out


def main() -> None:
    l1 = l1_price_weighted_ratio()
    l2 = l2_student_verifier()
    l3 = l3_process_error_proxy()
    l4 = l4_weak_error_detectability()
    out = {
        "claim": "Literature-anchored calibration and Weaver-style cheap student verifier (Theorem 12)",
        "anchors": [
            "Singhi et al., COLM 2025, arXiv:2504.01005",
            "Zhou et al., ICLR 2026, arXiv:2509.17995",
            "Zheng et al., ACL 2025, arXiv:2412.06559",
            "Saad-Falcon et al., NeurIPS 2025, arXiv:2506.18203",
        ],
        "L1_price_weighted_verification": l1,
        "L2_student_verifier": l2,
        "L3_process_error_proxy": l3,
        "L4_weak_error_detectability": l4,
        "meta_critique": (
            "Our earlier claim that verification is cheaper than generation "
            "conflated token counts with dollars: under r=0.04 one frontier "
            "judge call costs ~31 weak samples, and is economic only because it "
            "costs ~0.19 of a full frontier solve.  A Weaver-style distilled "
            "student verifier removes the frontier-price floor of Theorem 9, "
            "but trades it for offline build amortisation and student "
            "reliability; our student's capability is a world parameter, not "
            "trained weights.  ProcessBench's process-error rate cannot be "
            "measured on this final-answer benchmark and is only probed as a "
            "conservative capability discount."
        ),
    }
    path = ROOT / "results" / "literature_anchored_audit.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
