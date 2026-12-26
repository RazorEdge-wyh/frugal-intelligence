"""Second-order falsification of cost-dominated external distillation.

The previous experiment's "short frontier judge" read ``task.answer`` directly
to compute ``is_correct`` before adding noise.  That is a ground-truth leak:
no deployed judge has access to the gold answer.  This audit separates three
questions that were previously conflated:

  J0  How much of the reported gain was an artefact of the leak?
  J1  What is the judge's capability-vs-token-cost frontier?
  J2  How much does correlated weak sampling erode Best-of-N?
  J3  How sensitive is the result to n_samples and to the price ratio r?
  J4  Which stratum of tasks admits a genuinely cheap, leak-free verifier?

All numbers are mechanistic-simulation evidence.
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

DEV = split_tasks("dev")
TEST = split_tasks("test")
FROZEN = json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))
TEACHER_IN = 140
TEACHER_OUT = 24
EPS = 0.05
N_USES = 60
METHODS = [
    "direct_strong", "exo", "offline_distill",
    "online_teacher_verify", "hybrid_distill",
]


def bank_for(seed: int) -> DistillateBank:
    r = build_runner(ExperimentConfig(seed=seed))
    return DistillateBank.build([t.prompt for t in DEV], r.strong)


def judge_params(
    mode: str,
    *,
    n_samples: int = 6,
    capability: float = 1.0,
    output_scale: float = 1.0,
    fallback: bool = True,
) -> dict:
    base = {
        "n_samples": n_samples,
        "teacher_input_tokens": TEACHER_IN,
        "teacher_output_tokens": TEACHER_OUT,
        "judge_mode": mode,
        "judge_capability": capability,
        "judge_output_scale": output_scale,
    }
    return {
        "exo": dict(FROZEN),
        "offline_distill": {},
        "online_teacher_verify": dict(base),
        "hybrid_distill": {**base, "teacher_fallback": fallback},
    }


def run_suite(
    bank: DistillateBank,
    params: dict,
    *,
    seed: int = 20261225,
    sample_rho: float = 0.0,
    weak_price_ratio: float | None = None,
    tasks: list | None = None,
) -> dict:
    cfg = ExperimentConfig(
        seed=seed, distillate_bank=bank, distill_n_uses=N_USES,
        sample_rho=sample_rho, method_params=params,
    )
    if weak_price_ratio is not None:
        sp = cfg.strong_profile.price
        cfg.weak_profile.price = TaskPrice(
            input_per_m=sp.input_per_m * weak_price_ratio,
            output_per_m=sp.output_per_m * weak_price_ratio,
            cached_input_per_m=sp.cached_input_per_m * weak_price_ratio,
        )
    r = build_runner(cfg)
    by = r.run_all(METHODS, tasks or TEST)
    strong = by["direct_strong"]
    s_acc = sum(x.correct for x in strong) / len(strong)
    s_tok = sum(x.usage.total for x in strong) / len(strong)
    s_cost = sum(x.meta["cost_usd"] for x in strong) / len(strong)
    out = {
        "strong_accuracy": round(s_acc, 4),
        "strong_tokens": round(s_tok, 1),
        "strong_cost": s_cost,
        "methods": {},
    }
    for name, rs in by.items():
        acc = sum(x.correct for x in rs) / len(rs)
        tok = sum(x.usage.total for x in rs) / len(rs)
        cost = sum(x.meta["cost_usd_allin"] for x in rs) / len(rs)
        out["methods"][name] = {
            "accuracy": round(acc, 4),
            "mean_tokens": round(tok, 1),
            "cost_ratio_vs_strong": round(cost / s_cost, 4),
            "token_ratio_vs_strong": round(tok / s_tok, 4),
            "cost_feasible": acc >= s_acc - EPS and cost < s_cost,
        }
    return out


def judge_confusion(runner, mode: str, capability: float = 1.0) -> dict:
    """Measure judge sensitivity/specificity on the test set."""
    from frugal.accounting import TokenLedger
    tp = fp = tn = fn = 0
    for t in TEST:
        # Correct candidate vs a deterministic distractor.
        good = t.answer
        bad = runner.strong._distractor(t, runner.strong._rng(f"conf:{t.id}"), 0)
        for cand, is_good in ((good, True), (bad, False)):
            ok, _ = runner.strong.verify(
                cand, t, TokenLedger(price=runner.strong.price),
                meta={
                    "teacher": True, "teacher_input_tokens": TEACHER_IN,
                    "teacher_output_tokens": TEACHER_OUT,
                    "judge_mode": mode, "judge_capability": capability,
                    "attempt": 0,
                },
            )
            if is_good and ok:
                tp += 1
            elif is_good and not ok:
                fn += 1
            elif not is_good and ok:
                fp += 1
            else:
                tn += 1
    return {
        "sensitivity": round(tp / max(1, tp + fn), 4),
        "specificity": round(tn / max(1, tn + fp), 4),
        "false_reject_rate": round(fn / max(1, tp + fn), 4),
        "false_accept_rate": round(fp / max(1, tn + fp), 4),
    }


def main() -> None:
    bank = bank_for(20261225)
    r0 = build_runner(ExperimentConfig())

    # J0: leakage vs deployable blind judges
    j0 = {}
    for mode in ("oracle_leaky", "blind_short", "blind_compare"):
        j0[mode] = {
            "confusion": judge_confusion(r0, mode),
            "suite": run_suite(bank, judge_params(mode)),
        }
        h = j0[mode]["suite"]["methods"]["hybrid_distill"]
        print(f"J0 {mode:14} acc={h['accuracy']:.3f} tok={h['mean_tokens']:6.1f} "
              f"cost×={h['cost_ratio_vs_strong']:.3f} ok={h['cost_feasible']} "
              f"sens={j0[mode]['confusion']['sensitivity']:.3f} "
              f"spec={j0[mode]['confusion']['specificity']:.3f}")

    # J1: judge capability vs token cost frontier
    j1 = {"short_judge_capability_sweep": {}, "compare_judge_output_sweep": {}}
    for cap in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0):
        s = run_suite(bank, judge_params("blind_short", capability=cap))
        h = s["methods"]["hybrid_distill"]
        j1["short_judge_capability_sweep"][str(cap)] = {
            "confusion": judge_confusion(r0, "blind_short", capability=cap),
            "hybrid": h,
        }
        print(f"J1 short cap={cap:.1f} acc={h['accuracy']:.3f} cost×={h['cost_ratio_vs_strong']:.3f} "
              f"ok={h['cost_feasible']}")
    for scale in (1.0, 0.7, 0.5, 0.3):
        s = run_suite(bank, judge_params("blind_compare", output_scale=scale))
        h = s["methods"]["hybrid_distill"]
        j1["compare_judge_output_sweep"][str(scale)] = h
        print(f"J1 compare out×={scale:.1f} acc={h['accuracy']:.3f} "
              f"cost×={h['cost_ratio_vs_strong']:.3f} ok={h['cost_feasible']}")

    # J2: correlated weak sampling
    j2 = {}
    for rho in (0.0, 0.3, 0.6, 0.9, 1.0):
        row = {}
        for mode in ("oracle_leaky", "blind_short"):
            s = run_suite(bank, judge_params(mode), sample_rho=rho)
            row[mode] = s["methods"]["hybrid_distill"]
        j2[str(rho)] = row
        b = row["blind_short"]
        print(f"J2 sample_rho={rho:.1f} blind_short acc={b['accuracy']:.3f} "
              f"cost×={b['cost_ratio_vs_strong']:.3f} ok={b['cost_feasible']}")

    # J3: n_samples and price ratio under the deployable blind judge
    j3 = {"n_samples": {}, "price_ratio": {}}
    for n in (1, 2, 4, 6, 10, 16):
        s = run_suite(bank, judge_params("blind_short", n_samples=n))
        j3["n_samples"][str(n)] = s["methods"]["hybrid_distill"]
        h = j3["n_samples"][str(n)]
        print(f"J3 n={n:2d} acc={h['accuracy']:.3f} tok={h['mean_tokens']:6.1f} "
              f"cost×={h['cost_ratio_vs_strong']:.3f} ok={h['cost_feasible']}")
    for r in (0.03, 0.08, 0.15, 0.30, 0.50, 1.00):
        s = run_suite(bank, judge_params("blind_short"), weak_price_ratio=r)
        j3["price_ratio"][str(r)] = {
            "hybrid_distill": s["methods"]["hybrid_distill"],
            "exo": s["methods"]["exo"],
        }
        h = j3["price_ratio"][str(r)]["hybrid_distill"]
        print(f"J3 r={r:.2f} acc={h['accuracy']:.3f} cost×={h['cost_ratio_vs_strong']:.3f} "
              f"ok={h['cost_feasible']}")

    # J4: verifiability stratification
    verifiable = [t for t in TEST if t.gold_expr]
    unverifiable = [t for t in TEST if not t.gold_expr]
    j4 = {
        "n_verifiable": len(verifiable),
        "n_unverifiable": len(unverifiable),
        "verifiable": run_suite(bank, judge_params("blind_short"), tasks=verifiable),
        "unverifiable": run_suite(bank, judge_params("blind_short"), tasks=unverifiable),
    }
    for k, n in (("verifiable", len(verifiable)), ("unverifiable", len(unverifiable))):
        h = j4[k]["methods"]["hybrid_distill"]
        print(f"J4 {k:13} n={n} "
              f"acc={h['accuracy']:.3f} strong={j4[k]['strong_accuracy']:.3f} "
              f"cost×={h['cost_ratio_vs_strong']:.3f} ok={h['cost_feasible']}")

    # J5: 15-seed robustness under deployable blind_short
    j5 = []
    for i in range(15):
        seed = 20261225 + i
        s = run_suite(bank_for(seed), judge_params("blind_short"), seed=seed)
        h = s["methods"]["hybrid_distill"]
        j5.append({
            "seed": seed, "accuracy": h["accuracy"],
            "strong_accuracy": s["strong_accuracy"],
            "cost_ratio": h["cost_ratio_vs_strong"],
            "cost_feasible": h["cost_feasible"],
        })
    wins = sum(1 for x in j5 if x["cost_feasible"])
    mean_acc = sum(x["accuracy"] for x in j5) / len(j5)
    mean_strong = sum(x["strong_accuracy"] for x in j5) / len(j5)
    mean_cost = sum(x["cost_ratio"] for x in j5) / len(j5)
    print(f"J5 15-seed blind_short: acc={mean_acc:.4f} vs strong={mean_strong:.4f} "
          f"cost×={mean_cost:.3f} feasible={wins}/15")

    out = {
        "claim": "Auditing ground-truth leakage in the short frontier judge.",
        "J0_leakage_vs_blind": j0,
        "J1_capability_cost_frontier": j1,
        "J2_correlated_sampling": j2,
        "J3_samples_and_price": j3,
        "J4_verifiability_strata": j4,
        "J5_multiseed_blind_short": {
            "rows": j5, "mean_accuracy": round(mean_acc, 4),
            "mean_strong_accuracy": round(mean_strong, 4),
            "mean_cost_ratio": round(mean_cost, 4),
            "cost_feasible_count": wins, "n_seeds": len(j5),
        },
        "meta_critique": (
            "blind_short remains optimistic: its latent judge_solved draw is "
            "independent of the 24 output tokens actually emitted, so it still "
            "credits the judge with solving the problem 'for free' inside its "
            "hidden states.  J1's capability sweep prices out this optimism, "
            "while blind_compare prices the honest solve-and-compare protocol. "
            "Neither mode reads task.answer in its verdict."
        ),
    }
    path = ROOT / "results" / "judge_leakage_audit.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
