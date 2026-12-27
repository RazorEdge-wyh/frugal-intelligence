"""Third-order judge audit: latent-oracle leak and compute-coupled blind verdicts.

J4 finding
----------
``blind_short`` (introduced in the second-order audit) never receives
``task.answer`` as an argument, but its verdict *probability* is conditioned on
``is_correct = extracted == task.answer``.  That is a latent-oracle gate, not a
deployable blind verifier: the judge is assumed to be able to recognise
correctness whenever its attention gate opens.  This script isolates that
assumption, replaces it with a genuinely gold-free agreement verdict
(``blind_coupled``), and prices out judge compute (Theorem 10).

Theorem 10 (honest blind agreement judge)
-----------------------------------------
Let an honest judge answer the item itself within ``t_out`` tokens, with

    p_J(x) = kappa * (t_out / T_H^out(x)) ** alpha * p_H(x),

where ``kappa = judge_capability`` and ``alpha >= 0`` is the compute-returns
exponent (0 = verifier-adapted O(1) discrimination, 1 = linear in full-solve
output tokens).  It accepts a weak candidate iff its own answer agrees.  With
``n`` conditional weak samples of single-sample success ``p_L'``, the
acceptance probability is at most ``1 - (1 - p_J p_L') ** n <= n p_J p_L'``,
while frontier-priced judge spend grows linearly in ``n``.  Cost dominance
therefore requires

    kappa * (t_out / T_H^out)^alpha * p_H * p_L' * n
        > [n (t_in + t_out) + r n T_L + B/N] / T_H,

and because acceptance is concave in ``n`` while judge spend is linear,
increasing ``n`` cannot improve cost dominance once ``p_J p_L'`` is fixed.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import build_runner, split_tasks
from frugal.accounting import TokenLedger
from frugal.distillation import DistillateBank
from frugal.eval.runner import ExperimentConfig
from frugal.providers.simulated import SimulatedProvider
from frugal.types import Price

DEV, TEST = split_tasks("dev"), split_tasks("test")
N_USES, EPS = 60, 0.05
T_IN, T_OUT = 140, 24
R_PRICE = 0.04


def bank(seed: int = 20261225) -> DistillateBank:
    r = build_runner(ExperimentConfig(seed=seed))
    return DistillateBank.build([t.prompt for t in DEV], r.strong, build_mode="per_card")


def params(mode: str, *, alpha: float = 0.0, t_in: int = T_IN, t_out: int = T_OUT,
           n_samples: int = 6, cap: float = 1.0, r_price: float | None = None) -> dict:
    hy = {
        "n_samples": n_samples,
        "teacher_input_tokens": t_in,
        "teacher_output_tokens": t_out,
        "judge_mode": mode,
        "judge_compute_alpha": alpha,
        "judge_capability": cap,
        "teacher_fallback": True,
    }
    out = {"hybrid_distill": hy}
    if r_price is not None:
        return out, r_price
    return out


def evaluate(p: dict, *, seed: int = 20261225, b: DistillateBank | None = None,
             r_price: float | None = None, tasks: list | None = None):
    b = b or bank(seed)
    cfg = ExperimentConfig(seed=seed, distillate_bank=b, distill_n_uses=N_USES, method_params=p)
    if r_price is not None:
        sp = cfg.strong_profile.price
        cfg.weak_profile.price = Price(
            input_per_m=sp.input_per_m * r_price,
            output_per_m=sp.output_per_m * r_price,
            cached_input_per_m=sp.cached_input_per_m * r_price,
        )
    rows = build_runner(cfg).run_all(["direct_strong", "hybrid_distill"], tasks or TEST)
    out = {}
    for name, rs in rows.items():
        n = len(rs)
        out[name] = {
            "accuracy": round(sum(x.correct for x in rs) / n, 4),
            "mean_tokens": round(sum(x.usage.total for x in rs) / n, 1),
            "cost": sum(x.meta["cost_usd_allin"] for x in rs) / n,
            "judge_call_rate": round(sum(
                any(e.stage == "teacher_verify" for e in x.events) for x in rs) / n, 4),
            "fallback_rate": round(sum(
                any(e.stage == "teacher_fallback" for e in x.events) for x in rs) / n, 4),
        }
    s_acc, s_cost = out["direct_strong"]["accuracy"], out["direct_strong"]["cost"]
    for v in out.values():
        v["cost_ratio_vs_strong"] = round(v["cost"] / s_cost, 4)
        v["cost_feasible"] = v["accuracy"] >= s_acc - EPS and v["cost"] < s_cost
        v.pop("cost")
    return out


def j4_latent_oracle_isolation() -> dict:
    """Separate the latent-oracle gate from an honest blind agreement verdict."""
    cfg = ExperimentConfig()
    judge = SimulatedProvider(cfg.strong_profile, seed=cfg.seed)
    modes = ("oracle_leaky", "blind_short", "blind_coupled", "blind_compare")
    def _numeric(ans: str) -> bool:
        try:
            float(ans.replace(",", ""))
            return True
        except ValueError:
            return False

    mc = [t for t in TEST if _numeric(t.answer)]
    other = [t for t in TEST if not _numeric(t.answer)]
    stats = {}
    for mode in modes:
        entry = {}
        for name, subset in (("all", TEST), ("numeric", mc), ("text", other)):
            tp = fp = 0
            for t in subset:
                led = TokenLedger(price=judge.price)
                meta = {
                    "teacher": True, "judge_mode": mode,
                    "teacher_input_tokens": T_IN, "teacher_output_tokens": T_OUT,
                    "judge_compute_alpha": 0.0, "judge_capability": 1.0,
                }
                ok, _ = judge.verify(t.answer, t, led, meta=meta)
                tp += int(ok)
                wrong = judge._distractor(t, judge._rng(f"audit:{t.id}"), 0)
                ok_w, _ = judge.verify(wrong, t, led, meta=meta)
                fp += int(ok_w)
            entry[name] = {
                "sensitivity": round(tp / len(subset), 4),
                "false_accept_on_wrong": round(fp / len(subset), 4),
            }
        stats[mode] = entry
    # Zero capability must reject all correct candidates for blind modes.
    zero_cap = {}
    for mode in ("blind_short", "blind_coupled", "blind_compare"):
        zero_cap[mode] = sum(int(judge.verify(
            t.answer, t, TokenLedger(price=judge.price),
            meta={"teacher": True, "judge_mode": mode, "judge_capability": 0.0},
        )[0]) for t in TEST)
    # Compute invariance: blind_short ignores t_out while blind_coupled obeys alpha.
    invariance = {}
    for mode in ("blind_short", "blind_coupled"):
        invariance[mode] = {}
        for alpha in (0.0, 1.0):
            invariance[mode][str(alpha)] = round(sum(int(judge.verify(
                t.answer, t, TokenLedger(price=judge.price),
                meta={"teacher": True, "judge_mode": mode, "judge_capability": 1.0,
                      "judge_compute_alpha": alpha, "teacher_output_tokens": 24},
            )[0]) for t in TEST) / len(TEST), 4)
    return {
        "verdict_stats_24_output_tokens": stats,
        "subtask_counts": {"numeric": len(mc), "text": len(other)},
        "zero_capability_accepts_of_correct": zero_cap,
        "compute_alpha_invariance_sensitivity": invariance,
        "interpretation": (
            "blind_short's acceptance probabilities are explicit functions of "
            "is_correct (sens/spec) and invariant to the judge's compute exponent "
            "alpha: it is a latent-oracle gate, not a blind agreement verdict. "
            "blind_coupled derives its verdict solely from its own answer and "
            "therefore scales with alpha.  An honest blind agreement judge has "
            "an irreducible false-accept rate from answer-space collisions "
            "(~1/K), whereas blind_short's false-accept rate is fixed by "
            "1-spec irrespective of K.  Our benchmark contains no "
            "multiple-choice gold letters, so K is large and the honest "
            "judge's false-accept rate is near zero."
        ),
    }


def theorem10_prediction(alpha: float, t_out: int, t_in: int, n_samples: int,
                         r_price: float, b: DistillateBank) -> dict:
    """Closed-form necessary condition and first-order cost-ratio prediction."""
    cfg = ExperimentConfig()
    r0 = build_runner(cfg)
    # Frontier full-solve output tokens and latent p_H on test.
    t_out_full = []
    p_h = []
    p_l_scaffold = []
    for t in TEST:
        full = max(8, int(round(
            cfg.strong_profile.output_tokens_base * cfg.strong_profile.verbosity
            * (0.65 + 0.85 * t.difficulty)
        )))
        t_out_full.append(full)
        p_h.append(r0.strong.probability(t))
        p_l_scaffold.append(r0.weak.probability(t, {
            "format": 0.28, "planning": 0.14, "reasoning": 0.08,
        }))
    p_j = [min(1.0, (t_out / full) ** alpha) * ph
           for full, ph in zip(t_out_full, p_h)]
    t_h = sum(
        cfg.strong_profile.input_tokens_base
        + cfg.strong_profile.output_tokens_base * cfg.strong_profile.verbosity
        * (0.65 + 0.85 * t.difficulty)
        for t in TEST
    ) / len(TEST)
    t_l = 136.5  # weak scaffolded sample footprint, measured in main ablation
    # Expected acceptance with n samples; fallback otherwise.
    p_accept = sum(
        1.0 - (1.0 - pj * pl) ** n_samples
        for pj, pl in zip(p_j, p_l_scaffold)
    ) / len(TEST)
    judge_cost = n_samples * (t_in + t_out) / t_h
    fallback_cost = (1.0 - p_accept)
    cheap_cost = r_price * n_samples * t_l / t_h
    amortised = b.amortized_usd(N_USES) / (sum(
        cfg.strong_profile.price.usd(
            cfg.strong_profile.input_tokens_base,
            cfg.strong_profile.output_tokens_base * cfg.strong_profile.verbosity
            * (0.65 + 0.85 * t.difficulty),
        ) for t in TEST) / len(TEST))
    return {
        "mean_p_judge": round(sum(p_j) / len(p_j), 4),
        "mean_p_accept": round(p_accept, 4),
        "predicted_cost_ratio": round(judge_cost + fallback_cost + cheap_cost + amortised, 4),
        "necessary_condition_lhs": round(p_accept, 4),
        "necessary_condition_rhs": round(judge_cost + cheap_cost + amortised, 4),
        "necessary_condition_holds": p_accept > judge_cost + cheap_cost + amortised,
    }


def main() -> None:
    b = bank()
    j4 = j4_latent_oracle_isolation()
    print("J4 latent-oracle isolation (all / numeric / text):")
    for k, v in j4["verdict_stats_24_output_tokens"].items():
        print(f"  {k:16} all={v['all']['sensitivity']:.3f}/{v['all']['false_accept_on_wrong']:.3f} "
              f"num={v['numeric']['sensitivity']:.3f}/{v['numeric']['false_accept_on_wrong']:.3f} "
              f"txt={v['text']['sensitivity']:.3f}/{v['text']['false_accept_on_wrong']:.3f}")
    print("  zero-cap accepts:", j4["zero_capability_accepts_of_correct"])
    print("  alpha invariance:", j4["compute_alpha_invariance_sensitivity"])

    # J4-b: honest judge under compute laws, 15 seeds.
    rows = []
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        for i in range(15):
            seed = 20261225 + i
            bi = bank(seed)
            r = evaluate(params("blind_coupled", alpha=alpha), seed=seed, b=bi)
            h, s = r["hybrid_distill"], r["direct_strong"]
            rows.append({"alpha": alpha, "seed": seed, "accuracy": h["accuracy"],
                         "strong_accuracy": s["accuracy"],
                         "cost_ratio": h["cost_ratio_vs_strong"],
                         "feasible": h["cost_feasible"],
                         "fallback_rate": h["fallback_rate"]})
        sub = [x for x in rows if x["alpha"] == alpha]
        print(f"J4-b alpha={alpha:.2f}: acc={sum(x['accuracy'] for x in sub)/15:.4f} "
              f"cost×={sum(x['cost_ratio'] for x in sub)/15:.3f} "
              f"feasible={sum(x['feasible'] for x in sub)}/15")
    multi = {"rows": rows, "by_alpha": {}}
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        sub = [x for x in rows if x["alpha"] == alpha]
        multi["by_alpha"][str(alpha)] = {
            "mean_accuracy": round(sum(x["accuracy"] for x in sub) / len(sub), 4),
            "mean_cost_ratio": round(sum(x["cost_ratio"] for x in sub) / len(sub), 4),
            "feasible_seeds": sum(x["feasible"] for x in sub),
            "n_seeds": len(sub),
        }

    # J4-c: alpha x t_out grid (single seed for speed, plus analytic prediction).
    grid = {}
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        for t_out in (12, 24, 48, 96, 160):
            p = params("blind_coupled", alpha=alpha, t_out=t_out)
            r = evaluate(p, b=b)
            h, s = r["hybrid_distill"], r["direct_strong"]
            pred = theorem10_prediction(alpha, t_out, T_IN, 6, R_PRICE, b)
            grid[f"alpha={alpha}_tout={t_out}"] = {
                "accuracy": h["accuracy"], "cost_ratio": h["cost_ratio_vs_strong"],
                "feasible": h["cost_feasible"], "fallback_rate": h["fallback_rate"],
                "theorem10": pred,
            }
    print("J4-c feasible alpha x t_out cells:",
          sum(1 for v in grid.values() if v["feasible"]), "/", len(grid))

    # J4-d: sample count n under honest blind judge (Theorem 10.2: n cannot help).
    nsweep = {}
    for alpha in (0.0, 0.5):
        for n in (1, 2, 4, 6, 10):
            r = evaluate(params("blind_coupled", alpha=alpha, n_samples=n), b=b)
            h = r["hybrid_distill"]
            nsweep[f"alpha={alpha}_n={n}"] = h
            print(f"J4-d alpha={alpha} n={n} acc={h['accuracy']:.3f} "
                  f"cost×={h['cost_ratio_vs_strong']:.3f} ok={h['cost_feasible']}")

    # J4-e: judge input length x price ratio under an honest alpha=0.5 judge.
    boundary = {}
    for r_price in (0.03, 0.08, 0.15, 0.30, 0.50):
        for t_in in (60, 140, 280, 420, 560):
            r = evaluate(params("blind_coupled", alpha=0.5, t_in=t_in),
                         b=b, r_price=r_price)
            h = r["hybrid_distill"]
            boundary[f"r={r_price}_tin={t_in}"] = h
    feas = sum(1 for v in boundary.values() if v["cost_feasible"])
    print(f"J4-e honest-judge boundary: {feas}/{len(boundary)} feasible")

    out = {
        "claim": "Third-order judge audit: latent oracle in blind_short and compute-coupled honest verdicts",
        "J4_isolation": j4,
        "J4_b_compute_returns_15seed": multi,
        "J4_c_alpha_by_output_budget": grid,
        "J4_d_sample_count": nsweep,
        "J4_e_honest_boundary": boundary,
        "meta_critique": (
            "The surviving 0.384x cost-dominant result used blind_short, whose "
            "verdict probability is still conditioned on is_correct (J4).  Under "
            "a genuinely gold-free agreement verdict, cost dominance holds only "
            "when the judge can discriminate within its short output budget, "
            "i.e. alpha near 0 (verifier-adapted frontier) or with a much larger "
            "t_out.  This is a model assumption about trained verifiers, not a "
            "property of arbitrary off-the-shelf frontier models."
        ),
    }
    path = ROOT / "results" / "judge_compute_audit.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
