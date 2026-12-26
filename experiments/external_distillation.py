"""Cost-dominated external distillation: full evaluation and meta-audit.

Hypothesis under test (revised objective):
    Q(Pi o M_L) >= Q(M_H) - eps   AND   Cost(Pi o M_L) < Cost(M_H)
where T(Pi o M_L) may exceed T(M_H) whenever the cheap tier's price per
token is low enough, and teacher artefacts are amortised over n_uses.

All results are mechanistic-simulation evidence, not claims about named LLMs.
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
from frugal.eval.metrics import summarize
from frugal.eval.runner import ExperimentConfig
from frugal.types import Price as TaskPrice

DEV = split_tasks("dev")
TEST = split_tasks("test")
METHODS = [
    "direct_strong", "exo",
    "offline_distill", "online_teacher_verify", "hybrid_distill",
]
FROZEN = json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))
# Conservative teacher-judge cost: full question + candidate + rubric in the
# input, short verdict + justification out (~50% of a frontier generation).
TEACHER_IN = 140
TEACHER_OUT = 24
BASE_PARAMS = {
    "exo": dict(FROZEN),
    "offline_distill": {},
    "online_teacher_verify": {
        "n_samples": 6,
        "teacher_input_tokens": TEACHER_IN,
        "teacher_output_tokens": TEACHER_OUT,
    },
    "hybrid_distill": {
        "n_samples": 6,
        "teacher_fallback": True,
        "teacher_input_tokens": TEACHER_IN,
        "teacher_output_tokens": TEACHER_OUT,
    },
}
EPS = 0.05
N_USES = 60


def bank_for(seed: int) -> DistillateBank:
    r = build_runner(ExperimentConfig(seed=seed))
    return DistillateBank.build([t.prompt for t in DEV], r.strong)


def run_suite(
    seed: int,
    bank: DistillateBank,
    n_uses: int = N_USES,
    *,
    weak_price_ratio: float | None = None,
    method_params: dict | None = None,
    strong_concision: float | None = None,
) -> dict:
    cfg = ExperimentConfig(seed=seed, distillate_bank=bank, distill_n_uses=n_uses)
    if weak_price_ratio is not None:
        # Strong input 2.50 / output 10.00; scale both weak prices by ratio.
        sp = cfg.strong_profile.price
        cfg.weak_profile.price = TaskPrice(
            input_per_m=sp.input_per_m * weak_price_ratio,
            output_per_m=sp.output_per_m * weak_price_ratio,
            cached_input_per_m=sp.cached_input_per_m * weak_price_ratio,
        )
    params = {k: dict(v) for k, v in (method_params or BASE_PARAMS).items()}
    if strong_concision is not None:
        # Fairness attack: a brevity-optimised frontier baseline.  Implemented
        # by scaling the strong profile's output tokens (no capability change).
        cfg.strong_profile.verbosity = cfg.strong_profile.verbosity * strong_concision
    cfg.method_params = params
    r = build_runner(cfg)
    s = summarize(r.run_all(METHODS, TEST))
    by = {m.method: m for m in s.methods}
    st = by["direct_strong"]
    out = {
        "seed": seed,
        "n_uses": n_uses,
        "weak_price_ratio": weak_price_ratio,
        "strong_accuracy": s.strong_accuracy,
        "strong_tokens": s.strong_mean_tokens,
        "strong_cost": s.strong_mean_cost_usd,
        "methods": {},
    }
    for m in s.methods:
        cost_feasible = (
            m.accuracy >= s.strong_accuracy - EPS
            and m.mean_cost_allin_usd < s.strong_mean_cost_usd
        )
        token_feasible = (
            m.accuracy >= s.strong_accuracy - EPS
            and m.mean_tokens < s.strong_mean_tokens
        )
        out["methods"][m.method] = {
            "accuracy": m.accuracy,
            "ci95": list(m.ci95),
            "mean_tokens": m.mean_tokens,
            "token_ratio_vs_strong": m.token_ratio_vs_strong,
            "mean_cost_usd": m.mean_cost_usd,
            "mean_amortized_usd": m.mean_amortized_usd,
            "mean_cost_allin_usd": m.mean_cost_allin_usd,
            "cost_ratio_vs_strong": m.cost_ratio_vs_strong,
            "strong_call_rate": m.strong_call_rate,
            "cost_feasible": cost_feasible,
            "token_feasible": token_feasible,
        }
    return out


def main() -> None:
    bank = bank_for(20261225)
    main_res = run_suite(20261225, bank)
    print("=== MAIN SEED (test, n=60, bank amortised over 60 uses) ===")
    print(f"strong: {main_res['strong_accuracy']:.3f} @ {main_res['strong_tokens']:.1f}t "
          f"${main_res['strong_cost']:.6f}")
    for name, m in main_res["methods"].items():
        print(f"  {name:22} acc={m['accuracy']:.3f} tok={m['mean_tokens']:6.1f} "
              f"tokx={m['token_ratio_vs_strong']:.2f} "
              f"costx={m['cost_ratio_vs_strong']:.3f} "
              f"cost_ok={m['cost_feasible']} token_ok={m['token_feasible']}")

    # 15-seed robustness
    seeds = [20261225 + i for i in range(15)]
    multiseed = [run_suite(s, bank_for(s)) for s in seeds]
    ms_summary = {}
    for name in METHODS:
        rows = [x["methods"][name] for x in multiseed]
        ms_summary[name] = {
            "mean_accuracy": round(sum(r["accuracy"] for r in rows) / len(rows), 4),
            "mean_tokens": round(sum(r["mean_tokens"] for r in rows) / len(rows), 1),
            "mean_cost_ratio": round(sum(r["cost_ratio_vs_strong"] for r in rows) / len(rows), 4),
            "cost_feasible_seeds": sum(1 for r in rows if r["cost_feasible"]),
            "token_feasible_seeds": sum(1 for r in rows if r["token_feasible"]),
            "mean_accuracy_gap": round(
                sum(x["strong_accuracy"] - r["accuracy"] for x, r in zip(multiseed, rows))
                / len(rows), 4,
            ),
        }
    print("\n=== 15 SEEDS ===")
    for name, v in ms_summary.items():
        print(f"  {name:22} acc={v['mean_accuracy']:.3f} gap={v['mean_accuracy_gap']:+.3f} "
              f"costx={v['mean_cost_ratio']:.3f} "
              f"cost_ok={v['cost_feasible_seeds']}/15 token_ok={v['token_feasible_seeds']}/15")

    # Amortisation curve
    amort = {}
    for n in (1, 10, 60, 600, 6000):
        r = run_suite(20261225, bank, n_uses=n)
        amort[n] = {
            k: {"cost_ratio_vs_strong": v["cost_ratio_vs_strong"],
                "cost_feasible": v["cost_feasible"]}
            for k, v in r["methods"].items()
            if k in ("offline_distill", "online_teacher_verify", "hybrid_distill")
        }
    print("\n=== AMORTISATION (n_uses) ===")
    for n, v in amort.items():
        print(f"  n={n:5} offline={v['offline_distill']['cost_ratio_vs_strong']:.3f} "
              f"teacher={v['online_teacher_verify']['cost_ratio_vs_strong']:.3f} "
              f"hybrid={v['hybrid_distill']['cost_ratio_vs_strong']:.3f}")

    # Sample-count curve (token/time vs cost trade-off)
    sample_curve = {}
    for n_samples in (1, 2, 4, 6, 10, 16):
        params = {
            "exo": dict(FROZEN),
            "offline_distill": {},
            "online_teacher_verify": {
                "n_samples": n_samples,
                "teacher_input_tokens": TEACHER_IN,
                "teacher_output_tokens": TEACHER_OUT,
            },
            "hybrid_distill": {
                "n_samples": n_samples, "teacher_fallback": True,
                "teacher_input_tokens": TEACHER_IN,
                "teacher_output_tokens": TEACHER_OUT,
            },
        }
        r = run_suite(20261225, bank, method_params=params)
        m = r["methods"]["hybrid_distill"]
        sample_curve[n_samples] = {
            "accuracy": m["accuracy"], "mean_tokens": m["mean_tokens"],
            "token_ratio_vs_strong": m["token_ratio_vs_strong"],
            "cost_ratio_vs_strong": m["cost_ratio_vs_strong"],
            "cost_feasible": m["cost_feasible"],
        }
    print("\n=== SAMPLE COUNT (hybrid) ===")
    for k, v in sample_curve.items():
        print(f"  n={k:2} acc={v['accuracy']:.3f} tok×={v['token_ratio_vs_strong']:.2f} "
              f"cost×={v['cost_ratio_vs_strong']:.3f} feasible={v['cost_feasible']}")

    # Price-ratio sweep
    price_sweep = {}
    for ratio in (0.02, 0.04, 0.10, 0.20, 0.50, 1.00):
        r = run_suite(20261225, bank, weak_price_ratio=ratio)
        price_sweep[ratio] = {
            k: {"accuracy": v["accuracy"], "cost_ratio_vs_strong": v["cost_ratio_vs_strong"],
                "cost_feasible": v["cost_feasible"]}
            for k, v in r["methods"].items()
        }
    print("\n=== PRICE RATIO (weak/strong) ===")
    for ratio, v in price_sweep.items():
        print(f"  r={ratio:.2f} hybrid_acc={v['hybrid_distill']['accuracy']:.3f} "
              f"costx={v['hybrid_distill']['cost_ratio_vs_strong']:.3f} "
              f"feasible={v['hybrid_distill']['cost_feasible']}")

    # ---- Meta-audit: question every favourable result ----
    audit = {}

    # M1: fairness of the frontier baseline (strong with brevity optimisation)
    fair = run_suite(20261225, bank, strong_concision=1.10 / 1.35)
    audit["M1_fair_strong_baseline"] = {
        "attack": "Strong model is also brevity-optimised (1.10/1.35 output ratio).",
        "strong_accuracy": fair["strong_accuracy"],
        "strong_tokens": fair["strong_tokens"],
        "hybrid": fair["methods"]["hybrid_distill"],
        "teacher": fair["methods"]["online_teacher_verify"],
        "meta_critique": "Brevity does not change latent capability in this world model; "
                         "it only lowers the frontier cost denominator, making the "
                         "cost-dominance claim strictly harder.",
    }

    # M2: incomplete distillation coverage
    cov = {}
    for c in (1.0, 0.5, 0.25):
        p = {k: dict(v) for k, v in BASE_PARAMS.items()}
        for k in p:
            p[k]["bank_coverage"] = c
        r = run_suite(20261225, bank, method_params=p)
        cov[c] = {m: r["methods"][m]["accuracy"] for m in
                  ("offline_distill", "online_teacher_verify", "hybrid_distill")}
    audit["M2_bank_coverage"] = {
        "attack": "Only a fraction of teacher artefacts are available at deployment.",
        "accuracy_by_coverage": cov,
        "meta_critique": "Coverage is a deterministic per-card hash gate; the four-card "
                         "bank is coarse, so 0.25 coverage may drop a whole capability "
                         "class rather than degrade smoothly.",
    }

    # M3: distillation fidelity (protocol compliance / quality loss)
    qual = {}
    for q in (1.0, 0.7, 0.4):
        p = {k: dict(v) for k, v in BASE_PARAMS.items()}
        for k in p:
            p[k]["distill_quality"] = q
        r = run_suite(20261225, bank, method_params=p)
        qual[q] = {m: r["methods"][m]["accuracy"] for m in
                   ("offline_distill", "online_teacher_verify", "hybrid_distill")}
    audit["M3_distill_quality"] = {
        "attack": "Teacher artefacts transfer only part of their capability boost.",
        "accuracy_by_quality": qual,
    }

    # M4: price-ratio inversion
    audit["M4_price_inversion"] = {
        "attack": "Cheap tier is not actually cheap (r >= 0.5).",
        "hybrid_feasible_by_ratio": {
            r: v["hybrid_distill"]["cost_feasible"] for r, v in price_sweep.items()
        },
    }

    # M5: weak protocol compliance failure
    scale = {}
    for s in (1.0, 0.7, 0.4):
        p = {k: dict(v) for k, v in BASE_PARAMS.items()}
        for k in p:
            p[k]["boost_scale"] = s
        r = run_suite(20261225, bank, method_params=p)
        scale[s] = {m: r["methods"][m]["accuracy"] for m in
                    ("offline_distill", "online_teacher_verify", "hybrid_distill")}
    audit["M5_protocol_compliance"] = {
        "attack": "The cheap model only partially obeys the distilled protocol "
                  "(Humains-Junior reports pure prompting is often insufficient).",
        "accuracy_by_boost_scale": scale,
    }

    # M6: unreliable teacher judge, including the collapse point
    rel = {}
    for v in (1.0, 0.7, 0.4, 0.2, 0.0):
        p = {k: dict(x) for k, x in BASE_PARAMS.items()}
        for k in ("online_teacher_verify", "hybrid_distill"):
            p[k]["teacher_reliability"] = v
        r = run_suite(20261225, bank, method_params=p)
        rel[v] = {
            "accuracy": r["methods"]["hybrid_distill"]["accuracy"],
            "cost_ratio_vs_strong": r["methods"]["hybrid_distill"]["cost_ratio_vs_strong"],
            "cost_feasible": r["methods"]["hybrid_distill"]["cost_feasible"],
        }
    audit["M6_teacher_judge_reliability"] = {
        "attack": "The frontier judge is miscalibrated or noisy; find the collapse point.",
        "hybrid_by_reliability": rel,
        "meta_critique": "The simulator's teacher judge consults latent task.answer "
                         "with noisy sensitivity/specificity.  On tasks without a "
                         "verifiable criterion, a real teacher cannot do this; "
                         "reliability < 0.4 approximates that regime.",
    }

    # M7: teacher judgement is more expensive than assumed
    jcost = {}
    for mult in (1.0, 2.0, 4.0):
        p = {k: dict(x) for k, x in BASE_PARAMS.items()}
        for k in ("online_teacher_verify", "hybrid_distill"):
            p[k]["teacher_input_tokens"] = int(TEACHER_IN * mult)
            p[k]["teacher_output_tokens"] = int(TEACHER_OUT * mult)
        r = run_suite(20261225, bank, method_params=p)
        jcost[mult] = {
            "accuracy": r["methods"]["hybrid_distill"]["accuracy"],
            "cost_ratio_vs_strong": r["methods"]["hybrid_distill"]["cost_ratio_vs_strong"],
            "cost_feasible": r["methods"]["hybrid_distill"]["cost_feasible"],
        }
    audit["M7_teacher_judge_cost"] = {
        "attack": "Short teacher judgement is 2-4x more expensive than modelled.",
        "hybrid_by_cost_multiplier": jcost,
    }

    out = {
        "claim": "Under cost-dominated objectives, extra cheap tokens plus a short "
                 "frontier teacher can reach parity with lower total USD cost.",
        "objective": "Q(Pi o M_L) >= Q(M_H) - 0.05 AND Cost_allin(Pi o M_L) < Cost(M_H)",
        "world_model_notice": "Mechanistic simulation; not empirical evidence about "
                              "any named real model pair.",
        "bank": bank.snapshot(),
        "main_seed": main_res,
        "multiseed_15": {"summary": ms_summary, "rows": multiseed},
        "amortisation_curve": amort,
        "sample_count_curve": sample_curve,
        "price_ratio_sweep": price_sweep,
        "meta_audit": audit,
    }
    dest = ROOT / "results" / "external_distillation.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote {dest}")


if __name__ == "__main__":
    main()
