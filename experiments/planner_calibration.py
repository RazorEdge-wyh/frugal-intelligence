"""Calibrate and hold-out validate Theorem 13's architecture planner.

The planner is useful only if its analytic cost ratio and feasibility decision
track what the actual controller spends on unseen worlds.  We fit a single
correlation-bonus parameter on 16 Latin-hypercube worlds and evaluate on 16
*held-out* worlds generated with a different LHS seed.  The reported
false-recommendation rate (predicted feasible but measured infeasible) is the
operationally dangerous error.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import build_runner, split_tasks
from cost_world_stress import lhs_worlds
from frugal.distillation import DistillateBank, VerifierBank
from frugal.eval.runner import ExperimentConfig
from frugal.planner import PlanInput, estimate, from_world
from frugal.types import Price

DEV, TEST = split_tasks("dev"), split_tasks("test")
EPS = 0.05
PAIRS = [("cert_plus_judge", "cert_first_distill"),
         ("hybrid_judge", "hybrid_distill"),
         ("cert_plus_student", "distilled_verifier_distill")]


def measure_world(w, seed: int = 20261225) -> dict:
    cfg = ExperimentConfig(seed=seed, sample_rho=w.sample_rho, copula_rho=w.copula_rho,
                           weak_confidence_bias=w.conf_bias)
    cfg.strong_profile.verbosity = w.strong_verbosity
    sp = cfg.strong_profile.price
    cfg.weak_profile.price = Price(
        input_per_m=sp.input_per_m * w.r_price,
        output_per_m=sp.output_per_m * w.r_price,
        cached_input_per_m=sp.cached_input_per_m * w.r_price,
    )
    r0 = build_runner(cfg)
    b = DistillateBank.build([t.prompt for t in DEV], r0.strong, build_mode="per_card")
    vb = VerifierBank.build([t.prompt for t in DEV], r0.strong,
                            pairs_per_prompt=2, student_reliability=0.987)
    cfg.distillate_bank = b
    cfg.verifier_bank = vb
    cfg.distill_n_uses = 60
    common_judge = {
        "judge_mode": "blind_coupled",
        "judge_compute_alpha": w.judge_alpha,
        "judge_capability": w.judge_capability,
        "judge_difficulty_decay": w.judge_decay,
        "teacher_input_tokens": w.teacher_in,
        "teacher_output_tokens": w.teacher_out,
    }
    cfg.method_params = {
        "cert_first_distill": {
            "n_samples": 4, "cert_min_agree": 2, "use_type_cert": True,
            "grounding_top_sentences": 1, "cert_fallback": "judge",
            **common_judge,
        },
        "hybrid_distill": {
            "n_samples": 6, "distill_quality": w.distill_quality,
            "teacher_fallback": True, **common_judge,
        },
        "distilled_verifier_distill": {
            "n_samples": 4, "judge_compute_alpha": w.judge_alpha,
        },
    }
    names = ["direct_strong", "cert_first_distill", "hybrid_distill",
             "distilled_verifier_distill"]
    rows = build_runner(cfg).run_all(names, TEST)
    base = sum(x.meta["cost_usd_allin"] for x in rows["direct_strong"]) / len(TEST)
    strong_acc = sum(x.correct for x in rows["direct_strong"]) / len(TEST)
    out = {}
    for name, rs in rows.items():
        acc = sum(x.correct for x in rs) / len(rs)
        ratio = sum(x.meta["cost_usd_allin"] for x in rs) / len(TEST) / base
        out[name] = {
            "accuracy": round(acc, 4),
            "cost_ratio": round(ratio, 4),
            "feasible": acc >= strong_acc - EPS and ratio < 1.0,
        }
    return out


def make_rows(worlds: list) -> list[dict]:
    rows = []
    for i, w in enumerate(worlds):
        m = measure_world(w)
        inp = from_world(w.r_price, w.judge_alpha, w.judge_capability,
                         w.teacher_in, w.teacher_out, w.strong_verbosity,
                         sample_rho=w.sample_rho, conf_bias=w.conf_bias)
        rows.append({"world": i, "params": w.as_dict(), "measured": m,
                     "input": inp.as_dict()})
        print(f"  W{i:02d} r={w.r_price:.2f} a={w.judge_alpha:.2f} "
              f"cap={w.judge_capability:.2f} cert={m['cert_first_distill']['cost_ratio']:.3f} "
              f"hy={m['hybrid_distill']['cost_ratio']:.3f} "
              f"stu={m['distilled_verifier_distill']['cost_ratio']:.3f}", flush=True)
    return rows


def score(rows: list[dict], bonus: float, arch: str, meas: str) -> dict:
    diffs, agree, fp = [], [], 0
    for r in rows:
        inp = replace(PlanInput(**r["input"]), judge_corr_bonus=bonus)
        p = estimate(inp, arch)
        m = r["measured"][meas]
        diffs.append(abs(p.predicted_cost_ratio - m["cost_ratio"]))
        agree.append(int(p.predicted_feasible == m["feasible"]))
        fp += int(p.predicted_feasible and not m["feasible"])
    return {"cost_ratio_mae": round(sum(diffs) / len(diffs), 4),
            "feasibility_agreement": round(sum(agree) / len(agree), 4),
            "false_recommendations": fp}


def main() -> None:
    print("Fitting worlds (LHS seed=20261226):")
    train = make_rows(lhs_worlds(16, seed=20261226))
    print("Held-out worlds (LHS seed=20261227):")
    hold = make_rows(lhs_worlds(16, seed=20261227))

    grid = [round(0.05 * i, 2) for i in range(1, 21)]
    best_bonus, best_loss = 0.35, 1e9
    for b in grid:
        loss = sum(score(train, b, a, m)["cost_ratio_mae"] for a, m in PAIRS)
        if loss < best_loss:
            best_loss, best_bonus = loss, b
    print(f"Fitted judge_corr_bonus={best_bonus} (train total MAE={best_loss:.4f})")

    out = {
        "claim": "Theorem 13 planner calibration with held-out world validation",
        "fitted_judge_corr_bonus": best_bonus,
        "n_train": len(train), "n_holdout": len(hold),
        "train_stats": {a: score(train, best_bonus, a, m) for a, m in PAIRS},
        "holdout_stats": {a: score(hold, best_bonus, a, m) for a, m in PAIRS},
        "train_rows": train, "holdout_rows": hold,
        "meta_critique": (
            "A single fitted correlation bonus captures the shared task-difficulty "
            "noise between the weak generator and the frontier judge. Even so, "
            "held-out cost-ratio MAE is non-trivial; the planner is a triage "
            "screening tool that must be validated by measurement on any new "
            "model pair, not a formal guarantee."
        ),
    }
    path = ROOT / "results" / "planner_calibration.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nHoldout:", json.dumps(out["holdout_stats"], indent=2))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
