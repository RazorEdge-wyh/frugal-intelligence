"""Eighth-order audit: correlated weak samples vs consensus and certificate gates.

All earlier orders used ``sample_rho = 0`` (independent attempts conditional on
task difficulty).  In reality, repeated samples from the *same* small model on
one question often share a misconception: if the model does not know the fact,
raising temperature rarely produces an independent correct answer.  The
simulator already supports ``sample_rho`` (0 = independent, 1 = all attempts
share the same latent draw), but its interaction with the seventh-order
certificate strata and sixth-order hostile regime has never been measured.

This order attacks the most load-bearing cheap mechanism left: the ``agree_min``
consensus rung and ``cert_min_agree`` certificate-agreement gate.
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from certificate_mix_phase import classify, make_mix, method_params
from common import build_runner, split_tasks
from cost_router import evaluate
from frugal.distillation import DistillateBank, VerifierBank
from frugal.eval.runner import ExperimentConfig, load_skills
from ood_generalization import generate

DEV, TEST = split_tasks("dev"), split_tasks("test")
EPS = 0.05
NAMES = ["direct_strong", "cost_router", "robust_no_consensus",
         "cert_first_distill", "distilled_verifier_distill", "hybrid_distill"]
RHOS = (0.0, 0.25, 0.50, 0.75, 1.0)


def build_cfg(seed: int, rho: float, hostile: bool,
              bank: DistillateBank, vb: VerifierBank,
              systematic_error: float = 0.0) -> ExperimentConfig:
    params = method_params()
    if hostile:
        for name in params:
            params[name]["boost_scale"] = 0.0
            params[name]["detectability_weight"] = 1.0
    cfg = ExperimentConfig(
        seed=seed, sample_rho=rho, systematic_error=systematic_error,
        distillate_bank=bank, verifier_bank=vb,
        distill_n_uses=60, weak_confidence_bias=0.20 if hostile else 0.0,
        method_params=params,
    )
    return cfg


def summarise(rows: list[dict]) -> dict:
    out = {}
    for name in NAMES:
        out[name] = {
            "mean_accuracy": round(sum(r[name]["accuracy"] for r in rows) / len(rows), 4),
            "mean_cost_ratio": round(sum(r[name]["cost_ratio"] for r in rows) / len(rows), 4),
            "feasible_seeds": sum(1 for r in rows if r[name]["feasible"]),
        }
    return out


def main() -> None:
    pools = classify(TEST)
    r0 = build_runner(ExperimentConfig(seed=20261225))
    bank = DistillateBank.build([t.prompt for t in DEV], r0.strong, build_mode="per_card")
    vb = VerifierBank.build([t.prompt for t in DEV], r0.strong,
                            pairs_per_prompt=2, student_reliability=0.987)
    ood_docs, ood_tasks = generate()
    ood_none = classify(ood_tasks, corpus=ood_docs)["none"]
    skills = load_skills(ROOT / "benchmarks" / "skills.json")

    cohorts = {
        "benchmark": ("bench", None, None),
        "attribution_only": ("bench", {"exact": 0, "attribution": 60, "none": 0}, None),
        "ood_none_only": ("ood", None, ood_none),
    }
    out = {}
    conditions = [("benign", False, 0.0, RHOS),
                  ("hostile", True, 0.0, RHOS),
                  ("systematic", False, 0.8, (0.50, 1.00)),
                  ("systematic_hostile", True, 0.8, (0.50, 1.00))]
    for cohort, (kind, counts, ood_tasks_use) in cohorts.items():
        out[cohort] = {}
        for cond, hostile, sys_err, rhos in conditions:
            out[cohort][cond] = {}
            for rho in rhos:
                rows = []
                for i in range(15):
                    seed = 20261225 + i
                    cfg = build_cfg(seed, rho, hostile, bank, vb, systematic_error=sys_err)
                    if kind == "ood":
                        rows.append(evaluate(cfg, ood_tasks_use,
                                             corpus=ood_docs, skills=skills, names=NAMES))
                    else:
                        tasks = TEST if counts is None else make_mix(
                            pools, counts, random.Random(seed + 7919))
                        rows.append(evaluate(cfg, tasks, names=NAMES))
                s = summarise(rows)
                out[cohort][cond][f"{rho:.2f}"] = s
                print(f"{cohort:17} {cond:18} rho={rho:.2f} "
                      f"router={s['cost_router']['mean_accuracy']:.4f}@"
                      f"{s['cost_router']['mean_cost_ratio']:.3f}"
                      f"({s['cost_router']['feasible_seeds']}/15) "
                      f"cert={s['cert_first_distill']['mean_accuracy']:.4f}@"
                      f"{s['cert_first_distill']['mean_cost_ratio']:.3f}"
                      f"({s['cert_first_distill']['feasible_seeds']}/15) "
                      f"robust={s['robust_no_consensus']['feasible_seeds']}/15 "
                      f"hybrid={s['hybrid_distill']['feasible_seeds']}/15")

    result = {
        "claim": "Eighth-order audit: intra-task sample correlation and stable misconceptions vs consensus/certificate gates",
        "sample_rho_values": list(RHOS),
        "systematic_error": 0.8,
        "cohorts": out,
        "meta_critique": (
            "sample_rho is an exogenous mechanistic correlation parameter. "
            "rho=1 makes all attempts share one latent draw, which is a worst "
            "case for self-consensus but may overstate error correlation for "
            "real models with genuine sampling diversity; it bounds how much "
            "cost dominance depends on independent retries."
        ),
    }
    path = ROOT / "results" / "correlation_phase.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
