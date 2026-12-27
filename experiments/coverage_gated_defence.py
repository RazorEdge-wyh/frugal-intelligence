"""Ninth-order constructive response: coverage-gated consensus.

Eighth-order stress showed that raw weak `k`-sample agreement becomes a
confident false-accept engine on certificate-free traffic when the cheap tier
exhibits a stable misconception.  ``CoverageGatedRouter`` disables the raw
consensus rung unless a public-prompt certificate or attribution predicate is
applicable for that task, forcing escalation to the student verifier,
selective judge or frontier fallback on $\\mathcal{X}_0$.

This experiment measures both sides of that tradeoff: accuracy recovery under
stable misconceptions and the clean-traffic cost of gating.
"""

from __future__ import annotations

import json
import random
import sys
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
NAMES = ["direct_strong", "cost_router", "coverage_gated_router",
         "robust_no_consensus", "cert_first_distill"]
CONDITIONS = [
    ("benchmark_clean", "bench", False, 0.0, 0.0),
    ("benchmark_systematic_hostile", "bench", True, 0.8, 0.50),
    ("attribution_clean", "attrib", False, 0.0, 0.0),
    ("attribution_systematic_hostile", "attrib", True, 0.8, 0.50),
    ("ood_none_clean", "ood", False, 0.0, 0.0),
    ("ood_none_systematic", "ood", False, 0.8, 0.50),
]


def build_cfg(seed: int, hostile: bool, sys_err: float, rho: float,
              bank: DistillateBank, vb: VerifierBank) -> ExperimentConfig:
    params = method_params()
    params["coverage_gated_router"] = dict(params["cost_router"])
    params["robust_no_consensus"] = {**params["cost_router"], "confidence_threshold": 1.01}
    if hostile:
        for name in params:
            params[name]["boost_scale"] = 0.0
            params[name]["detectability_weight"] = 1.0
    return ExperimentConfig(
        seed=seed, sample_rho=rho, systematic_error=sys_err,
        distillate_bank=bank, verifier_bank=vb, distill_n_uses=60,
        weak_confidence_bias=0.20 if hostile else 0.0,
        method_params=params,
    )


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
    attrib_counts = {"exact": 0, "attribution": 60, "none": 0}

    out = {}
    for label, kind, hostile, sys_err, rho in CONDITIONS:
        rows = []
        for i in range(15):
            seed = 20261225 + i
            cfg = build_cfg(seed, hostile, sys_err, rho, bank, vb)
            if kind == "ood":
                rows.append(evaluate(cfg, ood_none, corpus=ood_docs,
                                     skills=skills, names=NAMES))
            elif kind == "attrib":
                tasks = make_mix(pools, attrib_counts, random.Random(seed + 7919))
                rows.append(evaluate(cfg, tasks, names=NAMES))
            else:
                rows.append(evaluate(cfg, TEST, names=NAMES))
        out[label] = summarise(rows)
        print(f"\n{label:31} strong={out[label]['direct_strong']['mean_accuracy']:.4f}")
        for name in NAMES[1:]:
            v = out[label][name]
            print(f"  {name:24} acc={v['mean_accuracy']:.4f} cost×={v['mean_cost_ratio']:.3f} "
                  f"ok={v['feasible_seeds']}/15")

    result = {
        "claim": "Ninth-order constructive response: coverage-gated consensus",
        "conditions": CONDITIONS,
        "results": out,
        "meta_critique": (
            "Gating consensus on predicate applicability removes the stable-"
            "misconception false-accept channel on certificate-free traffic, "
            "but cannot create a cheap signal where none exists: on X0 the "
            "coverage-gated router must escalate and therefore pays near or "
            "above frontier cost. The fix trades catastrophic inaccuracy for "
            "expensive correctness, not for a new cost-dominance regime."
        ),
    }
    path = ROOT / "results" / "coverage_gated_defence.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
