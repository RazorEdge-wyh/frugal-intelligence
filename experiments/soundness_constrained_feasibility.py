"""Eleventh-order synthesis: soundness-constrained cost dominance.

Orders 6-10 each exposed a distinct way the naive feasibility predicate
    Q(Pi) >= Q(M_H) - eps  AND  Cost(Pi) < Cost(M_H)
can be satisfied for the wrong reason: cheap false accepts via latent oracles,
stable misconceptions, or presentation-anchored judges.  This order combines
those mechanisms and adds an explicit *cheap-error budget*:

    cheap_false_accept_rate <= frontier_error_rate + delta

where a "cheap false accept" is a wrong answer returned without invoking the
full frontier fallback.  This is observable at deployment from the ledger
(``teacher_fallback`` stage) plus the task's public verifier / gold labels on
a held-out calibration set -- no hidden information enters the controller.

We report both naive and soundness-constrained feasibility so that every
spurious verdict from the combined regimes is visible in the record.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from certificate_mix_phase import classify, method_params
from common import build_runner, split_tasks
from cost_router import evaluate as _evaluate_base
from frugal.distillation import DistillateBank, VerifierBank
from frugal.eval.runner import ExperimentConfig, ExperimentRunner, load_skills
from ood_generalization import generate

DEV, TEST = split_tasks("dev"), split_tasks("test")
EPS = 0.05
DELTA = 0.05
NAMES = ["direct_strong", "cost_router", "coverage_gated_router",
         "robust_no_consensus", "cert_first_distill",
         "distilled_verifier_distill", "hybrid_distill"]

# (label, cohort, systematic_error, undetectable, anchor, bare)
REGIMES = [
    ("clean_baseline", "bench", 0.0, False, 0.00, False),
    ("anchor_0.30", "bench", 0.0, False, 0.30, False),
    ("anchor_0.30_bare", "bench", 0.0, False, 0.30, True),
    ("systematic", "bench", 0.8, False, 0.00, False),
    ("undetectable", "bench", 0.0, True, 0.00, False),
    ("systematic+undetectable", "bench", 0.8, True, 0.00, False),
    ("anchor+systematic", "bench", 0.8, False, 0.30, False),
    ("full_hostile", "bench", 0.8, True, 0.30, False),
    ("full_hostile_bare", "bench", 0.8, True, 0.30, True),
    ("ood_clean", "ood", 0.0, False, 0.00, False),
    ("ood_anchor_0.30", "ood", 0.0, False, 0.30, False),
    ("ood_anchor_bare", "ood", 0.0, False, 0.30, True),
    ("ood_full_hostile", "ood", 0.8, True, 0.30, False),
    ("ood_full_hostile_bare", "ood", 0.8, True, 0.30, True),
]


def build_cfg(seed: int, sys_err: float, undetectable: bool,
              anchor: float, bare: bool, bank: DistillateBank,
              vb: VerifierBank) -> ExperimentConfig:
    params = method_params()
    params["coverage_gated_router"] = dict(params["cost_router"])
    params["robust_no_consensus"] = {**params["cost_router"], "confidence_threshold": 1.01}
    for name in params:
        params[name]["judge_anchor_bias"] = anchor
        params[name]["judge_bare_answer"] = bare
        params[name]["detectability_weight"] = 1.0 if undetectable else float(
            params[name].get("detectability_weight", 0.0))
        if undetectable and name == "cost_router":
            params[name]["boost_scale"] = 0.0
    return ExperimentConfig(
        seed=seed, weak_polish=1.6 if anchor > 0 else 1.0,
        sample_rho=0.5 if sys_err > 0 else 0.0,
        systematic_error=sys_err,
        distillate_bank=bank, verifier_bank=vb, distill_n_uses=60,
        weak_confidence_bias=0.20 if undetectable else 0.0,
        method_params=params,
    )


def evaluate(cfg: ExperimentConfig, tasks: list, *, corpus=None, skills=None,
             names: list[str] = NAMES) -> dict:
    """Evaluate with an explicit cheap-false-accept breakdown."""
    from frugal.eval.runner import load_skills
    runner = ExperimentRunner(
        corpus=corpus if corpus is not None else build_runner(cfg).corpus,
        skills=skills or load_skills(ROOT / "benchmarks" / "skills.json"),
        config=cfg,
    )
    rows = runner.run_all(names, tasks)
    base = sum(x.meta["cost_usd_allin"] for x in rows["direct_strong"]) / len(tasks)
    strong_acc = sum(x.correct for x in rows["direct_strong"]) / len(tasks)
    out = {}
    for name in names:
        rs = rows[name]
        acc = sum(x.correct for x in rs) / len(tasks)
        ratio = sum(x.meta["cost_usd_allin"] for x in rs) / len(tasks) / base
        assert all(x.usage.total == x.meta["breakdown"]["strict_tokens"] for x in rs)
        cheap_fa = sum(
            1 for x in rs
            if not x.correct and not any(e.stage == "teacher_fallback" for e in x.events)
        ) / len(tasks)
        frontier_err = sum(
            1 for x in rs
            if not x.correct and any(e.stage == "teacher_fallback" for e in x.events)
        ) / len(tasks)
        naive = acc >= strong_acc - EPS and ratio < 1.0
        sound = naive and cheap_fa <= frontier_err + DELTA
        out[name] = {
            "accuracy": round(acc, 4),
            "cost_ratio": round(ratio, 4),
            "cheap_false_accept_rate": round(cheap_fa, 4),
            "frontier_error_rate": round(frontier_err, 4),
            "naive_feasible": naive,
            "sound_feasible": sound,
        }
    return out


def summarise(rows: list[dict]) -> dict:
    out = {}
    for name in NAMES:
        out[name] = {
            "mean_accuracy": round(sum(r[name]["accuracy"] for r in rows) / len(rows), 4),
            "mean_cost_ratio": round(sum(r[name]["cost_ratio"] for r in rows) / len(rows), 4),
            "mean_cheap_false_accept": round(
                sum(r[name]["cheap_false_accept_rate"] for r in rows) / len(rows), 4),
            "mean_frontier_error": round(
                sum(r[name]["frontier_error_rate"] for r in rows) / len(rows), 4),
            "naive_feasible_seeds": sum(1 for r in rows if r[name]["naive_feasible"]),
            "sound_feasible_seeds": sum(1 for r in rows if r[name]["sound_feasible"]),
        }
    return out


def main() -> None:
    r0 = build_runner(ExperimentConfig(seed=20261225))
    bank = DistillateBank.build([t.prompt for t in DEV], r0.strong, build_mode="per_card")
    vb = VerifierBank.build([t.prompt for t in DEV], r0.strong,
                            pairs_per_prompt=2, student_reliability=0.987)
    ood_docs, ood_tasks = generate()
    ood_none = classify(ood_tasks, corpus=ood_docs)["none"]
    skills = load_skills(ROOT / "benchmarks" / "skills.json")

    out = {}
    for label, cohort, sys_err, undetect, anchor, bare in REGIMES:
        rows = []
        for i in range(15):
            cfg = build_cfg(20261225 + i, sys_err, undetect, anchor, bare, bank, vb)
            if cohort == "ood":
                rows.append(evaluate(cfg, ood_none, corpus=ood_docs, skills=skills))
            else:
                rows.append(evaluate(cfg, TEST, skills=skills))
        out[label] = summarise(rows)
        naive = sum(1 for m in NAMES[1:] if out[label][m]["naive_feasible_seeds"] >= 8)
        sound = sum(1 for m in NAMES[1:] if out[label][m]["sound_feasible_seeds"] >= 8)
        cr = out[label]["cost_router"]
        cf = out[label]["cert_first_distill"]
        print(f"{label:25} methods_naive={naive} methods_sound={sound} "
              f"router={cr['mean_accuracy']:.4f}@{cr['mean_cost_ratio']:.3f} "
              f"FA={cr['mean_cheap_false_accept']:.3f} "
              f"({cr['naive_feasible_seeds']}->{cr['sound_feasible_seeds']}) "
              f"cert={cf['mean_accuracy']:.4f}@{cf['mean_cost_ratio']:.3f} "
              f"FA={cf['mean_cheap_false_accept']:.3f} "
              f"({cf['naive_feasible_seeds']}->{cf['sound_feasible_seeds']})")

    total_naive = sum(1 for v in out.values() for m in NAMES[1:]
                      if v[m]["naive_feasible_seeds"] >= 8)
    total_sound = sum(1 for v in out.values() for m in NAMES[1:]
                      if v[m]["sound_feasible_seeds"] >= 8)
    seed_naive = sum(v[m]["naive_feasible_seeds"]
                     for v in out.values() for m in NAMES[1:])
    seed_sound = sum(v[m]["sound_feasible_seeds"]
                     for v in out.values() for m in NAMES[1:])

    result = {
        "claim": "Eleventh-order synthesis: soundness-constrained cost dominance",
        "eps": EPS, "delta": DELTA, "regimes": REGIMES,
        "results": out,
        "overturned_verdicts": total_naive - total_sound,
        "total_naive_verdicts": total_naive,
        "total_sound_verdicts": total_sound,
        "seed_level": {
            "naive_feasible": seed_naive,
            "sound_feasible": seed_sound,
            "overturned": seed_naive - seed_sound,
        },
        "meta_critique": (
            "The cheap-false-accept budget is measured on the same held-out "
            "tasks used for accuracy, so it is a consistency constraint on the "
            "feasibility predicate, not an independent deployment guarantee. "
            "Frontier errors and cheap errors are distinguished by ledger "
            "stage, which requires the controller to expose fallback calls "
            "honestly; an orchestrator that hides fallbacks would evade the "
            "budget. The simulator's task families still share one latent "
            "difficulty generator, so cross-domain semantic generalization "
            "remains untested without real model pairs."
        ),
    }
    path = ROOT / "results" / "soundness_constrained_feasibility.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nNaive feasible (regime x method): {total_naive}, "
          f"sound feasible: {total_sound}, overturned: {total_naive - total_sound}")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
