"""Twelfth-order audit: defences when bare-answer normalisation is unavailable.

Tenth-order Theorem 16 showed that presentation-normalised judging
(``judge_bare_answer``) removes anchoring at zero cost, but explicitly noted
that open-ended tasks have no canonical short answer and therefore cannot use
that defence.  This order evaluates two literature-grounded alternatives on
both the benchmark mix and fresh certificate-free OOD traffic:

* ``evidence_lock``: PROOF-BEFORE-PREFERENCE (Tapwal et al. arXiv:2605.23970) —
  the judge emits its own locked answer before deciding, billed as extra
  output tokens, which blocks the presentation cue;
* ``votes2``: two independent judge draws on distinct RNG streams must both
  accept, reducing the anchored false-accept probability from $a$ to $a^2$
  at 2× judge spend on escalated tasks.

We report naive and soundness-constrained feasibility (Eleventh-order budget
$\\mathrm{CFA}\\le\\mathrm{FE}+0.05$) so the accuracy/cost trade-off of each
defence is visible rather than hidden behind a single score.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from certificate_mix_phase import classify, method_params
from common import build_runner, split_tasks
from frugal.distillation import DistillateBank, VerifierBank
from frugal.eval.runner import ExperimentConfig, load_skills
from ood_generalization import generate
from soundness_constrained_feasibility import DELTA, EPS, NAMES, evaluate

DEV, TEST = split_tasks("dev"), split_tasks("test")
DEFENCES = {
    "raw": {},
    "bare_answer": {"judge_bare_answer": True},
    "evidence_lock": {"judge_evidence_lock": True},
    "votes2": {"judge_votes": 2},
    "lock+votes2": {"judge_evidence_lock": True, "judge_votes": 2},
}
ANCHORS = [0.0, 0.30]
COHORTS = ["benchmark", "ood_none"]


def build_cfg(seed: int, anchor: float, defence: dict, bank: DistillateBank,
              vb: VerifierBank) -> ExperimentConfig:
    params = method_params()
    params["coverage_gated_router"] = dict(params["cost_router"])
    params["robust_no_consensus"] = {**params["cost_router"], "confidence_threshold": 1.01}
    for name in params:
        params[name]["judge_anchor_bias"] = anchor
        params[name]["detectability_weight"] = 1.0
        params[name].update(defence)
    return ExperimentConfig(
        seed=seed, weak_polish=1.6,
        distillate_bank=bank, verifier_bank=vb, distill_n_uses=60,
        method_params=params,
    )


def summarise(rows: list[dict]) -> dict:
    out = {}
    for name in NAMES:
        out[name] = {
            "mean_accuracy": round(sum(r[name]["accuracy"] for r in rows) / len(rows), 4),
            "mean_cost_ratio": round(sum(r[name]["cost_ratio"] for r in rows) / len(rows), 4),
            "mean_cheap_false_accept": round(
                sum(r[name]["cheap_false_accept_rate"] for r in rows) / len(rows), 4),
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
    for cohort in COHORTS:
        out[cohort] = {}
        for anchor in ANCHORS:
            out[cohort][f"{anchor:.2f}"] = {}
            for def_name, defence in DEFENCES.items():
                rows = []
                for i in range(15):
                    cfg = build_cfg(20261225 + i, anchor, defence, bank, vb)
                    if cohort == "ood_none":
                        rows.append(evaluate(cfg, ood_none, corpus=ood_docs, skills=skills))
                    else:
                        rows.append(evaluate(cfg, TEST, skills=skills))
                s = summarise(rows)
                out[cohort][f"{anchor:.2f}"][def_name] = s
                cr = s["cost_router"]
                cf = s["cert_first_distill"]
                hy = s["hybrid_distill"]
                print(f"{cohort:9} β={anchor:.2f} {def_name:14} "
                      f"router={cr['mean_accuracy']:.4f}@{cr['mean_cost_ratio']:.3f}"
                      f"({cr['sound_feasible_seeds']}/15) "
                      f"cert={cf['mean_accuracy']:.4f}@{cf['mean_cost_ratio']:.3f}"
                      f"({cf['sound_feasible_seeds']}/15) "
                      f"hybrid={hy['mean_accuracy']:.4f}@{hy['mean_cost_ratio']:.3f}"
                      f"({hy['sound_feasible_seeds']}/15)")

    result = {
        "claim": "Twelfth-order audit: open-ended judge defences under anchoring",
        "defences": DEFENCES,
        "anchors": ANCHORS,
        "eps": EPS, "delta": DELTA,
        "results": out,
        "meta_critique": (
            "Evidence-lock and two-vote judging are modelled as independent "
            "protocol interventions on the same judge capability; in practice "
            "a judge asked to solve before judging may still anchor on its "
            "own emitted answer, and correlated vote errors weaken the "
            "a^2 reduction. Bare-answer normalisation remains strictly cheaper "
            "wherever a canonical short answer exists."
        ),
    }
    path = ROOT / "results" / "open_ended_judge_defence.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
