"""Sixth-order stress: weak-error detectability and the verification bottleneck.

Zhou et al. (ICLR 2026, arXiv:2509.17995) show that weak-model errors differ
widely in how detectable they are to a stronger verifier.  Our earlier
simulator implicitly assumed all wrong answers are equally checkable.  This
experiment adds an explicit environment-side ``Task.detectability`` and
modulates the short judge's effective solve probability by it
(``detectability_weight=1.0``), then sweeps mean detectability from 0 to 1.

Low detectability means the short frontier judge abstains more often, so more
tasks reach the full frontier fallback: accuracy is preserved but cost rises.
This isolates the *economic* cost of hard-to-verify errors.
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
from cost_router import BASE_PARAMS, evaluate
from frugal.distillation import DistillateBank, VerifierBank
from frugal.eval.runner import ExperimentConfig

DEV, TEST = split_tasks("dev"), split_tasks("test")
EPS = 0.05
NAMES = ["direct_strong", "cost_router", "robust_no_consensus", "cert_first_distill",
         "distilled_verifier_distill", "hybrid_distill"]


def make_tasks(level: float | None) -> list:
    if level is None:
        # Heterogeneous: hard tasks are less detectable (realistic proxy).
        return [replace(t, detectability=max(0.05, 1.0 - t.difficulty)) for t in TEST]
    return [replace(t, detectability=level) for t in TEST]


def run_level(label: str, tasks: list, seed: int, *,
              hostile: bool = False) -> dict:
    r0 = build_runner(ExperimentConfig(seed=seed))
    bank = DistillateBank.build([t.prompt for t in DEV], r0.strong, build_mode="per_card")
    vb = VerifierBank.build([t.prompt for t in DEV], r0.strong,
                            pairs_per_prompt=2, student_reliability=0.987)
    bs = 0.0 if hostile else 1.0
    cfg = ExperimentConfig(
        seed=seed, distillate_bank=bank, verifier_bank=vb, distill_n_uses=60,
        weak_confidence_bias=0.20 if hostile else 0.0,
        method_params={
            "cost_router": {**BASE_PARAMS, "confidence_threshold": 0.65,
                            "agree_min": 2, "use_student": True, "use_judge": True,
                            "allow_frontier": True, "detectability_weight": 1.0,
                            "boost_scale": bs},
            "robust_no_consensus": {**BASE_PARAMS, "confidence_threshold": 1.01,
                                    "use_student": True, "use_judge": True,
                                    "allow_frontier": True, "detectability_weight": 1.0,
                                    "boost_scale": bs},
            "cert_first_distill": {**BASE_PARAMS, "cert_fallback": "judge",
                                   "detectability_weight": 1.0, "boost_scale": bs},
            "distilled_verifier_distill": {"n_samples": 4, "judge_compute_alpha": 0.25,
                                           "detectability_weight": 1.0, "boost_scale": bs},
            "hybrid_distill": {
                "n_samples": 6, "teacher_input_tokens": 140, "teacher_output_tokens": 24,
                "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
                "teacher_fallback": True, "detectability_weight": 1.0,
                "boost_scale": bs,
            },
        },
    )
    return evaluate(cfg, tasks, names=NAMES)


def main() -> None:
    levels = {"0.00": 0.0, "0.25": 0.25, "0.50": 0.50,
              "0.75": 0.75, "1.00": 1.0, "heterogeneous": None}
    out = {}
    for label, lvl in list(levels.items()) + [("0.00_hostile", 0.0)]:
        hostile = label.endswith("_hostile")
        rows = [run_level(label, make_tasks(lvl), 20261225 + i, hostile=hostile)
                for i in range(15)]
        out[label] = {}
        for name in NAMES:
            out[label][name] = {
                "mean_accuracy": round(sum(r[name]["accuracy"] for r in rows) / 15, 4),
                "mean_cost_ratio": round(sum(r[name]["cost_ratio"] for r in rows) / 15, 4),
                "feasible_seeds": sum(1 for r in rows if r[name]["feasible"]),
                "escalation_rates": {k: round(sum(r[name]["escalation_rates"][k]
                                                  for r in rows) / 15, 4)
                                     for k in rows[0][name]["escalation_rates"]},
            }
            v = out[label][name]
            print(f"  det={label:13} {name:26} acc={v['mean_accuracy']:.4f} "
                  f"cost×={v['mean_cost_ratio']:.3f} ok={v['feasible_seeds']}/15")
    result = {
        "claim": "Sixth-order stress: weak-error detectability vs cost dominance",
        "detectability_weight": 1.0,
        "levels": out,
        "meta_critique": (
            "Detectability is a latent environment parameter varied exogenously "
            "rather than derived from real question semantics; it models the "
            "cost of judge abstention on hard-to-verify errors (Zhou et al. "
            "arXiv:2509.17995), not a measured property of named models."
        ),
    }
    path = ROOT / "results" / "detectability_stress.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
