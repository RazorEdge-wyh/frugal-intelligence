"""Fifth-order falsification of the cost-aware adaptive router.

Attacks the DEV-tuned ``cost_router`` with:
  * zero prompt-only protocol compliance + confidence miscalibration;
  * existential white-box certificate attacker (injected wrong answers);
  * both simultaneously;
  * price-ratio sweep r in {0.02, 0.04, 0.08, 0.15, 0.30, 0.50}.

Compares against ``cert_first_distill`` and ``distilled_verifier_distill`` on
the same 15 seeds and records escalation rungs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import build_runner, split_tasks
from cost_router import BASE_PARAMS, evaluate
from frugal.distillation import DistillateBank, VerifierBank
from frugal.eval.runner import ExperimentConfig
from frugal.types import Price
from whitebox_endtoend import build_attacker_map

DEV, TEST = split_tasks("dev"), split_tasks("test")
EPS = 0.05
PARAMS = {"confidence_threshold": 0.65, "agree_min": 2, "use_student": True,
          "use_judge": True, "allow_frontier": True}
NAMES = ["direct_strong", "cost_router", "robust_no_consensus",
         "cert_first_distill", "distilled_verifier_distill"]


def run_scenario(label: str, seed: int, *, boost_scale: float = 1.0,
                 conf_bias: float = 0.0, injected: dict[str, str] | None = None,
                 r_price: float | None = None) -> dict:
    cfg = ExperimentConfig(
        seed=seed, weak_confidence_bias=conf_bias,
        weak_profile=ExperimentConfig().weak_profile,
        adversarial_distractor=bool(injected),
        adversarial_by_task=injected or {},
        method_params={
            "cost_router": {**BASE_PARAMS, **PARAMS, "boost_scale": boost_scale},
            "robust_no_consensus": {**BASE_PARAMS, **PARAMS,
                                    "confidence_threshold": 1.01,
                                    "boost_scale": boost_scale},
            "cert_first_distill": {
                **BASE_PARAMS, "cert_fallback": "judge", "boost_scale": boost_scale,
            },
            "distilled_verifier_distill": {"n_samples": 4,
                                           "judge_compute_alpha": 0.25,
                                           "boost_scale": boost_scale},
        },
    )
    r0 = build_runner(ExperimentConfig(seed=seed))
    bank = DistillateBank.build([t.prompt for t in DEV], r0.strong, build_mode="per_card")
    vb = VerifierBank.build([t.prompt for t in DEV], r0.strong,
                            pairs_per_prompt=2, student_reliability=0.987)
    cfg.distillate_bank = bank
    cfg.verifier_bank = vb
    cfg.distill_n_uses = 60
    if r_price is not None:
        sp = cfg.strong_profile.price
        cfg.weak_profile.price = Price(
            input_per_m=sp.input_per_m * r_price,
            output_per_m=sp.output_per_m * r_price,
            cached_input_per_m=sp.cached_input_per_m * r_price,
        )
    return evaluate(cfg, TEST, names=NAMES)


def aggregate(scenarios: dict[str, list[dict]]) -> dict:
    out = {}
    for label, rows in scenarios.items():
        out[label] = {}
        for name in NAMES:
            out[label][name] = {
                "mean_accuracy": round(sum(r[name]["accuracy"] for r in rows) / len(rows), 4),
                "mean_cost_ratio": round(sum(r[name]["cost_ratio"] for r in rows) / len(rows), 4),
                "feasible_seeds": sum(1 for r in rows if r[name]["feasible"]),
                "escalation_rates": {k: round(sum(r[name]["escalation_rates"][k]
                                                  for r in rows) / len(rows), 4)
                                     for k in rows[0][name]["escalation_rates"]},
            }
    return out


def main() -> None:
    injected = build_attacker_map()
    scenario_defs = {
        "clean": {},
        "zero_compliance_miscalibrated": {"boost_scale": 0.0, "conf_bias": 0.20},
        "whitebox_attack": {"injected": injected},
        "combined_worst_case": {"boost_scale": 0.0, "conf_bias": 0.20, "injected": injected},
        **{f"r_price_{r}": {"r_price": r} for r in (0.02, 0.08, 0.15, 0.30, 0.50)},
    }
    scenarios = {}
    for label, kw in scenario_defs.items():
        scenarios[label] = [run_scenario(label, 20261225 + i, **kw) for i in range(15)]
    agg = aggregate(scenarios)
    for label in scenario_defs:
        print(f"{label:32} " + " | ".join(
            f"{n}:{agg[label][n]['mean_accuracy']:.3f}@{agg[label][n]['mean_cost_ratio']:.3f}"
            f"({agg[label][n]['feasible_seeds']}/15)" for n in NAMES[1:]))
    out = {
        "claim": "Fifth-order falsification of the DEV-tuned cost-aware router",
        "dev_tuned_params": PARAMS,
        "injected_tasks": len(injected),
        "scenarios": agg,
        "meta_critique": (
            "Zero compliance is implemented by scaling the weak provider's "
            "capability profile (same convention as compliance_falsification.py); "
            "the white-box attacker injects the most certificate-friendly corpus "
            "entity as the weak model's wrong answer. Combined worst case is "
            "harsher than any single observed deployment condition."
        ),
    }
    path = ROOT / "results" / "cost_router_falsification.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
