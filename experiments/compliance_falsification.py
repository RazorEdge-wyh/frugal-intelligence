"""Does cost-dominated distillation survive zero prompt-only compliance?

Humains-Junior (arXiv:2510.25933) found prompt-only scaffolding on a small
model was not significant (p = 0.08, +3.5pp); protocol-compliance fine-tuning
was required.  Our ``EXO`` and distillation methods grant prompt-only
capability boosts.  This script sets ``boost_scale = 0`` (no scaffold boost at
all) *and* applies weak-confidence miscalibration (bias 0.20, noise 0.25),
then asks which cost-dominated mechanisms still reach parity at lower cost.

If a mechanism survives ``boost_scale = 0``, its advantage comes from
verification/certificates/teacher signals rather than prompt compliance.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import build_runner, split_tasks
from frugal.distillation import DistillateBank, VerifierBank
from frugal.eval.runner import ExperimentConfig

DEV, TEST = split_tasks("dev"), split_tasks("test")
EPS = 0.05
SEEDS = [20261225 + i for i in range(15)]


def banks(seed: int):
    r = build_runner(ExperimentConfig(seed=seed))
    return (DistillateBank.build([t.prompt for t in DEV], r.strong, build_mode="per_card"),
            VerifierBank.build([t.prompt for t in DEV], r.strong,
                               pairs_per_prompt=2, student_reliability=0.987))


def params(scale: float) -> dict:
    hy = {"n_samples": 6, "teacher_input_tokens": 140, "teacher_output_tokens": 24,
          "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
          "teacher_fallback": True, "boost_scale": scale}
    return {
        "offline_distill": {"boost_scale": scale},
        "hybrid_distill": hy,
        "cert_first_distill": {
            "n_samples": 4, "cert_fallback": "judge", "boost_scale": scale,
            "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
        },
        "distilled_verifier_distill": {
            "n_samples": 4, "judge_compute_alpha": 0.25, "boost_scale": scale,
        },
        "tool_oracle_distill": {
            "n_samples": 4, "confidence_threshold": 0.75, "boost_scale": scale,
        },
    }


def evaluate(seed: int, scale: float, bias: float = 0.20, noise: float = 0.25,
             n_uses: int = 600) -> dict:
    b, vb = banks(seed)
    cfg = ExperimentConfig(seed=seed, distillate_bank=b, verifier_bank=vb,
                           distill_n_uses=n_uses, method_params=params(scale),
                           weak_confidence_bias=bias)
    cfg.weak_profile.confidence_noise = noise
    names = ["direct_strong", "offline_distill", "hybrid_distill",
             "cert_first_distill", "distilled_verifier_distill", "tool_oracle_distill"]
    rows = build_runner(cfg).run_all(names, TEST)
    out = {}
    for name, rs in rows.items():
        n = len(rs)
        out[name] = {
            "accuracy": sum(x.correct for x in rs) / n,
            "cost": sum(x.meta["cost_usd_allin"] for x in rs) / n,
        }
    s = out["direct_strong"]
    s_cost = s["cost"]
    for v in out.values():
        v["cost_ratio"] = v["cost"] / s_cost
        v["cost_feasible"] = v["accuracy"] >= s["accuracy"] - EPS and v["cost"] < s_cost
        v.pop("cost")
    return out


def main() -> None:
    grid = {}
    for scale in (0.0, 0.25, 0.50, 0.75, 1.0):
        rows = [evaluate(seed, scale) for seed in SEEDS]
        summary = {}
        for name in rows[0]:
            summary[name] = {
                "mean_accuracy": round(sum(r[name]["accuracy"] for r in rows) / len(rows), 4),
                "mean_cost_ratio": round(sum(r[name]["cost_ratio"] for r in rows) / len(rows), 4),
                "feasible_seeds": sum(1 for r in rows if r[name]["cost_feasible"]),
            }
        grid[str(scale)] = summary
        print(f"boost_scale={scale:.2f} strong={summary['direct_strong']['mean_accuracy']:.4f}")
        for name in ("offline_distill", "hybrid_distill", "cert_first_distill",
                     "distilled_verifier_distill", "tool_oracle_distill"):
            v = summary[name]
            print(f"  {name:26} acc={v['mean_accuracy']:.4f} cost×={v['mean_cost_ratio']:.3f} "
                  f"ok={v['feasible_seeds']}/15")
    out = {
        "claim": "Cost-dominated distillation under zero prompt-only compliance + confidence miscalibration",
        "attack": "boost_scale in {0,0.25,0.5,0.75,1.0}, weak_confidence_bias=0.20, noise=0.25, 15 seeds",
        "grid": grid,
        "meta_critique": (
            "boost_scale=0 models Humains-Junior's prompt-only non-significance "
            "as an upper-bound compliance attack.  Even here the frontier judge "
            "and deterministic certificates remain available, so survival at "
            "scale=0 does NOT mean an arbitrary off-the-shelf weak model can "
            "profit: it requires a verifier-adapted frontier (or a trained "
            "student verifier) and short, checkable outputs."
        ),
    }
    path = ROOT / "results" / "compliance_falsification.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
