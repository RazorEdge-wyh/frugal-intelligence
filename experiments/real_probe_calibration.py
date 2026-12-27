"""Back-calibrate the cost-dominated boundary with real measured judge tokens.

Uses the measured footprint from ``results/real_judge_probe_v2.json``
(json_schema: 62.8 input + 11.0 output tokens, 4/4 compliance, 4/4 correct on
two paired tasks) to replace the simulator's conservative 140+24 assumption,
and maps the honest-judge feasibility boundary at that footprint.

Caveat: n=2 paired tasks on a single anonymous endpoint.  This is a parameter
calibration, not an empirical cost-dominance result.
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
from frugal.eval.runner import ExperimentConfig
from frugal.types import Price

DEV, TEST = split_tasks("dev"), split_tasks("test")
EPS = 0.05
PROBE = json.loads((ROOT / "results" / "real_judge_probe_v2.json").read_text(encoding="utf-8"))


def evaluate(seed: int, t_in: int, t_out: int, alpha: float,
             r_price: float | None = None, cap: float = 1.0) -> dict:
    b = DistillateBank.build([t.prompt for t in DEV], build_runner(ExperimentConfig(seed=seed)).strong,
                             build_mode="per_card")
    cfg = ExperimentConfig(seed=seed, distillate_bank=b, distill_n_uses=600, method_params={
        "hybrid_distill": {
            "n_samples": 4, "teacher_input_tokens": t_in,
            "teacher_output_tokens": t_out,
            "judge_mode": "blind_coupled", "judge_compute_alpha": alpha,
            "judge_capability": cap, "teacher_fallback": True,
        }
    })
    if r_price is not None:
        sp = cfg.strong_profile.price
        cfg.weak_profile.price = Price(
            input_per_m=sp.input_per_m * r_price,
            output_per_m=sp.output_per_m * r_price,
            cached_input_per_m=sp.cached_input_per_m * r_price,
        )
    rows = build_runner(cfg).run_all(["direct_strong", "hybrid_distill"], TEST)
    out = {}
    for name, rs in rows.items():
        out[name] = {
            "accuracy": sum(x.correct for x in rs) / len(rs),
            "cost": sum(x.meta["cost_usd_allin"] for x in rs) / len(rs),
        }
    s = out["direct_strong"]
    h = out["hybrid_distill"]
    return {
        "accuracy": round(h["accuracy"], 4),
        "strong_accuracy": round(s["accuracy"], 4),
        "cost_ratio": round(h["cost"] / s["cost"], 4),
        "cost_feasible": h["accuracy"] >= s["accuracy"] - EPS and h["cost"] < s["cost"],
    }


def main() -> None:
    js = PROBE["by_strategy"]["json_schema"]
    t_in = int(round(js["mean_input_tokens"]))
    t_out = int(round(js["mean_output_tokens"]))
    print(f"Real json_schema footprint: {t_in}+{t_out} tokens")
    grid = {}
    for r_price in (0.03, 0.08, 0.15, 0.30, 0.50, 1.00):
        for alpha in (0.0, 0.25, 0.50, 0.75, 1.0):
            r = evaluate(20261225, t_in, t_out, alpha, r_price=r_price)
            grid[f"r={r_price}_alpha={alpha}"] = r
    feas = sum(1 for v in grid.values() if v["cost_feasible"])
    print(f"Real-footprint feasibility: {feas}/{len(grid)}")
    # 15-seed at r=0.04, alpha in {0.25, 0.5, 0.75}
    multiseed = {}
    for alpha in (0.25, 0.50, 0.75):
        rows = [evaluate(20261225 + i, t_in, t_out, alpha, r_price=0.04) for i in range(15)]
        multiseed[str(alpha)] = {
            "mean_accuracy": round(sum(x["accuracy"] for x in rows) / 15, 4),
            "mean_cost_ratio": round(sum(x["cost_ratio"] for x in rows) / 15, 4),
            "feasible_seeds": sum(1 for x in rows if x["cost_feasible"]),
        }
        print(f"15seed alpha={alpha}: {multiseed[str(alpha)]}")
    out = {
        "claim": "Real-API footprint back-calibration of the honest-judge boundary",
        "measured_footprint": {"t_in": t_in, "t_out": t_out,
                               "protocol_compliance": js["protocol_compliance"],
                               "sensitivity": js["sensitivity"],
                               "specificity": js["specificity"], "n_pairs": 2},
        "boundary_grid": grid,
        "multiseed_15": multiseed,
        "meta_critique": (
            "This uses a measured token footprint from 2 paired tasks on one "
            "anonymous model; it does not establish that a frontier judge "
            "achieves 100% sensitivity/specificity in general.  What it does "
            "establish is that our earlier 140+24 judge-input assumption was "
            "conservative relative to constrained JSON-schema verdicts, and "
            "the cost-dominance boundary widens accordingly."
        ),
    }
    path = ROOT / "results" / "real_probe_calibration.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
