"""Real-world 2026-12-27 pricing / capability anchored case study.

Data provenance (verified 2026-12-27 GMT+8):
  * Prices: modelpricing.io/prices (checked 2026-12-27), llmapiprices.xyz
    (updated 2026-12-26), aitoolset.xyz/compare/llm-api-pricing
    (verified 2026-12-27), runyard.dev/llms (OpenRouter snapshot).
  * GPQA scores: pricepertoken.com/leaderboards/benchmark/gpqa
    (updated 2026-12-27).

IMPORTANT: prices and GPQA scores are *published external data*, not our
measurements.  Our mechanisms were validated on a synthetic 120-task
benchmark with a mechanistic provider, NOT on GPQA or on the named models.
Everything below is an explicitly assumption-driven economic calculation
showing what the theorems imply IF those published prices/capabilities and
our measured controller overheads transfer.  It is a case study, not an
empirical claim of parity on GPQA.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from frugal.planner import PlanInput, estimate, recommend

# (name, input $/1M, output $/1M, GPQA % or None)
PAIRS = [
    ("GPT-6 Astra (frontier)", 10.0, 50.0, 96.1),
    ("GPT-6 Luna (budget)", 0.10, 0.50, 91.1),
    ("Claude Opus 5.5 (frontier)", 4.0, 20.0, None),
    ("Claude Haiku 5.5 (budget)", 0.10, 0.50, None),
    ("GPT-5.6 Sol (frontier)", 5.0, 30.0, 94.1),
    ("GPT-5.6 Luna (budget)", 0.20, 1.20, 91.1),
    ("Gemini 3.8 Flash (budget)", 0.375, 1.875, 95.3),
    ("GPT-5.4 Nano (budget)", 0.10, 0.625, 81.7),
    ("GPT-5 Nano (budget)", 0.05, 0.40, 67.6),
    ("GLM-5.3 Flash (budget)", 0.075, 0.25, 91.2),
    ("DeepSeek V4.1 Flash (budget)", 0.05, 0.24, None),
    ("Qwen3.8 Flash (budget)", 0.15, 0.47, 92.3),
]
FRONTIER = "GPT-6 Astra (frontier)"


def blended(inp: float, out: float, w_in: float = 3.0) -> float:
    return (w_in * inp + out) / (w_in + 1.0)


def main() -> None:
    table = {n: {"input": i, "output": o, "gpqa": g, "blend3to1": round(blended(i, o), 4)}
             for n, i, o, g in PAIRS}
    f = table[FRONTIER]
    ratios = {}
    for name, row in table.items():
        if name == FRONTIER:
            continue
        ratios[name] = {
            "r_input": round(row["input"] / f["input"], 5),
            "r_output": round(row["output"] / f["output"], 5),
            "r_blend3to1": round(row["blend3to1"] / f["blend3to1"], 5),
            "gpqa_gap_pp": (round(f["gpqa"] - row["gpqa"], 1)
                            if row["gpqa"] is not None else None),
        }

    # Theorem 9 / 11 headroom under the real Astra/Luna price ratio.
    # Assumptions (explicit, not measured on named models):
    #   t_H = 1200 frontier reasoning tokens (typical short CoT on hard QA)
    #   t_L = 120 cheap-tier tokens per sample
    #   t_J = 140 + 24 frontier judge tokens (real json_schema probe: 63 + 11)
    #   n = 4 samples, cert gate + honest short judge, amortised B/N = 0.01 t_H
    assumptions = {
        "t_H_frontier_tokens": 1200,
        "t_L_cheap_tokens_per_sample": 120,
        "n_samples": 4,
        "judge_in_tokens": 63,
        "judge_out_tokens": 11,
        "amortised_fraction_of_tH": 0.01,
        "eps_parity": 0.05,
        "price_ratio_r": 0.0125,
        "cheap_blended_cost_fraction": round(0.0125 * 4 * 120 / 1200, 5),
        "judge_cost_fraction": round((63 + 11) / 1200, 5),
    }
    headroom = (1.0 - assumptions["amortised_fraction_of_tH"]
                - assumptions["cheap_blended_cost_fraction"]
                - assumptions["judge_cost_fraction"])
    # Maximum cheap tokens per task if judge spend is fixed.
    max_tL = (assumptions["t_H_frontier_tokens"] * (1 - assumptions["amortised_fraction_of_tH"])
              - (assumptions["judge_in_tokens"] + assumptions["judge_out_tokens"])) / (
                  assumptions["price_ratio_r"] * assumptions["n_samples"])
    # Maximum judge input tokens at given r, n, t_L (Theorem 9 floor).
    max_judge_in = (assumptions["t_H_frontier_tokens"] * (1 - assumptions["amortised_fraction_of_tH"])
                    - assumptions["price_ratio_r"] * assumptions["n_samples"]
                    * assumptions["t_L_cheap_tokens_per_sample"]
                    - assumptions["judge_out_tokens"])

    # Planner recommendation for the real Astra/Luna pair under the
    # conservative capability assumptions of our simulator (q_strong=0.917,
    # q_weak=0.62), then under an optimistic GPQA-anchored pair (0.961, 0.911).
    p_conservative = PlanInput(r_price=0.0125, q_strong=0.917, q_weak=0.62,
                               t_strong=1200.0, t_weak_sample=120.0, n_samples=4,
                               judge_in=63.0, judge_out=11.0,
                               judge_out_ref=252.0 * (1200.0 / 323.7),
                               judge_capability=1.0, judge_alpha=0.25)
    p_gpqa = PlanInput(r_price=0.0125, q_strong=0.961, q_weak=0.911,
                       t_strong=1200.0, t_weak_sample=120.0, n_samples=4,
                       judge_in=63.0, judge_out=11.0,
                       judge_out_ref=252.0 * (1200.0 / 323.7),
                       judge_capability=1.0, judge_alpha=0.25)
    planner = {
        "simulator_conservative_capabilities": recommend(p_conservative),
        "gpqa_anchored_capabilities": recommend(p_gpqa),
    }

    # Sensitivity: break-even r at which cheap tokens alone exhaust t_H.
    r_break = (1.0 - assumptions["amortised_fraction_of_tH"]
               - assumptions["judge_cost_fraction"]) / (assumptions["n_samples"]
                                                        * assumptions["t_L_cheap_tokens_per_sample"]
                                                        / assumptions["t_H_frontier_tokens"])

    out = {
        "claim": "Real 2026-12-27 pricing/capability anchored economic case study",
        "data_sources": {
            "prices": ["modelpricing.io/prices (2026-12-27)", "llmapiprices.xyz (2026-12-26)",
                       "aitoolset.xyz/compare/llm-api-pricing (2026-12-27)",
                       "runyard.dev/llms (OpenRouter snapshot)"],
            "gpqa": "pricepertoken.com/leaderboards/benchmark/gpqa (2026-12-27)",
        },
        "pricing_table": table,
        "price_ratios_vs_frontier": ratios,
        "assumptions": assumptions,
        "theorem_11_headroom_fraction": round(headroom, 5),
        "max_cheap_tokens_per_task": round(max_tL, 1),
        "max_judge_input_tokens": round(max_judge_in, 1),
        "r_break_even_cheap_only": round(r_break, 5),
        "planner_scenarios": planner,
        "meta_critique": (
            "Published prices and GPQA scores are external facts; the controller "
            "overheads, certificate coverage and judge behaviour are measured on "
            "our synthetic benchmark with a mechanistic provider, NOT on these "
            "named models. The 5pp GPQA gap between GPT-6 Astra (96.1%) and "
            "GPT-6 Luna (91.1%) at r=0.0125 makes the *economic* headroom very "
            "large, but whether a short frontier judge can actually close a 5pp "
            "GPQA gap on graduate science questions remains unmeasured and is "
            "likely harder than our synthetic benchmark. These numbers are a "
            "budgeting envelope, not a demonstrated GPQA parity result."
        ),
    }
    path = ROOT / "results" / "real_pricing_case_study.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Price ratios vs GPT-6 Astra (blended 3:1):")
    for k, v in ratios.items():
        print(f"  {k:32} r={v['r_blend3to1']:.4f} gpqa_gap={v['gpqa_gap_pp']}")
    print(f"\nHeadroom={headroom:.4f} | max_tL={max_tL:.0f}t | max_judge_in={max_judge_in:.0f}t "
          f"| r_break={r_break:.4f}")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
