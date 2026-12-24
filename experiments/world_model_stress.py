#!/usr/bin/env python3
"""World-model stress test: question the simulator's own generative assumptions.

A1–A8 attack the *claim* inside one world model.  This script attacks the
world model itself by perturbing:
  * copula_rho: error correlation between weak and strong tiers,
  * eta_base / eta_scale: how much external information can substitute for
    parametric capacity,
  * weakest_weight: severity of error propagation along reasoning chains,
  * strong_verbosity: how many tokens the frontier model emits per step,
  * scale_diff: difficulty sharpness of the IRT threshold.

If the conclusion evaporates under a small perturbation, it is an artefact of
our modelling choices rather than a robust property of external scaffolding.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import build_runner, split_tasks
from frugal.eval.runner import ExperimentConfig
from frugal.providers.base import ModelProfile
from frugal.providers.simulated import SimulatedProvider

TASKS = split_tasks("test")
FROZEN = json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))


def check(label: str, **sim_kwargs) -> dict:
    cfg = ExperimentConfig(method_params={"exo": FROZEN})
    runner = build_runner(cfg)
    strong_verbosity = sim_kwargs.pop("strong_verbosity", None)
    wprof, sprof = cfg.weak_profile, cfg.strong_profile
    if strong_verbosity is not None:
        sprof = ModelProfile(
            model_id=sprof.model_id, capabilities=sprof.capabilities,
            price=sprof.price, input_tokens_base=sprof.input_tokens_base,
            output_tokens_base=sprof.output_tokens_base,
            verbosity=strong_verbosity, confidence_noise=sprof.confidence_noise,
        )
    runner.weak = SimulatedProvider(wprof, seed=cfg.seed, **sim_kwargs)
    runner.strong = SimulatedProvider(sprof, seed=cfg.seed + 1, **sim_kwargs)
    exo = runner.run("exo", TASKS)
    strong = runner.run("direct_strong", TASKS)
    e_acc = sum(x.correct for x in exo) / len(exo)
    s_acc = sum(x.correct for x in strong) / len(strong)
    e_tok = sum(x.usage.total for x in exo) / len(exo)
    s_tok = sum(x.usage.total for x in strong) / len(strong)
    return {
        "world": label,
        "gap": round(s_acc - e_acc, 4),
        "token_saving": round(1 - e_tok / s_tok, 4),
        "exo_acc": round(e_acc, 4), "strong_acc": round(s_acc, 4),
        "exo_tok": round(e_tok, 1), "strong_tok": round(s_tok, 1),
        "under_budget": e_tok < s_tok,
        "within_5pp": (s_acc - e_acc) <= 0.05,
    }


def main() -> None:
    rows = [check("baseline")]
    for rho in (0.0, 0.25, 0.80, 0.95):
        rows.append(check(f"copula_rho={rho}", copula_rho=rho))
    for eta in (0.15, 0.25, 0.85, 1.0):
        # Keep eta_base + eta_scale == 1 so only externalisability sensitivity changes
        rows.append(check(f"eta_base={eta}", eta_base=eta, eta_scale=1.0 - eta))
    for ww in (0.0, 0.15, 0.60, 0.85):
        rows.append(check(f"weakest_weight={ww}", weakest_weight=ww))
    for v in (1.00, 1.15, 1.55, 1.80):
        rows.append(check(f"strong_verbosity={v}", strong_verbosity=v))
    for sd in (0.10, 0.16, 0.30, 0.40):
        rows.append(check(f"scale_diff={sd}", scale_diff=sd))

    n = len(rows)
    both = sum(1 for r in rows if r["under_budget"] and r["within_5pp"])
    budgets = sum(1 for r in rows if r["under_budget"])
    out = ROOT / "results" / "world_model_stress.json"
    out.write_text(json.dumps({
        "note": "Structural falsification of the simulator's own assumptions.",
        "n_worlds": n, "under_budget": budgets, "near_parity_and_under_budget": both,
        "rows": rows,
    }, indent=2), encoding="utf-8")
    print("world                      gap     saving   exo_acc  strong_acc  exo_t  strong_t  budget  5pp")
    for r in rows:
        print(f"{r['world']:25s} {r['gap']:+.3f}  {r['token_saving']:+6.1%}  "
              f"{r['exo_acc']:.3f}    {r['strong_acc']:.3f}     {r['exo_tok']:5.1f}  "
              f"{r['strong_tok']:5.1f}  {str(r['under_budget']):6s}  {r['within_5pp']}")
    print(f"\nunder budget: {budgets}/{n} | near parity AND under budget: {both}/{n}")


if __name__ == "__main__":
    main()
