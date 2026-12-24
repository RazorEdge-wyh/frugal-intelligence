#!/usr/bin/env python3
"""Feasibility phase diagram for the strict token-dominated inequality.

After fixing the shared-noise copula bug and strengthening the frontier
baseline with concision, the naive headline claim (weak + EXO >= frontier
with fewer tokens) is FALSIFIED in expectation in the baseline world.  This
script maps the precise region where the inequality DOES hold, using expected
accuracy under latent probabilities (not single-seed CRN draws).

Decision variables:
  * capability gap: shift strong capabilities by ``d_strong`` relative to weak,
  * frontier verbosity ``v_H`` (frontier configured with concision 1.10 as the
    strongest fair baseline).

A cell is feasible iff
  E[acc(weak + EXO)] >= E[acc(strong + concision)] - 0.05
  AND T(weak + EXO) < T(strong + concision).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import build_runner, split_tasks
from oracle_ceiling import exact_knapsack
import re
from frugal.eval.runner import ExperimentConfig
from frugal.providers.base import ModelProfile
from frugal.providers.simulated import SimulatedProvider

TASKS = split_tasks("test")
FROZEN = json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))


def expected_exo(runner, exo_rows) -> float:
    """Mean latent p_correct of EXO's actual per-task execution path."""
    out = []
    for task, row in zip(TASKS, exo_rows):
        stages = {e.stage for e in row.events}
        if "exo_escalate" in stages or "exo_frontier_route" in stages:
            out.append(runner.strong.probability(task))
        else:
            p = None
            for e in row.events:
                if e.stage == "exo_weak" and "p_correct=" in str(e.detail):
                    p = float(str(e.detail).split("p_correct=")[1].split()[0])
            out.append(p if p is not None else runner.weak.probability(task))
    return sum(out) / len(out)


def cell(d_strong: float, v_h: float) -> dict:
    cfg = ExperimentConfig(method_params={"exo": FROZEN})
    r = build_runner(cfg)
    wp = cfg.weak_profile
    sp = cfg.strong_profile
    w_caps = {k: max(0.0, min(1.0, v)) for k, v in wp.capabilities.items()}
    s_caps = {k: max(0.0, min(1.0, v + d_strong)) for k, v in sp.capabilities.items()}
    r.weak = SimulatedProvider(
        ModelProfile(model_id=wp.model_id, capabilities=w_caps, price=wp.price,
                     input_tokens_base=wp.input_tokens_base,
                     output_tokens_base=wp.output_tokens_base,
                     verbosity=wp.verbosity, confidence_noise=wp.confidence_noise),
        seed=cfg.seed,
    )
    r.strong = SimulatedProvider(
        ModelProfile(model_id=sp.model_id, capabilities=s_caps, price=sp.price,
                     input_tokens_base=sp.input_tokens_base,
                     output_tokens_base=sp.output_tokens_base,
                     verbosity=v_h, confidence_noise=sp.confidence_noise),
        seed=cfg.seed,
    )
    exo_rows = r.run("exo", TASKS)
    exo_acc = expected_exo(r, exo_rows)
    exo_tok = sum(x.usage.total for x in exo_rows) / len(exo_rows)
    # Strong + concision: the frontier itself uses a concise protocol (no
    # capability inflation); its expected accuracy is its latent p.
    strong_acc = sum(r.strong.probability(t) for t in TASKS) / len(TASKS)
    strong_rows = r.run("direct_strong", TASKS)
    # Concision multiplier 1.10 / 1.35 applied to output tokens only.
    concision_toks = []
    for x in strong_rows:
        in_tok = x.usage.input_tokens
        out_tok = int(round(x.usage.output_tokens * (1.10 / 1.35)))
        concision_toks.append(in_tok + out_tok)
    strong_conc_tok = sum(concision_toks) / len(concision_toks)
    gap = strong_acc - exo_acc
    saving = 1.0 - exo_tok / strong_conc_tok
    feasible = (gap <= 0.05) and (exo_tok < strong_conc_tok)

    # Oracle upper bound for this cell: exact 0/1 knapsack under the strict
    # token ceiling of the concision-optimised frontier.  Separates cells that
    # are impossible in principle from cells limited by our prompt-only router.
    weak_only = {**FROZEN, "escalation": False, "frontier_routing": False, "verification": False}
    r_weak = build_runner(ExperimentConfig(weak_provider=r.weak, strong_provider=r.strong,
                                           method_params={"exo": weak_only}))
    w_rows = r_weak.run("exo", TASKS)
    pL, t_weak, p_gain, extra = [], [], [], []
    for t, w, st_tok in zip(TASKS, w_rows, concision_toks):
        detail = " ".join(e.detail for e in w.events if e.stage == "exo_weak")
        m = re.search(r"p_correct=([0-9.]+)", detail)
        pl = float(m.group(1)) if m else (1.0 if w.correct else 0.0)
        ph = r.strong.probability(t)
        pL.append(pl)
        t_weak.append(w.usage.total)
        p_gain.append(max(0.0, ph - pl))
        extra.append(max(0, st_tok - w.usage.total))
    n = len(TASKS)
    budget = max(0, int(round((strong_conc_tok - 1) * n - sum(t_weak))))
    chosen = exact_knapsack(p_gain, extra, budget)
    oracle_acc = sum((1 - chosen[i]) * pL[i] + chosen[i] * r.strong.probability(TASKS[i])
                     for i in range(n)) / n
    oracle_feasible = (strong_acc - oracle_acc <= 0.05) and budget >= 0
    return {
        "d_strong": d_strong,
        "v_h": v_h,
        "expected_exo_acc": round(exo_acc, 4),
        "expected_strong_acc": round(strong_acc, 4),
        "gap": round(gap, 4),
        "exo_tokens": round(exo_tok, 1),
        "strong_concision_tokens": round(strong_conc_tok, 1),
        "token_saving": round(saving, 4),
        "feasible": feasible,
        "oracle_expected_acc": round(oracle_acc, 4),
        "oracle_feasible": oracle_feasible,
    }


def main() -> None:
    d_grid = [-0.20, -0.15, -0.10, -0.05, 0.0, 0.05]
    v_grid = [1.00, 1.10, 1.35, 1.55, 1.80, 2.20, 2.60]
    rows = [cell(d, v) for d in d_grid for v in v_grid]
    out = {
        "claim": "Map the exact (capability gap, frontier verbosity) region where weak+EXO satisfies strict token feasibility.",
        "baseline_reference": "d_strong=0.0, v_h=1.35",
        "grid_rows": rows,
        "n_feasible": sum(1 for r in rows if r["feasible"]),
        "n_total": len(rows),
        "meta_critique": (
            "Expected accuracy under latent p is used on both sides to remove CRN "
            "single-seed artefacts.  Concision is modelled as an output-token "
            "multiplier (1.10/1.35) with no capability inflation, which is the "
            "strongest fair frontier baseline inside this world model."
        ),
    }
    path = ROOT / "results" / "feasibility_phase.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("d_strong  v_H   E[EXO]  E[strong]   gap   EXO_t  strong_t  saving  feasible")
    for r in rows:
        print(
            f"{r['d_strong']:+6.2f}  {r['v_h']:4.2f}   {r['expected_exo_acc']:.3f}    "
            f"{r['expected_strong_acc']:.3f}   {r['gap']:+.3f}  {r['exo_tokens']:6.1f}  "
            f"{r['strong_concision_tokens']:7.1f}  {r['token_saving']:+6.1%}  {r['feasible']}"
        )
    print(f"\nfeasible: {out['n_feasible']}/{out['n_total']}")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
