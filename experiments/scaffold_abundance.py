#!/usr/bin/env python3
"""Quantify the overhead tax: sweep scaffold abundance one axis at a time.

Corollary A of ``docs/THEORY.md`` predicts that stacking more external
structure raises accuracy (or saturates) while tokens grow monotonically,
eventually violating the strict budget.  This script maps that trade-off.

Note: for ``top_k`` and ``skill_budget`` we sweep EXO's internal limits; for
``verification`` and ``external_cot`` we sweep standalone methods to isolate
each mechanism's token curve.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import build_runner, split_tasks
from frugal.eval.runner import ExperimentConfig

TASKS = split_tasks("test")
FROZEN = json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))


def measure(method: str, params: dict) -> dict:
    cfg = ExperimentConfig(method_params={"exo": FROZEN, method: params})
    r = build_runner(cfg)
    rows = r.run(method, TASKS)
    strong = r.run("direct_strong", TASKS)
    acc = sum(x.correct for x in rows) / len(rows)
    tok = sum(x.usage.total for x in rows) / len(rows)
    s_tok = sum(x.usage.total for x in strong) / len(strong)
    return {
        "accuracy": round(acc, 4),
        "tokens": round(tok, 2),
        "token_ratio": round(tok / s_tok, 4),
        "under_budget": tok < s_tok,
    }


def main() -> None:
    sweeps = {}
    # Retrieval abundance inside EXO
    pts = []
    for tk in (0, 1, 2, 3, 4, 6):
        p = {**FROZEN, "top_k": tk, "bundle_budget": 400 if tk >= 4 else 200}
        pts.append({"top_k": tk, **measure("exo", p)})
    sweeps["retrieval_top_k"] = pts

    # Skill budget inside EXO
    pts = []
    for sb in (0, 60, 120, 200, 400):
        p = {**FROZEN, "bundle_budget": sb}
        pts.append({"skill_bundle_budget": sb, **measure("exo", p)})
    sweeps["skill_budget"] = pts

    # Verification sample count (standalone)
    pts = []
    for n in (1, 2, 4, 8):
        pts.append({"n_max": n, **measure("verification", {"n_max": n, "stop_conf": 1.1})})
    sweeps["verification_samples"] = pts

    # External CoT step count (standalone)
    pts = []
    for steps in (0, 2, 4, 8, 16):
        pts.append({"steps": steps, **measure("external_cot", {"steps": steps})})
    sweeps["external_cot_steps"] = pts

    out = ROOT / "results" / "scaffold_abundance.json"
    out.write_text(json.dumps(sweeps, indent=2), encoding="utf-8")
    for name, rows in sweeps.items():
        print(f"=== {name}")
        for r in rows:
            k = [k for k in r if k not in ("accuracy", "tokens", "token_ratio", "under_budget")][0]
            print(f"  {k}={r[k]:3} acc={r['accuracy']:.3f} tok={r['tokens']:6.1f} "
                  f"ratio={r['token_ratio']:.2f}x under_budget={r['under_budget']}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
