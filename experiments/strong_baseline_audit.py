#!/usr/bin/env python3
"""Decompose adversarial attack A5: which strong-baseline optimisation matters?

A5 showed that a frontier model with a compact protocol and lower verbosity
beats EXO on both accuracy and tokens.  This script asks the next question:
*is that due to the protocol, the verbosity reduction, or the equal external
bundle?*  And does inverse scaling of prompt optimisation restore the weak
scaffold's advantage?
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
from frugal.types import Price

TASKS = split_tasks("test")
FROZEN = json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))


def run_variant(name: str, strong_verbosity: float, strong_protocol: float,
                equal_exo_bundle: bool, strong_cap_scale: float = 1.0) -> dict:
    cfg = ExperimentConfig(method_params={"exo": FROZEN})
    r = build_runner(cfg)
    base_strong = cfg.strong_profile
    caps = {k: min(1.0, v * strong_cap_scale) for k, v in base_strong.capabilities.items()}
    r.strong = SimulatedProvider(ModelProfile(
        # Keep model_id fixed so CRN draws are paired across variants.
        model_id=base_strong.model_id,
        capabilities=caps,
        price=base_strong.price,
        input_tokens_base=45,
        output_tokens_base=170,
        verbosity=strong_verbosity,
        confidence_noise=0.05,
    ), seed=cfg.seed + 1)

    if equal_exo_bundle:
        params = {**FROZEN, "use_strong_primary": True,
                  "escalation": False, "frontier_routing": False, "verification": False}
        r.cfg.method_params["exo"] = params
        rows = r.run("exo", TASKS)
    elif strong_protocol > 0:
        # prompt_program executes ctx.weak, so place the strong profile there.
        r.weak = r.strong
        for k, d in (("format", 0.22), ("planning", 0.14), ("reasoning", 0.05)):
            r.weak.profile.capabilities[k] = min(
                1.0, r.weak.profile.capabilities[k] + strong_protocol * d
            )
        rows = r.run("prompt_program", TASKS)
    else:
        rows = r.run("direct_strong", TASKS)
    return {
        "variant": name,
        "accuracy": round(sum(x.correct for x in rows) / len(rows), 4),
        "tokens": round(sum(x.usage.total for x in rows) / len(rows), 2),
    }


def main() -> None:
    rows = []
    rows.append(run_variant("weak + EXO", 1.35, 0.0, False))  # placeholder overwritten below
    # Weak + EXO under the original unoptimised strong
    cfg = ExperimentConfig(method_params={"exo": FROZEN})
    weak_exo = build_runner(cfg).run("exo", TASKS)
    rows[-1] = {
        "variant": "weak + EXO",
        "accuracy": round(sum(x.correct for x in weak_exo) / len(weak_exo), 4),
        "tokens": round(sum(x.usage.total for x in weak_exo) / len(weak_exo), 2),
    }
    rows.append(run_variant("strong direct (unoptimised)", 1.35, 0.0, False))
    rows.append(run_variant("strong + concision only", 1.10, 0.0, False))
    rows.append(run_variant("strong + protocol only", 1.35, 1.0, False))
    rows.append(run_variant("strong + protocol + concision (A5)", 1.10, 1.0, False))
    rows.append(run_variant("strong + inverse-scaled protocol (0.4x)", 1.35, 0.4, False))
    rows.append(run_variant("strong + full EXO bundle (equal tools/RAG/skills)", 1.35, 0.0, True))
    rows.append(run_variant("strong + full EXO bundle + concision", 1.10, 0.0, True))

    out = ROOT / "results" / "strong_baseline_audit.json"
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("| Baseline / system | Accuracy | Mean tokens |")
    print("|---|---:|---:|")
    for r in rows:
        print(f"| {r['variant']} | {r['accuracy']:.3f} | {r['tokens']:.1f} |")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
