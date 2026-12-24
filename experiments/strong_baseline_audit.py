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
                equal_exo_bundle: bool, strong_cap_scale: float = 1.0,
                seed: int = 20261225) -> dict:
    cfg = ExperimentConfig(seed=seed, method_params={"exo": FROZEN})
    r = build_runner(cfg)
    base_strong = cfg.strong_profile
    caps = {k: min(1.0, v * strong_cap_scale) for k, v in base_strong.capabilities.items()}
    # A prompt protocol cannot change latent capabilities in this world model;
    # it only helps brevity/compliance.  An earlier version added +0.22 format,
    # +0.14 planning, +0.05 reasoning to caps under the label "protocol", which
    # was capability inflation, not a prompt intervention.
    r.strong = SimulatedProvider(ModelProfile(
        # Keep model_id fixed so CRN draws are paired across variants.
        model_id=base_strong.model_id,
        capabilities=caps,
        price=base_strong.price,
        input_tokens_base=45,
        output_tokens_base=170,
        verbosity=strong_verbosity,
        confidence_noise=0.05,
    ), seed=cfg.seed)

    if equal_exo_bundle:
        params = {**FROZEN, "use_strong_primary": True,
                  "escalation": False, "frontier_routing": False, "verification": False}
        r.cfg.method_params["exo"] = params
        rows = r.run("exo", TASKS)
    elif strong_protocol > 0:
        # prompt_program executes ctx.weak, so place the strong profile there.
        r.weak = r.strong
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

    # Meta-critique of A5: the main-seed strong+concision win may be a CRN
    # draw.  Re-run the three decisive baselines across 15 seeds.
    seeds = [20261225, 1, 2, 3, 7, 42, 99, 1337, 2024, 2025, 2026, 7777, 9999, 12345, 54321]
    multiseed = {}
    for s in seeds:
        cfg_s = ExperimentConfig(seed=s, method_params={"exo": FROZEN})
        exo_s = build_runner(cfg_s).run("exo", TASKS)
        multiseed.setdefault("weak + EXO", []).append(
            (sum(x.correct for x in exo_s) / len(exo_s), sum(x.usage.total for x in exo_s) / len(exo_s))
        )
        for name, v, p, eq in (
            ("strong direct", 1.35, 0.0, False),
            ("strong + protocol + concision", 1.10, 1.0, False),
            ("strong + full EXO bundle", 1.35, 0.0, True),
        ):
            vrow = run_variant(name, v, p, eq, seed=s)
            multiseed.setdefault(name, []).append((vrow["accuracy"], vrow["tokens"]))
    summary = {
        name: {
            "mean_accuracy": round(sum(a for a, _ in pairs) / len(pairs), 4),
            "mean_tokens": round(sum(t for _, t in pairs) / len(pairs), 1),
            "sd_accuracy": round(
                (sum((a - sum(x for x, _ in pairs) / len(pairs)) ** 2 for a, _ in pairs) / len(pairs)) ** 0.5, 4
            ),
        }
        for name, pairs in multiseed.items()
    }
    exo_wins_acc = sum(
        1 for a, b in zip(multiseed["weak + EXO"], multiseed["strong + protocol + concision"])
        if a[0] >= b[0]
    )
    out = {
        "main_seed": rows,
        "multiseed_15": summary,
        "exo_accuracy_win_rate_vs_strong_optimized": f"{exo_wins_acc}/{len(seeds)}",
        "meta_critique": (
            "A5 damaged the claim on the main seed, where strong+concision dominates on both "
            "accuracy and tokens.  The 15-seed replication below tests whether that damage is "
            "seed-specific or structural."
        ),
    }
    path = ROOT / "results" / "strong_baseline_audit.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("| Baseline / system | Accuracy | Mean tokens |")
    print("|---|---:|---:|")
    for r in rows:
        print(f"| {r['variant']} | {r['accuracy']:.3f} | {r['tokens']:.1f} |")
    print("\n=== 15-seed replication ===")
    for k, v in summary.items():
        print(f"  {k:32s} acc={v['mean_accuracy']:.4f} +/- {v['sd_accuracy']:.4f} tok={v['mean_tokens']:.1f}")
    print(f"EXO accuracy win rate vs strong+concision: {exo_wins_acc}/{len(seeds)}")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
