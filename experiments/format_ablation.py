#!/usr/bin/env python3
"""External representation format ablation at fixed semantic payload.

Question: among prose / markdown / XML / JSON / YAML / compact symbolic
encodings of the *same* contract and evidence, how many tokens does each
surface form cost, and how much parsing loss can a cheaper format tolerate
before it breaks the near-parity constraint?

Important: the mechanistic simulator models format as COST-ONLY (accuracy is
invariant at alpha=1 by construction).  The ``boost_scale`` sensitivity sweep
therefore does NOT claim measured parsing accuracy for real LLMs; it derives
the *break-even retention* a real model would need to justify each format.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import build_runner, split_tasks
from frugal.eval.runner import ExperimentConfig
from frugal.formats import FORMAT_NAMES, format_cost_profile

FROZEN = json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))
TASKS = split_tasks("test")
SEEDS = [20261225, 20261226, 20261227, 20261228, 20261229]


def measure(fmt: str, alpha: float = 1.0, seed: int = 20261225) -> dict:
    params = {
        **FROZEN,
        "evidence_mode": "sentence",
        "evidence_token_budget": 80,
        "format": fmt,
        "boost_scale": alpha,
    }
    cfg = ExperimentConfig(
        seed=seed,
        method_params={"exo_compressed": params},
    )
    r = build_runner(cfg)
    rows = r.run("exo_compressed", TASKS)
    strong = r.run("direct_strong", TASKS)
    acc = sum(x.correct for x in rows) / len(rows)
    tok = sum(x.usage.total for x in rows) / len(rows)
    s_acc = sum(x.correct for x in strong) / len(strong)
    s_tok = sum(x.usage.total for x in strong) / len(strong)
    return {
        "accuracy": round(acc, 4),
        "tokens": round(tok, 2),
        "strong_accuracy": round(s_acc, 4),
        "strong_tokens": round(s_tok, 2),
        "gap": round(s_acc - acc, 4),  # positive = EXO below strong
        "token_ratio": round(tok / s_tok, 4),
        "under_budget": tok < s_tok,
        "near_parity": s_acc - acc <= 0.05,
    }


def main() -> None:
    costs = format_cost_profile()
    print("=== deterministic token cost of identical payload ===")
    for fmt, v in costs.items():
        print(f"  {fmt:9} contract={v['contract_tokens']:3}t evidence={v['evidence_tokens']:3}t "
              f"total={v['total_tokens']:3}t overhead={v['overhead_vs_cheapest_tokens']:3}t "
              f"ratio={v['overhead_ratio']:.2f}x")

    main_seed = {}
    multiseed = {}
    for fmt in FORMAT_NAMES:
        m = measure(fmt)
        main_seed[fmt] = m
        multiseed[fmt] = [measure(fmt, seed=s) for s in SEEDS]
        print(
            f"  EXO[{fmt:9}] acc={m['accuracy']:.3f} tok={m['tokens']:6.1f} "
            f"gap={m['gap']:+.3f} ratio={m['token_ratio']:.2f}x"
        )

    # Break-even parsing retention: how much effective boost can be lost while
    # still satisfying near-parity (gap <= 5pp)?  Lower alpha* = more robust.
    alphas = [round(1.0 - 0.05 * i, 2) for i in range(19)]
    sensitivity = {}
    for fmt in FORMAT_NAMES:
        curve = []
        crit = None
        for a in alphas:
            m = measure(fmt, alpha=a)
            curve.append({"alpha": a, "accuracy": m["accuracy"], "gap": m["gap"],
                          "near_parity": m["near_parity"]})
            if m["near_parity"]:
                crit = a
        sensitivity[fmt] = {
            "critical_alpha": crit,
            "max_tolerated_parsing_loss": round(1.0 - crit, 2) if crit is not None else None,
            "curve": curve,
        }
        print(f"  sensitivity[{fmt:9}] critical_alpha={crit} "
              f"max_parsing_loss={sensitivity[fmt]['max_tolerated_parsing_loss']}")

    out = {
        "claim": "Encoding format is a measurable token tax at fixed semantic content; cheaper syntax trades off against parsing robustness.",
        "costs": costs,
        "main_seed": main_seed,
        "multiseed": multiseed,
        "parsing_sensitivity": sensitivity,
        "simulator_caveat": (
            "At alpha=1.0 the simulator's accuracy is invariant to format by construction; "
            "only token cost is directly measured.  The critical_alpha sweep is a "
            "sensitivity analysis of the break-even condition, NOT empirical evidence "
            "about real LLM parsing fidelity.  Real-format accuracy requires "
            "experiments/run_real_models.py --format <name>."
        ),
    }
    path = ROOT / "results" / "format_ablation.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
