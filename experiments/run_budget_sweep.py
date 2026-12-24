#!/usr/bin/env python3
"""Characterise the accuracy / token frontier and scaling laws.

Three analyses:
  1. Budget sweep: how does EXO's accuracy vary with its strict token cap?
  2. Corpus scaling: can more documents substitute for generator capacity?
  3. Cache amortisation: how does per-query overhead decay with repeat traffic?
  4. Stratification: where does parity hold, and where does it fail?

All results are from the mechanistic simulator; ``run_real_models.py`` is the
harness for empirical validation on real models.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import build_runner, split_tasks
from frugal.eval.runner import ExperimentConfig


def mean_acc(rows) -> float:
    return sum(1 for r in rows if r.correct) / max(1, len(rows))


def mean_tok(rows) -> float:
    return sum(r.usage.total for r in rows) / max(1, len(rows))


def main() -> None:
    tasks = split_tasks("test")
    frozen = json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))
    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    # 1) Strong baseline
    base = build_runner()
    strong = base.run("direct_strong", tasks)
    s_acc, s_tok = mean_acc(strong), mean_tok(strong)

    # 2) Budget sweep (frozen controller, only mean-budget target varies)
    sweep = []
    for budget in [180, 220, 260, 300, 325, 360, 420, 520]:
        cfg = ExperimentConfig(method_params={"exo": {**frozen, "target_mean_budget": budget}})
        runner = build_runner(cfg)
        rows = runner.run("exo", tasks)
        sweep.append({
            "target_mean_budget": budget,
            "accuracy": round(mean_acc(rows), 4),
            "gap_vs_strong": round(s_acc - mean_acc(rows), 4),
            "mean_tokens": round(mean_tok(rows), 2),
            "token_ratio_vs_strong": round(mean_tok(rows) / s_tok, 4),
            "strong_call_rate": round(sum(r.meta.get("strong_called", False) for r in rows) / len(rows), 4),
            "under_budget": mean_tok(rows) <= s_tok,
        })
    (out / "budget_sweep.json").write_text(json.dumps({
        "strong_accuracy": round(s_acc, 4), "strong_mean_tokens": round(s_tok, 2), "points": sweep,
    }, indent=2), encoding="utf-8")

    # 3) Corpus scaling (Less LLM, More Documents)
    corpus_rows = []
    for scale in [1, 2, 4]:
        for method in ["rag", "exo"]:
            cfg = ExperimentConfig(corpus_scale=scale, method_params={"exo": frozen})
            runner = build_runner(cfg)
            rows = runner.run(method, tasks)
            corpus_rows.append({
                "corpus_scale": scale, "method": method,
                "accuracy": round(mean_acc(rows), 4),
                "mean_tokens": round(mean_tok(rows), 2),
            })
    (out / "corpus_scaling.json").write_text(json.dumps(corpus_rows, indent=2), encoding="utf-8")

    # 4) Cache amortisation across repeated traffic
    amort = []
    for repeat in [1, 2, 4, 8]:
        cfg = ExperimentConfig(repeat=repeat, method_params={"exo": {**frozen, "plan_cache_llm": True}})
        runner = build_runner(cfg)
        rows = runner.run("exo", tasks)
        amort.append({
            "repeat": repeat,
            "accuracy": round(mean_acc(rows), 4),
            "mean_tokens": round(mean_tok(rows), 2),
            "cache_hit_rate": round(sum(r.meta.get("cache_hit", False) for r in rows) / len(rows), 4),
        })
    (out / "cache_amortization.json").write_text(json.dumps(amort, indent=2), encoding="utf-8")

    # 5) Stratified by externalizability (environment-side analysis only)
    ext_rows = build_runner(ExperimentConfig(method_params={"exo": frozen})).run_all(
        ["exo", "direct_weak", "direct_strong"], tasks
    )
    strata = {}
    for label, pred in [("high_externalizable (>=0.65)", lambda t: t.externalizable >= 0.65),
                        ("low_externalizable (<0.65)", lambda t: t.externalizable < 0.65)]:
        sub = [t.id for t in tasks if pred(t)]
        strata[label] = {
            "n": len(sub),
            "methods": {
                m: {
                    "accuracy": round(mean_acc([r for r in rows if r.task_id in sub]), 4),
                    "mean_tokens": round(mean_tok([r for r in rows if r.task_id in sub]), 2),
                }
                for m, rows in ext_rows.items()
            },
        }
    (out / "stratified.json").write_text(json.dumps(strata, indent=2), encoding="utf-8")

    print(f"Strong: acc={s_acc:.3f} tokens={s_tok:.1f}")
    print("\nBudget sweep (EXO):")
    for p in sweep:
        print(f"  mean_cap={p['target_mean_budget']:3d} acc={p['accuracy']:.3f} gap={p['gap_vs_strong']:+.3f} "
              f"tok={p['mean_tokens']:6.1f} ({p['token_ratio_vs_strong']:.2f}x) esc={p['strong_call_rate']:.2f} "
              f"under_budget={p['under_budget']}")
    print("\nCorpus scaling:")
    for p in corpus_rows:
        print(f"  scale={p['corpus_scale']} {p['method']:5s} acc={p['accuracy']:.3f} tok={p['mean_tokens']:.1f}")
    print("\nCache amortisation (EXO):")
    for p in amort:
        print(f"  repeat={p['repeat']} acc={p['accuracy']:.3f} tok={p['mean_tokens']:.1f} hit={p['cache_hit_rate']:.2f}")
    print("\nStratified:")
    for k, v in strata.items():
        print(f"  {k} (n={v['n']}): " + ", ".join(
            f"{m}={d['accuracy']:.3f}@{d['mean_tokens']:.0f}t" for m, d in v["methods"].items()
        ))


if __name__ == "__main__":
    main()
