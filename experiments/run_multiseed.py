#!/usr/bin/env python3
"""Multi-seed robustness check of the headline claim.

Repeats the frozen dev-selected EXO configuration on the held-out test split
across 5 independent environment seeds, reporting paired mean +/- std and
per-seed win/loss against the frontier baseline.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import build_runner, split_tasks
from frugal.eval.runner import ExperimentConfig


def main() -> None:
    tasks = split_tasks("test")
    frozen = json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))
    seeds = [20261225, 1, 42, 1337, 9999]
    rows = []
    for seed in seeds:
        cfg = ExperimentConfig(seed=seed, method_params={"exo": frozen})
        r = build_runner(cfg)
        strong = r.run("direct_strong", tasks)
        exo = r.run("exo", tasks)
        s_acc = sum(x.correct for x in strong) / len(strong)
        e_acc = sum(x.correct for x in exo) / len(exo)
        s_tok = sum(x.usage.total for x in strong) / len(strong)
        e_tok = sum(x.usage.total for x in exo) / len(exo)
        rows.append({
            "seed": seed,
            "strong_acc": round(s_acc, 4), "exo_acc": round(e_acc, 4),
            "gap": round(s_acc - e_acc, 4),
            "strong_tokens": round(s_tok, 2), "exo_tokens": round(e_tok, 2),
            "token_saving": round(1 - e_tok / s_tok, 4),
            "under_budget": e_tok < s_tok,
        })
    # Stratified high-externalizable robustness
    hi = [t.id for t in tasks if t.externalizable >= 0.65]
    for r, seed in zip(rows, seeds):
        cfg = ExperimentConfig(seed=seed, method_params={"exo": frozen})
        rr = build_runner(cfg)
        st = [x for x in rr.run("direct_strong", tasks) if x.task_id in hi]
        ex = [x for x in rr.run("exo", tasks) if x.task_id in hi]
        r["hi_strong_acc"] = round(sum(x.correct for x in st) / len(st), 4)
        r["hi_exo_acc"] = round(sum(x.correct for x in ex) / len(ex), 4)
        r["hi_gap"] = round(r["hi_strong_acc"] - r["hi_exo_acc"], 4)
        r["hi_tokens"] = round(sum(x.usage.total for x in ex) / len(ex), 2)
        r["hi_strong_tokens"] = round(sum(x.usage.total for x in st) / len(st), 2)
    summary = {
        "seeds": seeds,
        "rows": rows,
        "mean_hi_gap": round(statistics.mean(r["hi_gap"] for r in rows), 4),
        "std_hi_gap": round(statistics.stdev(r["hi_gap"] for r in rows), 4),
        "mean_hi_token_saving": round(
            statistics.mean(1 - r["hi_tokens"] / r["hi_strong_tokens"] for r in rows), 4
        ),
        "mean_gap": round(statistics.mean(r["gap"] for r in rows), 4),
        "std_gap": round(statistics.stdev(r["gap"] for r in rows), 4),
        "mean_token_saving": round(statistics.mean(r["token_saving"] for r in rows), 4),
        "all_under_budget": all(r["under_budget"] for r in rows),
    }
    out = ROOT / "results" / "multiseed.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("seed      strong   exo     gap     strong_t  exo_t   saving")
    for r in rows:
        print(f"{r['seed']:8d}  {r['strong_acc']:.3f}   {r['exo_acc']:.3f}  {r['gap']:+.3f}   "
              f"{r['strong_tokens']:6.1f}   {r['exo_tokens']:6.1f}  {r['token_saving']:+.1%}")
    print(f"\noverall: mean gap = {summary['mean_gap']:+.3f} +/- {summary['std_gap']:.3f}; "
          f"mean saving = {summary['mean_token_saving']:+.1%}; "
          f"all under budget = {summary['all_under_budget']}")
    print(f"high-externalizable (n={len(hi)}): mean gap = {summary['mean_hi_gap']:+.3f} "
          f"+/- {summary['std_hi_gap']:.3f}; saving = {summary['mean_hi_token_saving']:+.1%}")


if __name__ == "__main__":
    main()
