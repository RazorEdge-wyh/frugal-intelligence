#!/usr/bin/env python3
"""Run the full method ablation on the held-out test split.

Outputs:
  results/ablation_summary.json
  results/ablation_table.md
  results/traces.jsonl   (one line per task x method, full token breakdown)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import ALL_METHODS, build_runner, markdown_table, split_tasks, with_budget_flags
from frugal.eval.metrics import summarize
from frugal.eval.runner import ExperimentConfig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--corpus-scale", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--exo-config", default=str(ROOT / "benchmarks" / "exo_config.json"))
    args = ap.parse_args()

    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    exo_params = {}
    if args.exo_config and Path(args.exo_config).exists():
        exo_params = json.loads(Path(args.exo_config).read_text(encoding="utf-8"))
    cfg = ExperimentConfig(
        seed=args.seed,
        corpus_scale=args.corpus_scale,
        repeat=args.repeat,
        concepts=json.loads((ROOT / "benchmarks" / "concepts.json").read_text(encoding="utf-8"))["concepts"],
        method_params={"exo": exo_params},
    )
    runner = build_runner(cfg)
    tasks = split_tasks(args.split)
    results = runner.run_all(args.methods, tasks)
    strong = results.get("direct_strong", [])
    limit = sum(r.usage.total for r in strong) / max(1, len(strong))
    with_budget_flags(results, limit)
    summary = summarize(results, budget_limit=limit)
    summary.meta = {
        "simulator": True,
        "split": args.split,
        "seed": args.seed,
        "corpus_scale": args.corpus_scale,
        "repeat": args.repeat,
        "note": "Mechanistic simulation, not real-model empirical evidence.",
    }

    (out / "ablation_summary.json").write_text(
        json.dumps(summary.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "ablation_table.md").write_text(markdown_table(results) + "\n", encoding="utf-8")
    with (out / "traces.jsonl").open("w", encoding="utf-8") as f:
        for rows in results.values():
            for r in rows:
                f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")

    print(markdown_table(results))
    print(f"\nBudget (strong mean tokens): {limit:.1f}")
    print(f"Wrote {out / 'ablation_summary.json'}")


if __name__ == "__main__":
    main()
