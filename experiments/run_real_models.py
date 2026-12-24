#!/usr/bin/env python3
"""Empirical harness for real OpenAI-compatible models.

This is the script that produces *real-model evidence* (as opposed to the
mechanistic simulator).  Configure any weak/strong pair with:

  export FRUGAL_BASE_URL="https://api.openai.com/v1"
  export FRUGAL_API_KEY="sk-..."
  python experiments/run_real_models.py \
      --weak-model gpt-4o-mini --strong-model gpt-4o \
      --weak-price-in 0.15 --weak-price-out 0.60 \
      --strong-price-in 2.50 --strong-price-out 10.00 \
      --limit 60 --out results/real_ablation

Smoke test against a public anonymous endpoint (harness validation only,
NOT a weak-vs-strong empirical comparison):

  python experiments/run_real_models.py --smoke --limit 12 \
      --out results/real_smoke
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import split_tasks, with_budget_flags
from frugal.eval.metrics import summarize
from frugal.eval.runner import ExperimentConfig, ExperimentRunner, load_corpus, load_skills
from frugal.formats import FORMAT_NAMES
from frugal.providers.base import ModelProfile
from frugal.providers.openai_compatible import OpenAICompatibleProvider
from frugal.types import Price


SMOKE_URL = "https://text.pollinations.ai/openai"
SMOKE_MODEL = "openai-fast"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--weak-model", default=None)
    ap.add_argument("--strong-model", default=None)
    ap.add_argument("--weak-price-in", type=float, default=0.15, help="USD per 1M input tokens")
    ap.add_argument("--weak-price-out", type=float, default=0.60)
    ap.add_argument("--strong-price-in", type=float, default=2.50)
    ap.add_argument("--strong-price-out", type=float, default=10.00)
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--methods", nargs="+", default=["direct_weak", "exo", "direct_strong"])
    ap.add_argument("--out", default="results/real_ablation")
    ap.add_argument("--smoke", action="store_true", help="use public anonymous endpoint for harness validation")
    ap.add_argument("--chat-path", default="/chat/completions")
    ap.add_argument("--min-interval", type=float, default=0.0)
    ap.add_argument("--no-escalation", action="store_true",
                    help="disable frontier routing/escalation (for single-model pilots)")
    ap.add_argument("--format", default="prose", choices=list(FORMAT_NAMES),
                    help="external representation format for EXO contract and evidence")
    ap.add_argument("--evidence-budget", type=int, default=0,
                    help="if >0, use sentence-compressed evidence with this token budget")
    args = ap.parse_args()

    base_url = SMOKE_URL if args.smoke else args.base_url
    chat_path = "" if args.smoke else args.chat_path
    min_interval = 46.0 if args.smoke else args.min_interval
    weak_id = SMOKE_MODEL if args.smoke else args.weak_model
    strong_id = SMOKE_MODEL if args.smoke else args.strong_model
    if not base_url or not weak_id or not strong_id:
        ap.error("--base-url, --weak-model and --strong-model are required unless --smoke is set")

    last_call = [0.0]

    def shared_throttle() -> None:
        if min_interval > 0:
            wait = min_interval - (time.time() - last_call[0])
            if wait > 0:
                time.sleep(wait)
        last_call[0] = time.time()

    throttle = shared_throttle if min_interval > 0 else None
    weak = OpenAICompatibleProvider(
        ModelProfile(
            model_id=weak_id,
            price=Price(input_per_m=args.weak_price_in, output_per_m=args.weak_price_out),
        ),
        base_url=base_url, api_key=args.api_key, chat_path=chat_path,
        throttle=throttle,
    )
    strong = OpenAICompatibleProvider(
        ModelProfile(
            model_id=strong_id,
            price=Price(input_per_m=args.strong_price_in, output_per_m=args.strong_price_out),
        ),
        base_url=base_url, api_key=args.api_key, chat_path=chat_path,
        throttle=throttle,
    )
    frozen = json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))
    # Real API calls have no oracle verifier and no latent capability profile.
    frozen["verification"] = False
    if args.no_escalation:
        frozen["escalation"] = False
        frozen["frontier_routing"] = False
    frozen["format"] = args.format
    if args.evidence_budget > 0:
        frozen["evidence_mode"] = "sentence"
        frozen["evidence_token_budget"] = args.evidence_budget
    cfg = ExperimentConfig(
        weak_provider=weak, strong_provider=strong,
        method_params={"exo": frozen, "exo_compressed": frozen},
    )
    runner = ExperimentRunner(
        corpus=load_corpus(ROOT / "benchmarks" / "corpus.jsonl"),
        skills=load_skills(ROOT / "benchmarks" / "skills.json"),
        config=cfg,
    )
    tasks = split_tasks(args.split)[: args.limit]
    results = runner.run_all(args.methods, tasks)
    strong_rows = results.get("direct_strong", [])
    limit = sum(r.usage.total for r in strong_rows) / max(1, len(strong_rows))
    with_budget_flags(results, limit)
    summary = summarize(results, budget_limit=limit)
    summary.meta = {
        "simulator": False,
        "smoke": args.smoke,
        "base_url": base_url,
        "weak_model": weak_id,
        "strong_model": strong_id,
        "split": args.split,
        "n_tasks": len(tasks),
        "format": args.format,
        "evidence_budget": args.evidence_budget,
        "note": "Single-model smoke test; not a weak-vs-strong comparison."
        if args.smoke else "Real-model empirical evaluation.",
    }
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
    with (out / "traces.jsonl").open("w", encoding="utf-8") as f:
        for rows in results.values():
            for r in rows:
                f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")

    print("| Method | Accuracy | Mean tokens | Ratio vs strong | USD | Budget pass |")
    print("|---|---:|---:|---:|---:|---:|")
    for m in summary.methods:
        print(f"| `{m.method}` | {m.accuracy:.3f} | {m.mean_tokens:.1f} | "
              f"{m.token_ratio_vs_strong:.2f}x | ${m.mean_cost_usd:.6f} | {m.budget_pass_rate:.2f} |")
    print(f"\nWrote {out / 'summary.json'}")


if __name__ == "__main__":
    main()
