#!/usr/bin/env python3
"""Command-line interface for the Frugal Intelligence framework."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .accounting import TokenLedger
from .eval.metrics import summarize
from .eval.runner import ExperimentConfig, ExperimentRunner, load_benchmark, load_corpus, load_skills
from .methods import METHODS
from .planner import PlanInput, recommend


def doctor(root: Path) -> int:
    ok = True
    tasks = load_benchmark(root / "benchmarks" / "tasks.jsonl")
    corpus = load_corpus(root / "benchmarks" / "corpus.jsonl")
    skills = load_skills(root / "benchmarks" / "skills.json")
    print(f"tasks: {len(tasks)} (dev={sum(t.split=='dev' for t in tasks)}, "
          f"test={sum(t.split=='test' for t in tasks)})")
    print(f"corpus: {len(corpus)} docs | skills: {len(skills)} | methods: {len(METHODS)}")

    ledger = TokenLedger()
    ledger.add("model_input", 100)
    ledger.add("model_output", 0, 50)
    ledger.add("retrieval", 80)
    ledger.add("skill", 30)
    ledger.add("router", 12)
    ledger.add("verification", 0, 20)
    if ledger.strict_tokens != 100 + 50 + 12 + 20:
        print("FAIL: once-only accounting invariant violated")
        ok = False
    if ledger.usage.total != ledger.strict_tokens:
        print("FAIL: TokenUsage.total != TokenLedger.strict_tokens")
        ok = False
    if ledger.attributed_tokens != 110:
        print("FAIL: attribution mismatch")
        ok = False
    print(f"accounting: strict={ledger.strict_tokens}, attributed={ledger.attributed_tokens}, OK")

    # Information-boundary static check.
    bad = []
    for p in (root / "src" / "frugal" / "methods").glob("*.py"):
        if p.name == "base.py":  # base.py *defines* the information boundary
            continue
        src = p.read_text(encoding="utf-8")
        for forbidden in ("_hidden_task", "env.latent_task", ".answer", ".requires"):
            if forbidden in src:
                bad.append(f"{p.name}: contains {forbidden}")
    if bad:
        print("FAIL: potential oracle leakage: " + "; ".join(bad))
        ok = False
    else:
        print("information boundary: no method reads hidden task fields, OK")
    return 0 if ok else 1


def benchmark(root: Path, args: argparse.Namespace) -> int:
    cfg = ExperimentConfig(seed=args.seed, corpus_scale=args.corpus_scale)
    exo_cfg = root / "benchmarks" / "exo_config.json"
    if exo_cfg.exists():
        cfg.method_params["exo"] = json.loads(exo_cfg.read_text(encoding="utf-8"))
    runner = ExperimentRunner(
        corpus=load_corpus(root / "benchmarks" / "corpus.jsonl"),
        skills=load_skills(root / "benchmarks" / "skills.json"),
        config=cfg,
    )
    tasks = [t for t in load_benchmark(root / "benchmarks" / "tasks.jsonl") if t.split == args.split]
    results = runner.run_all(args.methods, tasks)
    strong = results.get("direct_strong", [])
    limit = sum(r.usage.total for r in strong) / max(1, len(strong))
    summary = summarize(results, budget_limit=limit)
    print(f"split={args.split} seed={args.seed} strong_budget={limit:.1f} tokens")
    print("| Method | Accuracy | 95% CI | Mean tokens | Ratio | Budget pass |")
    print("|---|---:|---:|---:|---:|---:|")
    for m in sorted(summary.methods, key=lambda x: (-x.accuracy, x.mean_tokens)):
        print(f"| `{m.method}` | {m.accuracy:.3f} | [{m.ci95[0]:.3f}, {m.ci95[1]:.3f}] | "
              f"{m.mean_tokens:.1f} | {m.token_ratio_vs_strong:.2f}x | {m.budget_pass_rate:.2f} |")
    print("Pareto: " + ", ".join(summary.pareto))
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(prog="frugal", description="Frugal Intelligence research toolkit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="verify data, accounting and information boundary")
    b = sub.add_parser("benchmark", help="run simulator ablation")
    b.add_argument("--split", default="test", choices=["dev", "test", "all"])
    b.add_argument("--seed", type=int, default=20261225)
    b.add_argument("--corpus-scale", type=int, default=1)
    b.add_argument("--methods", nargs="+", default=list(METHODS))
    b.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    d = sub.add_parser("doctor-root")
    d.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    p = sub.add_parser("plan", help="screen architectures using Theorem 13")
    for fld in PlanInput.__dataclass_fields__.values():
        p.add_argument(f"--{fld.name.replace('_', '-')}",
                       type=type(fld.default), default=fld.default)
    args = ap.parse_args()
    root = Path(getattr(args, "root", Path(__file__).resolve().parents[2]))
    if args.cmd in ("doctor", "doctor-root"):
        raise SystemExit(doctor(root))
    if args.cmd == "plan":
        inp = PlanInput(**{k: getattr(args, k) for k in PlanInput.__dataclass_fields__})
        out = recommend(inp)
        print(json.dumps(out, indent=2))
        return 0
    raise SystemExit(benchmark(root, args))


if __name__ == "__main__":  # pragma: no cover
    main()
