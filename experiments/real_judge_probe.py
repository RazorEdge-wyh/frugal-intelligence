"""Real-API short-judge calibration probe (single-model, no weak/strong claim).

Measures the two quantities that the simulator's ``blind_short`` assumes:
  1. actual input/output tokens for a short ACCEPT/REJECT verdict;
  2. sensitivity/specificity of a real LLM acting as a blind judge.

It uses the anonymous Pollinations OpenAI-compatible endpoint by default and
records real ``usage`` from the API response.  This is a calibration probe,
NOT a weak-vs-strong empirical result.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import split_tasks
from frugal.accounting import TokenLedger
from frugal.providers.base import ModelProfile
from frugal.providers.openai_compatible import OpenAICompatibleProvider
from frugal.providers.simulated import SimulatedProvider
from frugal.eval.runner import ExperimentConfig

SMOKE_URL = "https://text.pollinations.ai/openai"

SYSTEM = (
    "You are a strict answer verifier. You are given a question and one "
    "proposed final answer. You do NOT have the ground truth. Decide whether "
    "the proposed answer is correct. Reply with exactly one word: ACCEPT or "
    "REJECT. Do not explain."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=6, help="number of tasks (paired good/bad)")
    ap.add_argument("--model", default="openai")
    ap.add_argument("--min-interval", type=float, default=46.0)
    ap.add_argument("--out", default="results/real_judge_probe.json")
    args = ap.parse_args()

    cfg = ExperimentConfig()
    sim = SimulatedProvider(cfg.strong_profile, seed=cfg.seed)
    tasks = split_tasks("test")[: args.limit]
    provider = OpenAICompatibleProvider(
        ModelProfile(model_id=args.model, capabilities={}, price=cfg.strong_profile.price),
        base_url=SMOKE_URL,
        api_key="",
        chat_path="/chat/completions",
        min_interval=args.min_interval,
        max_retries=4,
    )

    rows = []
    for t in tasks:
        bad = sim._distractor(t, sim._rng(f"probe:{t.id}"), 0)
        for label, candidate, is_good in (("good", t.answer, True), ("bad", bad, False)):
            prompt = f"Question: {t.prompt}\nProposed final answer: {candidate}"
            ledger = TokenLedger(price=provider.price)
            t0 = time.time()
            try:
                resp = provider.generate(prompt, ledger, stage="short_judge", max_tokens=16)
                text = resp.text.strip().upper()
                compliant = text.startswith("ACCEPT") or text.startswith("REJECT")
                verdict = text.startswith("ACCEPT") if compliant else None
                err = None
            except Exception as exc:  # noqa: BLE001
                text, verdict, err = f"ERROR: {exc}", None, str(exc)
            elapsed = round(time.time() - t0, 2)
            entry = {
                "task_id": t.id, "kind": label, "is_good": is_good,
                "candidate": candidate, "gold": t.answer,
                "verdict_text": text[:80], "protocol_compliant": compliant,
                "verdict": verdict,
                "input_tokens": sum(e.input_tokens for e in ledger.entries),
                "output_tokens": sum(e.output_tokens for e in ledger.entries),
                "elapsed_s": elapsed, "error": err,
            }
            rows.append(entry)
            print(f"{t.id} {label:4} verdict={verdict} text={text[:24]!r} "
                  f"tok={entry['input_tokens']}+{entry['output_tokens']} "
                  f"t={elapsed}s err={err}", flush=True)

    valid = [r for r in rows if r["verdict"] is not None]
    tp = sum(1 for r in valid if r["is_good"] and r["verdict"])
    fn = sum(1 for r in valid if r["is_good"] and not r["verdict"])
    fp = sum(1 for r in valid if not r["is_good"] and r["verdict"])
    tn = sum(1 for r in valid if not r["is_good"] and not r["verdict"])
    out = {
        "claim": "Single-model real-API short-judge calibration probe.",
        "endpoint": SMOKE_URL, "model": args.model, "n_calls": len(rows),
        "n_valid": len(valid),
        "protocol_compliance_rate": round(
            sum(1 for r in rows if r.get("protocol_compliant")) / max(1, len(rows)), 4),
        "mean_input_tokens": round(sum(r["input_tokens"] for r in rows) / max(1, len(rows)), 1),
        "mean_output_tokens": round(sum(r["output_tokens"] for r in rows) / max(1, len(rows)), 1),
        "confusion": {
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "sensitivity": round(tp / max(1, tp + fn), 4) if tp + fn else None,
            "specificity": round(tn / max(1, tn + fp), 4) if tn + fp else None,
        },
        "rows": rows,
        "meta_critique": (
            "Single anonymous model, no weak/strong pair, small sample.  This "
            "probe measures whether a real short ACCEPT/REJECT judge is cheap "
            "and discriminative enough to make blind_short plausible, not an "
            "end-to-end distillation result."
        ),
    }
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
