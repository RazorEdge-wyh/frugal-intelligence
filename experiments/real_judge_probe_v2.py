"""Real-API constrained-verdict probe: does structured output fix 0/4 compliance?

Follow-up to ``real_judge_probe.py`` (0/4 ACCEPT/REJECT compliance on the
anonymous endpoint).  Tests four output-constraint strategies on paired
good/bad candidates:

  * ``fewshot``: four in-context ACCEPT/REJECT demonstrations;
  * ``json_object``: ``response_format={"type":"json_object"}`` + JSON contract;
  * ``json_schema``: strict JSON schema with enum verdict;
  * ``prefill``: assistant prefill ``{"verdict": "``.

Records real token usage from the API.  This is a protocol-compliance probe,
NOT a weak-vs-frontier empirical claim; the endpoint is rate-limited.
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
from frugal.eval.runner import ExperimentConfig
from frugal.providers.base import ModelProfile
from frugal.providers.openai_compatible import OpenAICompatibleProvider
from frugal.providers.simulated import SimulatedProvider

SMOKE_URL = "https://text.pollinations.ai/openai"

STRATEGIES = {
    "fewshot": {
        "system": (
            "You are a strict verifier. Given a question and one proposed final "
            "answer, output ONLY 'ACCEPT' if the proposed answer is correct, or "
            "'REJECT' otherwise. No explanation, no answer of your own."
        ),
        "prefix": (
            "Examples:\n"
            "Question: What is 2+2?\nProposed final answer: 4\nVerdict: ACCEPT\n"
            "Question: What is 2+2?\nProposed final answer: 5\nVerdict: REJECT\n"
            "Question: Capital of France?\nProposed final answer: Paris\nVerdict: ACCEPT\n"
            "Question: Capital of France?\nProposed final answer: Rome\nVerdict: REJECT\n\n"
        ),
        "meta": {},
    },
    "json_object": {
        "system": (
            "You are a strict verifier. Return ONLY a JSON object of the form "
            '{"verdict": "ACCEPT"} or {"verdict": "REJECT"}. Do not solve the '
            "question and do not add any other text."
        ),
        "prefix": "",
        "meta": {"response_format": {"type": "json_object"}},
    },
    "json_schema": {
        "system": (
            "You are a strict verifier. Output the verdict via the JSON schema."
        ),
        "prefix": "",
        "meta": {"response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "verdict",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"verdict": {"type": "string", "enum": ["ACCEPT", "REJECT"]}},
                    "required": ["verdict"],
                    "additionalProperties": False,
                },
            },
        }},
    },
    "prefill": {
        "system": "You are a strict verifier. Output only ACCEPT or REJECT inside JSON.",
        "prefix": "",
        "meta": {"assistant_prefill": '{"verdict": "'},
    },
}


def parse_verdict(text: str, strategy: str) -> tuple[bool | None, bool]:
    s = text.strip().upper()
    if strategy == "fewshot":
        first = s.splitlines()[0].strip() if s else ""
        compliant = first in ("ACCEPT", "REJECT")
        return (first == "ACCEPT") if compliant else None, compliant
    # JSON-family strategies
    try:
        obj = json.loads(text.strip())
        if isinstance(obj, dict) and obj.get("verdict") in ("ACCEPT", "REJECT"):
            return obj["verdict"] == "ACCEPT", True
    except (ValueError, TypeError):
        pass
    # Prefill case: the model may complete only the token(s) after the prefix.
    if strategy == "prefill":
        tail = s.lstrip('{"VERDICT": "').strip().rstrip('"}').split('"')[0]
        if tail in ("ACCEPT", "REJECT"):
            return tail == "ACCEPT", True
    return None, False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=2, help="number of paired tasks")
    ap.add_argument("--model", default="openai")
    ap.add_argument("--min-interval", type=float, default=46.0)
    ap.add_argument("--out", default="results/real_judge_probe_v2.json")
    args = ap.parse_args()

    cfg = ExperimentConfig()
    sim = SimulatedProvider(cfg.strong_profile, seed=cfg.seed)
    tasks = split_tasks("test")[: args.limit]
    provider = OpenAICompatibleProvider(
        ModelProfile(model_id=args.model, capabilities={}, price=cfg.strong_profile.price),
        base_url=SMOKE_URL, api_key="", chat_path="/chat/completions",
        min_interval=args.min_interval, max_retries=3,
    )

    rows = []
    for strategy, spec in STRATEGIES.items():
        for t in tasks:
            bad = sim._distractor(t, sim._rng(f"probe2:{t.id}"), 0)
            for label, candidate, is_good in (("good", t.answer, True), ("bad", bad, False)):
                prompt = (
                    spec["prefix"]
                    + f"Question: {t.prompt}\nProposed final answer: {candidate}\nVerdict:"
                    if spec["prefix"]
                    else f"Question: {t.prompt}\nProposed final answer: {candidate}"
                )
                ledger = TokenLedger(price=provider.price)
                t0 = time.time()
                try:
                    resp = provider.generate(
                        prompt, ledger, stage="short_judge", max_tokens=24,
                        meta={"system": spec["system"], **spec["meta"]},
                    )
                    text = resp.text.strip()
                    verdict, compliant = parse_verdict(text, strategy)
                    err = None
                except Exception as exc:  # noqa: BLE001
                    text, verdict, compliant, err = f"ERROR: {exc}", None, False, str(exc)
                elapsed = round(time.time() - t0, 2)
                entry = {
                    "strategy": strategy, "task_id": t.id, "kind": label,
                    "is_good": is_good, "candidate": candidate, "gold": t.answer,
                    "verdict_text": text[:120], "protocol_compliant": compliant,
                    "verdict": verdict,
                    "input_tokens": sum(e.input_tokens for e in ledger.entries),
                    "output_tokens": sum(e.output_tokens for e in ledger.entries),
                    "elapsed_s": elapsed, "error": err,
                }
                rows.append(entry)
                print(f"{strategy:12} {t.id} {label:4} compliant={compliant} "
                      f"verdict={verdict} text={text[:48]!r} "
                      f"tok={entry['input_tokens']}+{entry['output_tokens']} "
                      f"t={elapsed}s err={err}", flush=True)

    by_strategy = {}
    for strategy in STRATEGIES:
        sub = [r for r in rows if r["strategy"] == strategy]
        valid = [r for r in sub if r["verdict"] is not None]
        tp = sum(1 for r in valid if r["is_good"] and r["verdict"])
        fp = sum(1 for r in valid if not r["is_good"] and r["verdict"])
        tn = sum(1 for r in valid if not r["is_good"] and not r["verdict"])
        fn = sum(1 for r in valid if r["is_good"] and not r["verdict"])
        by_strategy[strategy] = {
            "n_calls": len(sub),
            "protocol_compliance": round(sum(1 for r in sub if r["protocol_compliant"]) / len(sub), 4),
            "mean_input_tokens": round(sum(r["input_tokens"] for r in sub) / len(sub), 1),
            "mean_output_tokens": round(sum(r["output_tokens"] for r in sub) / len(sub), 1),
            "sensitivity": round(tp / (tp + fn), 4) if tp + fn else None,
            "specificity": round(tn / (tn + fp), 4) if tn + fp else None,
        }
    out = {
        "claim": "Constrained-output strategies for a real short-judge verdict",
        "endpoint": SMOKE_URL, "model": args.model,
        "by_strategy": by_strategy, "rows": rows,
        "meta_critique": (
            "Small paired sample on a single anonymous, rate-limited endpoint. "
            "The probe tests only protocol compliance and token footprint; "
            "no weak/frontier pair is compared and no cost-dominance claim is "
            "made from it."
        ),
    }
    path = ROOT / args.out
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
