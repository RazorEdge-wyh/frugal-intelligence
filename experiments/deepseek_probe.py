"""Small real-API calibration probe for DeepSeek flash / v4-pro tiers.

Measures accuracy, true token usage, CNY cost and latency on a fixed subset of
the benchmark TEST split under several thinking-effort settings.  No hidden
task fields are sent to the model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import split_tasks
from frugal.accounting import TokenLedger
from frugal.eval.runner import normalize_answer
from frugal.providers.deepseek import DeepSeekProvider, deepseek_profile

PROFILES = [
    ("flash_none", "deepseek-flash", False, "low"),
    ("flash_low", "deepseek-flash", True, "low"),
    ("flash_high", "deepseek-flash", True, "high"),
    ("pro_low", "deepseek-v4-pro", True, "low"),
    ("pro_high", "deepseek-v4-pro", True, "high"),
]

SYSTEM = "Answer concisely and end with 'Final Answer: <answer>'."


def main() -> None:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    tasks = split_tasks("test")[:limit]
    rows = []
    for label, model, thinking, effort in PROFILES:
        prov = DeepSeekProvider(
            deepseek_profile(model, peak=True, effort=effort, thinking=thinking),
            effort=effort, thinking=thinking, max_tokens=1024,
        )
        for t in tasks:
            led = TokenLedger()
            r = prov.generate(
                t.prompt, led, stage="direct", max_tokens=512,
                meta={"system": SYSTEM, "thinking": thinking, "reasoning_effort": effort},
            )
            from frugal.methods.base import Method
            pred = Method.final_line(r.text)
            ok = normalize_answer(pred) == normalize_answer(t.answer)
            cost = led.cost_usd
            rows.append({
                "tier": label, "task_id": t.id, "domain": t.domain,
                "correct": ok, "pred": pred[:80], "gold": t.answer,
                "in_tok": r.usage.input_tokens, "out_tok": r.usage.output_tokens,
                "reason_tok": prov.last_usage.get("reasoning_tokens", 0),
                "cached": r.usage.cached_tokens,
                "cost_cny": cost, "latency_s": prov.last_latency,
            })
            print(f"{label:11} {t.id} ok={int(ok)} tok={r.usage.input_tokens}+"
                  f"{r.usage.output_tokens} cost={cost:.6f} t={prov.last_latency:.1f}s "
                  f"pred={pred[:45]!r}", flush=True)
    out = {
        "claim": "DeepSeek real-API tier calibration probe",
        "currency": "CNY", "pricing": "peak hours (Beijing 09:00-12:00, 14:00-18:00)",
        "n_tasks": len(tasks),
        "tiers": {}, "rows": rows,
    }
    for label, *_ in PROFILES:
        rs = [r for r in rows if r["tier"] == label]
        out["tiers"][label] = {
            "accuracy": sum(r["correct"] for r in rs) / len(rs),
            "mean_input_tokens": sum(r["in_tok"] for r in rs) / len(rs),
            "mean_output_tokens": sum(r["out_tok"] for r in rs) / len(rs),
            "mean_reasoning_tokens": sum(r["reason_tok"] for r in rs) / len(rs),
            "mean_cost_cny": sum(r["cost_cny"] for r in rs) / len(rs),
            "mean_latency_s": sum(r["latency_s"] for r in rs) / len(rs),
        }
    p = ROOT / "results" / "deepseek_probe.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", p)
    for k, v in out["tiers"].items():
        print(k, {kk: round(vv, 5) if isinstance(vv, float) else vv for kk, vv in v.items()})


if __name__ == "__main__":
    main()
