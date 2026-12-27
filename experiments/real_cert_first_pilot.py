"""Real-API architecture pilot: certificate-first + JSON-schema judge.

IMPORTANT: this is a SINGLE-MODEL architecture pilot on the anonymous
Pollinations endpoint, NOT a weak-vs-frontier economic experiment.  It measures
whether the certificate-first control loop (public prompt -> candidates ->
deterministic certificates -> constrained JSON verdict) executes end-to-end on
a real API with once-only token accounting, and whether it changes exact-match
accuracy relative to direct answering with the same model.

No price/USD claim is made because the anonymous endpoint is unpriced.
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

from certificate_coverage import retrieved_docs
from common import split_tasks
from frugal.accounting import TokenLedger
from frugal.certificates import check_all
from frugal.eval.runner import normalize_answer
from frugal.providers.base import ModelProfile
from frugal.providers.openai_compatible import OpenAICompatibleProvider
from frugal.resources import ToolRegistry

SMOKE_URL = "https://text.pollinations.ai/openai"
DIRECT_SYSTEM = "Answer concisely. End with 'Final Answer: <answer>'."
CAND_SYSTEM = (
    "Solve the question using the provided evidence if any. Be concise and "
    "end with 'Final Answer: <answer>'."
)
JUDGE_SYSTEM = (
    "You are a strict verifier. Given a question and one proposed final answer, "
    "output ONLY a JSON object with verdict ACCEPT or REJECT. Do not solve the "
    "question."
)
JUDGE_FORMAT = {"type": "json_schema", "json_schema": {
    "name": "verdict", "strict": True,
    "schema": {"type": "object",
               "properties": {"verdict": {"type": "string", "enum": ["ACCEPT", "REJECT"]}},
               "required": ["verdict"], "additionalProperties": False},
}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--model", default="openai")
    ap.add_argument("--min-interval", type=float, default=46.0)
    ap.add_argument("--out", default="results/real_cert_first_pilot.json")
    args = ap.parse_args()

    provider = OpenAICompatibleProvider(
        ModelProfile(model_id=args.model, capabilities={}),
        base_url=SMOKE_URL, api_key="", chat_path="/chat/completions",
        min_interval=args.min_interval, max_retries=3,
    )
    tasks = split_tasks("test")[: args.limit]
    rows = []
    for t in tasks:
        docs = retrieved_docs(t.prompt)
        evidence = ("Evidence:\n" + "\n".join(f"[{d.id}] {d.text}" for d in docs) + "\n\n"
                    if docs else "")
        pub = evidence + t.prompt + "\nEnd with Final Answer: <answer>."

        def call(prompt: str, system: str, stage: str, max_tokens: int,
                 temperature: float = 0.0, response_format=None) -> tuple[str, TokenLedger]:
            led = TokenLedger()
            t0 = time.time()
            try:
                resp = provider.generate(
                    prompt, led, stage=stage, max_tokens=max_tokens,
                    temperature=temperature,
                    meta={"system": system, **({"response_format": response_format}
                                               if response_format else {})},
                )
                txt = resp.text.strip()
                err = None
            except Exception as exc:  # noqa: BLE001
                txt, err = f"ERROR: {exc}", str(exc)
            elapsed = round(time.time() - t0, 2)
            return txt, led

        direct_txt, direct_led = call(pub, DIRECT_SYSTEM, "direct", 64)
        direct_ans = direct_txt.split("Final Answer:")[-1].strip().splitlines()[0] \
            if "Final Answer:" in direct_txt else direct_txt.splitlines()[-1].strip()

        cands = []
        for i, temp in enumerate((0.0, 0.4)):
            txt, led = call(pub, CAND_SYSTEM, "cert_candidate", 64, temperature=temp)
            ans = txt.split("Final Answer:")[-1].strip().splitlines()[0] \
                if "Final Answer:" in txt else txt.splitlines()[-1].strip()
            certs = check_all(t.prompt, ans, docs, ToolRegistry(), TokenLedger(),
                              response=txt)
            cands.append({"text": txt, "answer": ans, "ledger": led,
                          "certs": [{"kind": c.kind, "passed": c.passed} for c in certs],
                          "cert_pass": bool(certs) and all(c.passed for c in certs)})
        chosen = next((c for c in cands if c["cert_pass"]), None)
        judge_used = False
        judge_compliant = False
        judge_verdict = None
        judge_led = TokenLedger()
        if chosen is None:
            prompt = (
                f"Question: {t.prompt}\nProposed final answer: {cands[0]['answer']}"
            )
            jtxt, judge_led = call(prompt, JUDGE_SYSTEM, "json_schema_judge", 24,
                                   response_format=JUDGE_FORMAT)
            try:
                obj = json.loads(jtxt)
                judge_verdict = obj.get("verdict")
                judge_compliant = judge_verdict in ("ACCEPT", "REJECT")
            except (ValueError, TypeError):
                judge_compliant = False
            judge_used = True
            chosen = cands[0] if judge_verdict == "ACCEPT" else cands[1]

        cert_tok = sum(c["ledger"].strict_tokens for c in cands)
        row = {
            "task_id": t.id, "domain": t.domain, "gold": t.answer,
            "direct_answer": direct_ans,
            "direct_correct": normalize_answer(direct_ans) == normalize_answer(t.answer),
            "direct_tokens": direct_led.strict_tokens,
            "cert_answers": [c["answer"] for c in cands],
            "certs": [c["certs"] for c in cands],
            "cert_pass": [c["cert_pass"] for c in cands],
            "judge_used": judge_used, "judge_compliant": judge_compliant,
            "judge_verdict": judge_verdict, "judge_text": jtxt if judge_used else None,
            "judge_tokens": judge_led.strict_tokens,
            "chosen_answer": chosen["answer"] if chosen else "",
            "cert_first_correct": (normalize_answer(chosen["answer"]) == normalize_answer(t.answer))
                                  if chosen else False,
            "cert_first_tokens": cert_tok + judge_led.strict_tokens,
        }
        rows.append(row)
        print(f"{t.id} direct={int(row['direct_correct'])} cert={int(row['cert_first_correct'])} "
              f"cert_pass={row['cert_pass']} judge={judge_used}/{judge_compliant} "
              f"tok={row['direct_tokens']} vs {row['cert_first_tokens']}", flush=True)

    n = len(rows)
    out = {
        "claim": "Single-model real-API architecture pilot (certificate-first + JSON-schema judge)",
        "endpoint": SMOKE_URL, "model": args.model, "n_tasks": n,
        "direct_accuracy": round(sum(r["direct_correct"] for r in rows) / n, 4),
        "cert_first_accuracy": round(sum(r["cert_first_correct"] for r in rows) / n, 4),
        "mean_direct_tokens": round(sum(r["direct_tokens"] for r in rows) / n, 1),
        "mean_cert_first_tokens": round(sum(r["cert_first_tokens"] for r in rows) / n, 1),
        "certificate_accept_rate": round(sum(any(r["cert_pass"]) for r in rows) / n, 4),
        "judge_call_rate": round(sum(r["judge_used"] for r in rows) / n, 4),
        "judge_compliance_rate": round(sum(r["judge_compliant"] for r in rows)
                                       / max(1, sum(r["judge_used"] for r in rows)), 4),
        "rows": rows,
        "meta_critique": (
            "One anonymous model in both arms: this validates the control loop, "
            "certificate parsers, constrained-verdict protocol and once-only "
            "real usage accounting, NOT a weak/frontier cost advantage.  "
            "Small n, exact-match grading, no price data."
        ),
    }
    path = ROOT / args.out
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
