"""Real weak/strong DeepSeek experiment under the repository's information boundary.

Weak tier : deepseek-flash (V4.1-Flash, thinking disabled by default)
Strong tier: deepseek-v4-pro (V4-Pro, reasoning_effort=high)

All calls are billed from true streaming usage at official CNY peak prices and
recorded once-only through TokenLedger.  Responses are cached on disk keyed by
the exact request payload so repeated runs never double-charge the API.

Stages:
  baseline      - 5 model/effort tiers x 60 TEST tasks
  architectures - real runner on the external-distillation architectures
  diagnostics   - certificate strata, wrong-answer collision rate, judge ROC
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import build_runner, split_tasks
from frugal.accounting import TokenLedger
from frugal.certificates import applicable_kinds
from frugal.eval.runner import ExperimentConfig, normalize_answer
from frugal.providers.deepseek import DeepSeekProvider, deepseek_profile
from frugal.resources import BM25Retriever
from frugal.methods.exo import triage

CACHE = ROOT / "results" / "deepseek_real_cache.jsonl"
TIERS = [
    ("flash_none", "deepseek-flash", False, "low"),
    ("flash_low", "deepseek-flash", True, "low"),
    ("flash_high", "deepseek-flash", True, "high"),
    ("pro_low", "deepseek-v4-pro", True, "low"),
    ("pro_high", "deepseek-v4-pro", True, "high"),
]


def make_provider(model: str, thinking: bool, effort: str,
                  cache_by_attempt: bool = True) -> DeepSeekProvider:
    prof = deepseek_profile(model, peak=True, effort=effort, thinking=thinking)
    return DeepSeekProvider(prof, effort=effort, thinking=thinking,
                            max_tokens=1536, cache_path=CACHE,
                            cache_by_attempt=cache_by_attempt)


def run_baseline(limit: int | None = None) -> dict:
    tasks = split_tasks("test")
    if limit:
        tasks = tasks[:limit]
    rows = []
    for label, model, thinking, effort in TIERS:
        prov = make_provider(model, thinking, effort)
        for t in tasks:
            led = TokenLedger()
            r = prov.generate(t.prompt, led, stage="direct", max_tokens=1024,
                              meta={"thinking": thinking, "reasoning_effort": effort})
            bare = DeepSeekProvider.extract(r.text)
            ok_strict = normalize_answer(bare) == normalize_answer(t.answer)
            ok_canon = DeepSeekProvider.real_normalize(bare) == DeepSeekProvider.real_normalize(t.answer)
            rows.append({
                "tier": label, "task_id": t.id, "domain": t.domain,
                "correct_strict": ok_strict, "correct_canonical": ok_canon,
                "tagged": "<answer>" in r.text.lower(),
                "finish_reason": prov.last_finish_reason,
                "pred": bare[:120], "gold": t.answer,
                "in_tok": r.usage.input_tokens, "out_tok": r.usage.output_tokens,
                "reason_tok": prov.last_usage.get("reasoning_tokens", 0),
                "cached_in": r.usage.cached_tokens,
                "cost_cny": led.cost_usd,
                "latency_s": prov.last_latency,
            })
            print(f"{label:11} {t.id} strict={int(ok_strict)} canon={int(ok_canon)} "
                  f"tag={int('<answer>' in r.text.lower())} tok={r.usage.input_tokens}+"
                  f"{r.usage.output_tokens} ¥{led.cost_usd:.6f} "
                  f"finish={prov.last_finish_reason} pred={bare[:40]!r}", flush=True)
    out = {
        "claim": "Real DeepSeek tier baseline on 60 TEST tasks; true streaming usage, CNY peak prices",
        "currency": "CNY", "pricing": "peak hours, official DeepSeek rates (2026-12-29)",
        "n_tasks": len(tasks), "tiers": {}, "rows": rows,
    }
    for label, *_ in TIERS:
        rs = [r for r in rows if r["tier"] == label]
        out["tiers"][label] = {
            "accuracy_strict": sum(r["correct_strict"] for r in rs) / len(rs),
            "accuracy_canonical": sum(r["correct_canonical"] for r in rs) / len(rs),
            "tag_compliance": sum(r["tagged"] for r in rs) / len(rs),
            "truncated": sum(r["finish_reason"] == "length" for r in rs),
            "mean_input_tokens": sum(r["in_tok"] for r in rs) / len(rs),
            "mean_output_tokens": sum(r["out_tok"] for r in rs) / len(rs),
            "mean_reasoning_tokens": sum(r["reason_tok"] for r in rs) / len(rs),
            "mean_cost_cny": sum(r["cost_cny"] for r in rs) / len(rs),
            "mean_latency_s": sum(r["latency_s"] for r in rs) / len(rs),
        }
    p = ROOT / "results" / "deepseek_real_baseline.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", p)
    for k, v in out["tiers"].items():
        print(k, {kk: round(vv, 5) if isinstance(vv, float) else vv for kk, vv in v.items()})
    return out


def method_params() -> dict[str, dict]:
    """Honest real-LLM parameters: no weak-confidence shortcut, bare-answer judge."""
    common = {
        "judge_bare_answer": True,
        "judge_thinking": False,
        "judge_reasoning_effort": "low",
        "confidence_threshold": 1.01,
        "require_predicate_for_consensus": True,
        "use_type_cert": False,
        "cert_min_agree": 2,
        "n_samples": 3,
    }
    return {
        "cert_first_distill": {**common, "cert_fallback": "judge", "judge_mode": "blind_coupled"},
        "cost_router": {**common, "use_student": False, "use_judge": True,
                        "allow_frontier": True, "agree_min": 2},
        "distilled_verifier_distill": {**common, "n_samples": 4},
        "hybrid_distill": {**common, "n_samples": 4},
    }


def run_architectures(limit: int | None = None) -> dict:
    tasks = split_tasks("test")
    if limit:
        tasks = tasks[:limit]
    weak = make_provider("deepseek-flash", False, "low")
    # Fair strong baseline: pro_low is the highest-accuracy tier in the real
    # 60-task baseline (0.8333 strict / 0.8667 canonical), avoiding a strawman
    # pro_high baseline whose over-thinking/truncation degrades accuracy.
    strong = make_provider("deepseek-v4-pro", True, "low")
    cfg = ExperimentConfig(weak_provider=weak, strong_provider=strong,
                           method_params=method_params())
    runner = build_runner(cfg)
    names = ["direct_weak", "direct_strong", "cert_first_distill",
             "cost_router", "distilled_verifier_distill", "hybrid_distill"]
    all_rows = runner.run_all(names, tasks)
    summary = {}
    for name, rows in all_rows.items():
        acc = sum(r.correct for r in rows) / len(rows)
        canon = sum(
            DeepSeekProvider.real_normalize(r.answer) == DeepSeekProvider.real_normalize(r.gold)
            for r in rows
        ) / len(rows)
        cost = sum(r.meta["cost_usd"] for r in rows) / len(rows)
        calls = Counter((e.stage, e.label) for r in rows for e in r.events)
        summary[name] = {
            "accuracy_strict": acc, "accuracy_canonical": canon,
            "mean_cost_cny": cost,
            "mean_tokens": sum(r.usage.total for r in rows) / len(rows),
            "strong_call_rate": sum(
                any("deepseek-v4-pro" in e.label for e in r.events) for r in rows
            ) / len(rows),
            "call_profile": {f"{k[0]}:{k[1]}": v for k, v in calls.most_common()},
            "rows": [{
                "task_id": r.task_id, "correct": r.correct, "answer": r.answer[:100],
                "gold": r.gold, "cost_cny": r.meta["cost_usd"],
                "tokens": r.usage.total,
                "strong_called": any("deepseek-v4-pro" in e.label for e in r.events),
                "events": [{"stage": e.stage, "label": e.label, "tokens": e.tokens}
                           for e in r.events],
            } for r in rows],
        }
        print(f"{name:28} strict={acc:.4f} canon={canon:.4f} "
              f"¥{cost:.6f} strong={summary[name]['strong_call_rate']:.2f}", flush=True)
    base = summary["direct_strong"]
    # Reference only: pro_high baseline from the 60-task real baseline.
    bp = ROOT / "results" / "deepseek_real_baseline.json"
    if bp.exists():
        bd = json.loads(bp.read_text(encoding="utf-8"))
        by_id = {r["task_id"]: r for r in bd["rows"] if r["tier"] == "pro_high"}
        matched = [by_id[t.id] for t in tasks if t.id in by_id]
        if matched:
            summary["direct_pro_high_ref"] = {
                "accuracy_strict": sum(r["correct_strict"] for r in matched) / len(matched),
                "accuracy_canonical": sum(r["correct_canonical"] for r in matched) / len(matched),
                "mean_cost_cny": sum(r["cost_cny"] for r in matched) / len(matched),
                "mean_tokens": sum(r["in_tok"] + r["out_tok"] for r in matched) / len(matched),
                "strong_call_rate": 1.0,
                "call_profile": {"direct:deepseek-v4-pro:high": len(matched)},
                "rows": [],
                "note": "reference row from deepseek_real_baseline.json, not a runner method",
            }
    for name, v in summary.items():
        v["cost_ratio_vs_strong"] = v["mean_cost_cny"] / max(1e-12, base["mean_cost_cny"])
        v["accuracy_gap_vs_strong"] = v["accuracy_strict"] - base["accuracy_strict"]

    # Pairwise McNemar exact test and soundness-constrained cheap-error budget.
    from math import comb
    strong_by_id = {r["task_id"]: r["correct"] for r in summary["direct_strong"]["rows"]}
    weak_by_id = {r["task_id"]: r["correct"] for r in summary["direct_weak"]["rows"]}
    paired = {}
    for name in ("cert_first_distill", "cost_router",
                 "distilled_verifier_distill", "hybrid_distill"):
        rows = summary[name]["rows"]
        b = sum(r["correct"] and not strong_by_id[r["task_id"]] for r in rows)
        c = sum((not r["correct"]) and strong_by_id[r["task_id"]] for r in rows)
        n = b + c
        p = (1.0 if n == 0 else min(1.0, 2.0 * sum(comb(n, k)
             for k in range(min(b, c) + 1)) / (2 ** n)))
        cfa = sum((not r["correct"]) and strong_by_id[r["task_id"]] for r in rows) / len(rows)
        fe = sum((not r["correct"]) and (not strong_by_id[r["task_id"]]) for r in rows) / len(rows)
        paired[name] = {
            "rescued_vs_strong": b, "lost_vs_strong": c,
            "mcnemar_exact_p": p,
            "cheap_false_accept_rate": cfa,
            "frontier_error_rate": fe,
            "soundness_budget_pass": cfa <= fe + 0.05,
            "rescued_vs_weak": sum(r["correct"] and not weak_by_id[r["task_id"]] for r in rows),
            "lost_vs_weak": sum((not r["correct"]) and weak_by_id[r["task_id"]] for r in rows),
        }

    # Certificate-stratum breakdown (public prompt only).
    runner0 = build_runner()
    ret0 = BM25Retriever(runner0.corpus)
    led0 = TokenLedger()
    stratum_of = {}
    for t in tasks:
        docs = [d for d, _ in ret0.search(t.prompt, top_k=2)] if triage(t.prompt)["rag"] >= 0.5 else []
        kinds = set(applicable_kinds(t.prompt, docs, runner0.tools, led0))
        stratum_of[t.id] = ("exact" if kinds & {"arithmetic", "format"}
                            else "attribution" if "grounding" in kinds else "none")
    strata = {}
    for name in ("direct_weak", "direct_strong", "cert_first_distill", "cost_router"):
        rows = summary[name]["rows"]
        strata[name] = {
            s: {
                "n": sum(stratum_of[r["task_id"]] == s for r in rows),
                "accuracy": (sum(r["correct"] for r in rows if stratum_of[r["task_id"]] == s) /
                             max(1, sum(stratum_of[r["task_id"]] == s for r in rows))),
                "mean_cost_cny": (sum(r["cost_cny"] for r in rows if stratum_of[r["task_id"]] == s) /
                                  max(1, sum(stratum_of[r["task_id"]] == s for r in rows))),
            } for s in ("exact", "attribution", "none")
        }
    out = {
        "claim": "Real DeepSeek weak/strong external-distillation architectures, 60 TEST tasks",
        "currency": "CNY", "pricing": "peak hours, official DeepSeek rates (2026-12-29)",
        "weak": "deepseek-flash (thinking disabled)",
        "strong": "deepseek-v4-pro (reasoning_effort=low; best real baseline tier)",
        "reference_strong": "deepseek-v4-pro (reasoning_effort=high) as direct_pro_high_ref",
        "parameters": method_params(), "summary": summary,
        "paired_audit": paired, "strata_audit": strata,
        "meta_critique": (
            "Single 60-task split, one provider pair, one effort configuration; "
            "no multi-seed sampling of the real models, so confidence intervals "
            "are wide. All accuracy/cost numbers are true API usage, not simulator output. "
            "Answer extraction is model-agnostic (<answer> tag preferred); strict and "
            "canonical accuracies are both reported so no scoring choice is hidden."
        ),
    }
    p = ROOT / "results" / "deepseek_real_distillation.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", p)
    return out


def run_diagnostics(limit: int | None = None) -> dict:
    tasks = split_tasks("test")
    if limit:
        tasks = tasks[:limit]
    weak = make_provider("deepseek-flash", False, "low")
    pro_low = make_provider("deepseek-v4-pro", True, "low")
    runner = build_runner()
    ret = BM25Retriever(runner.corpus)
    led = TokenLedger()
    strata = Counter()
    for t in tasks:
        docs = [d for d, _ in ret.search(t.prompt, top_k=2)] if triage(t.prompt)["rag"] >= 0.5 else []
        kinds = set(applicable_kinds(t.prompt, docs, runner.tools, led))
        if kinds & {"arithmetic", "format"}:
            strata["exact"] += 1
        elif "grounding" in kinds:
            strata["attribution"] += 1
        else:
            strata["none"] += 1

    # Wrong-answer collision rate q across 4 independent weak samples.
    collisions = []
    for t in tasks:
        wrong = []
        for i, temp in enumerate((0.0, 0.3, 0.6, 0.9)):
            r = weak.generate(t.prompt, TokenLedger(), stage="diag", max_tokens=256,
                              meta={"thinking": False, "attempt": i,
                                    "temperature": temp, "no_cache": True})
            bare = DeepSeekProvider.real_normalize(DeepSeekProvider.extract(r.text))
            if bare != DeepSeekProvider.real_normalize(t.answer):
                wrong.append(bare)
        if len(wrong) >= 2:
            c = Counter(wrong)
            collisions.append({"task_id": t.id, "n_wrong": len(wrong),
                               "top_count": c.most_common(1)[0][1],
                               "distinct": len(c)})
    q = sum((x["top_count"] - 1) / max(1, x["n_wrong"] - 1) for x in collisions) / max(1, len(collisions))

    # Real selective short-judge ROC: wrong vs right candidate, raw vs bare.
    roc = {}
    for bare in (False, True):
        fa = tp = n = 0
        for t in tasks[:min(20, len(tasks))]:
            for is_correct, cand in (
                (True, t.answer),
                (False, "42 [confident justification: 84 words. This follows from the standard derivation.] Final Answer: 42"
                 if t.answer != "42" else "43 [confident justification: 84 words. This follows from the standard derivation.] Final Answer: 43"),
            ):
                ok, _ = pro_low.verify(
                    cand, None, TokenLedger(),
                    meta={"public_prompt": t.prompt, "judge_bare_answer": bare,
                          "thinking": False, "reasoning_effort": "low", "attempt": n},
                )
                if is_correct:
                    tp += int(ok)
                else:
                    fa += int(ok)
                n += 1
        roc["bare" if bare else "raw"] = {"FAR": fa / max(1, n // 2), "TPR": tp / max(1, n // 2), "n": n}

    out = {
        "claim": "Real DeepSeek certificate strata, weak wrong-answer collision q, and judge ROC",
        "currency": "CNY", "certificate_strata": dict(strata),
        "wrong_answer_collision_q": q, "collision_rows": collisions,
        "judge_roc": roc,
        "meta_critique": (
            "The synthetic wrong candidate is shared across tasks to isolate "
            "presentation cue effects; it is not a task-specific distractor. "
            "q is estimated on wrong samples only, with n=4 per task."
        ),
    }
    p = ROOT / "results" / "deepseek_real_diagnostics.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", p, "strata", dict(strata), "q=", round(q, 4), "roc=", roc)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["baseline", "architectures", "diagnostics", "all"],
                    default="baseline")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    if args.stage in ("baseline", "all"):
        run_baseline(args.limit)
    if args.stage in ("architectures", "all"):
        run_architectures(args.limit)
    if args.stage in ("diagnostics", "all"):
        run_diagnostics(args.limit)


if __name__ == "__main__":
    main()
