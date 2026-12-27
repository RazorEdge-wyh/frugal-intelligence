"""Zero-leakage certificate coverage, precision and cost-dominated verification.

Audits ``src/frugal/certificates.py`` on the held-out test split:
  * how many prompts admit a deterministic public-prompt certificate;
  * recall P(pass | gold) and false-accept P(pass | wrong) per certificate kind;
  * end-to-end cost-dominated feasibility of ``cert_first_distill`` under
    calibrated and miscalibrated weak confidence, compared with
    ``tool_oracle_distill`` and ``hybrid_distill``.

Gold answers are used ONLY in this offline measurement harness, never by the
method itself.  The grounding certificate's precision isexpected to be high on
this benchmark because factual answers are extractive from the public corpus by
construction; that is a construct-validity caveat, not a general result.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import build_runner, split_tasks
from frugal.certificates import check_all
from frugal.distillation import DistillateBank
from frugal.eval.runner import ExperimentConfig, load_corpus
from frugal.providers.simulated import SimulatedProvider
from frugal.resources import BM25Retriever, ToolRegistry
from frugal.accounting import TokenLedger
from frugal.types import Price

DEV, TEST = split_tasks("dev"), split_tasks("test")
N_USES, EPS = 60, 0.05
CORPUS = load_corpus(ROOT / "benchmarks" / "corpus.jsonl")


def retrieved_docs(prompt: str) -> list:
    ret = BM25Retriever(CORPUS)
    hits = ret.search(prompt, top_k=2)
    kept = ret.trim([d for d, _ in hits], 190)
    return kept


def recall_and_false_accept() -> dict:
    cfg = ExperimentConfig()
    sim = SimulatedProvider(cfg.strong_profile, seed=cfg.seed)
    by_kind = defaultdict(lambda: {"n": 0, "gold_pass": 0, "wrong_pass": 0})
    any_active = 0
    gold_pass_any = wrong_pass_any = 0
    details = []
    for t in TEST:
        docs = retrieved_docs(t.prompt)
        tools = ToolRegistry()
        gold_certs = check_all(t.prompt, t.answer, docs, tools, TokenLedger())
        wrong = sim._distractor(t, sim._rng(f"cert-audit:{t.id}"), 0)
        wrong_certs = check_all(t.prompt, wrong, docs, tools, TokenLedger())
        kinds = sorted({c.kind for c in gold_certs})
        if kinds:
            any_active += 1
            gold_pass_any += int(all(c.passed for c in gold_certs))
            wrong_pass_any += int(bool(wrong_certs) and all(c.passed for c in wrong_certs))
        for kind in kinds:
            g = next((c.passed for c in gold_certs if c.kind == kind), False)
            w = next((c.passed for c in wrong_certs if c.kind == kind), False)
            by_kind[kind]["n"] += 1
            by_kind[kind]["gold_pass"] += int(g)
            by_kind[kind]["wrong_pass"] += int(w)
        details.append({"task_id": t.id, "domain": t.domain, "kinds": kinds,
                        "gold_pass": all(c.passed for c in gold_certs) if gold_certs else None,
                        "wrong_pass": all(c.passed for c in wrong_certs) if wrong_certs else None})
    for k, v in by_kind.items():
        v["recall"] = round(v["gold_pass"] / v["n"], 4)
        v["false_accept"] = round(v["wrong_pass"] / v["n"], 4)
    return {
        "n_tasks": len(TEST),
        "coverage": round(any_active / len(TEST), 4),
        "conjunction_recall_on_gold": round(gold_pass_any / any_active, 4),
        "conjunction_false_accept_on_wrong": round(wrong_pass_any / any_active, 4),
        "by_kind": dict(by_kind),
        "per_task": details,
    }


def bank(seed: int = 20261225) -> DistillateBank:
    r = build_runner(ExperimentConfig(seed=seed))
    return DistillateBank.build([t.prompt for t in DEV], r.strong, build_mode="per_card")


def evaluate(p: dict, *, seed: int = 20261225, b: DistillateBank | None = None,
             r_price: float | None = None, bias: float = 0.0,
             conf_noise: float | None = None, tasks: list | None = None) -> dict:
    b = b or bank(seed)
    cfg = ExperimentConfig(seed=seed, distillate_bank=b, distill_n_uses=N_USES,
                           method_params=p, weak_confidence_bias=bias)
    if conf_noise is not None:
        cfg.weak_profile.confidence_noise = conf_noise
    if r_price is not None:
        sp = cfg.strong_profile.price
        cfg.weak_profile.price = Price(
            input_per_m=sp.input_per_m * r_price,
            output_per_m=sp.output_per_m * r_price,
            cached_input_per_m=sp.cached_input_per_m * r_price,
        )
    names = ["direct_strong", "tool_oracle_distill", "cert_first_distill"]
    rows = build_runner(cfg).run_all(names, tasks or TEST)
    out = {}
    for name, rs in rows.items():
        n = len(rs)
        out[name] = {
            "accuracy": round(sum(x.correct for x in rs) / n, 4),
            "mean_tokens": round(sum(x.usage.total for x in rs) / n, 1),
            "cost": sum(x.meta["cost_usd_allin"] for x in rs) / n,
            "strong_call_rate": round(sum(
                any(e.stage == "teacher_fallback" for e in x.events) for x in rs) / n, 4),
        }
    s_acc, s_cost = out["direct_strong"]["accuracy"], out["direct_strong"]["cost"]
    for v in out.values():
        v["cost_ratio_vs_strong"] = round(v["cost"] / s_cost, 4)
        v["cost_feasible"] = v["accuracy"] >= s_acc - EPS and v["cost"] < s_cost
        v.pop("cost")
    return out


def main() -> None:
    audit = recall_and_false_accept()
    print("Certificate audit:")
    print(f"  coverage={audit['coverage']:.3f} recall={audit['conjunction_recall_on_gold']:.3f} "
          f"false_accept={audit['conjunction_false_accept_on_wrong']:.3f}")
    for k, v in audit["by_kind"].items():
        print(f"  {k:12} n={v['n']:2d} recall={v['recall']:.3f} false_accept={v['false_accept']:.3f}")

    base = {"tool_oracle_distill": {"n_samples": 4, "confidence_threshold": 0.75}}
    fallbacks = {}
    for fb in ("confidence", "frontier_solve", "judge"):
        p = {**base, "cert_first_distill": {
            "n_samples": 4, "cert_fallback": fb, "confidence_fallback": False,
            "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
        }}
        r = evaluate(p)
        fallbacks[fb] = r
        c = r["cert_first_distill"]
        print(f"C1 fallback={fb:15} acc={c['accuracy']:.3f} cost×={c['cost_ratio_vs_strong']:.3f} "
              f"strong_call={c['strong_call_rate']:.2f} ok={c['cost_feasible']}")

    # 15-seed calibrated and miscalibrated comparison.
    multiseed = {}
    for label, bias, noise in (("calibrated", 0.0, None), ("miscalibrated", 0.20, 0.25)):
        rows = []
        for i in range(15):
            seed = 20261225 + i
            p = {**base, "cert_first_distill": {
                "n_samples": 4, "cert_fallback": "confidence",
                "confidence_fallback": False,
            }}
            r = evaluate(p, seed=seed, b=bank(seed), bias=bias, conf_noise=noise)
            rows.append({"seed": seed,
                         "cert": r["cert_first_distill"],
                         "tool": r["tool_oracle_distill"],
                         "strong": r["direct_strong"]})
        multiseed[label] = {
            "cert_mean_accuracy": round(sum(x["cert"]["accuracy"] for x in rows) / 15, 4),
            "cert_mean_cost_ratio": round(sum(x["cert"]["cost_ratio_vs_strong"] for x in rows) / 15, 4),
            "cert_feasible": sum(x["cert"]["cost_feasible"] for x in rows),
            "tool_mean_accuracy": round(sum(x["tool"]["accuracy"] for x in rows) / 15, 4),
            "tool_mean_cost_ratio": round(sum(x["tool"]["cost_ratio_vs_strong"] for x in rows) / 15, 4),
            "tool_feasible": sum(x["tool"]["cost_feasible"] for x in rows),
            "strong_mean_accuracy": round(sum(x["strong"]["accuracy"] for x in rows) / 15, 4),
            "n_seeds": 15,
        }
        print(f"C2 {label}: cert acc={multiseed[label]['cert_mean_accuracy']:.4f} "
              f"cost×={multiseed[label]['cert_mean_cost_ratio']:.3f} "
              f"ok={multiseed[label]['cert_feasible']}/15 | tool "
              f"ok={multiseed[label]['tool_feasible']}/15")

    # Price-ratio sweep for the zero-judge certificate path.
    rsweep = {}
    for r_price in (0.02, 0.04, 0.08, 0.15, 0.30, 0.50):
        p = {**base, "cert_first_distill": {
            "n_samples": 4, "cert_fallback": "confidence",
            "confidence_fallback": False,
        }}
        r = evaluate(p, r_price=r_price)
        rsweep[str(r_price)] = r["cert_first_distill"]
        print(f"C3 r={r_price:.2f} acc={r['cert_first_distill']['accuracy']:.3f} "
              f"cost×={r['cert_first_distill']['cost_ratio_vs_strong']:.3f} "
              f"ok={r['cert_first_distill']['cost_feasible']}")

    out = {
        "claim": "Deterministic public-prompt certificates as a zero-judge verification path",
        "C0_certificate_audit": audit,
        "C1_fallback_modes": fallbacks,
        "C2_multiseed": multiseed,
        "C3_price_sensitivity": rsweep,
        "meta_critique": (
            "The grounding certificate's low false-accept rate relies on this "
            "benchmark's factual answers being extractive substrings of the "
            "public corpus.  On paraphrased, closed-book or multi-hop answers "
            "its recall collapses; the arithmetic and format certificates are "
            "sound but cover only prompts with explicit public structure.  "
            "Therefore certificate-first verification is a *task-dependent* "
            "substitute for a frontier judge, not a universal one."
        ),
    }
    path = ROOT / "results" / "certificate_coverage.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
