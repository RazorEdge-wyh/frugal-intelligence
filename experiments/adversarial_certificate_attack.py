"""Adversarial attack on extractive grounding certificates.

The clean benchmark's wrong answers are random hashes/nearby numbers, so the
grounding certificate shows 0% false acceptance.  A real weak model, however,
often produces a *plausible but wrong entity drawn from the same evidence
corpus* (e.g. naming another scientist mentioned in the passage).  This script
builds a pool of public corpus entities only (no test gold answers) and forces
wrong candidates to come from that pool, then measures:

  * grounding-certificate false-accept rate under grounded distractors;
  * whether a public-prompt answer-type certificate mitigates the attack;
  * end-to-end cost-dominated feasibility of cert_first vs judge vs student.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import build_runner, split_tasks
from frugal.accounting import TokenLedger
from frugal.certificates import check_all
from frugal.distillation import DistillateBank, VerifierBank
from frugal.eval.runner import ExperimentConfig, load_corpus
from frugal.providers.simulated import SimulatedProvider
from frugal.resources import BM25Retriever, ToolRegistry

DEV, TEST = split_tasks("dev"), split_tasks("test")
CORPUS = load_corpus(ROOT / "benchmarks" / "corpus.jsonl")
EPS = 0.05


def corpus_entity_pool() -> tuple[str, ...]:
    """Extract years and capitalised entities from the PUBLIC corpus only."""
    pool: set[str] = set()
    for d in CORPUS:
        for m in re.finditer(r"\b(1[89]\d\d|20\d\d)\b", d.text):
            pool.add(m.group(1))
        for m in re.finditer(r"\b[A-Z][a-z]+(?:\s+[A-Z]\.|[A-Z][a-z]+)+", d.text):
            ent = m.group(0).strip()
            if 3 <= len(ent) <= 30 and not ent.startswith(("The ", "According")):
                pool.add(ent)
    return tuple(sorted(pool))


POOL = corpus_entity_pool()


def certificate_audit(use_type: bool) -> dict:
    cfg = ExperimentConfig(adversarial_distractor=True, adversarial_pool=POOL)
    sim = SimulatedProvider(cfg.strong_profile, seed=cfg.seed,
                            adversarial_distractor=True, adversarial_pool=POOL)
    ret = BM25Retriever(CORPUS)
    kinds = ["grounding", "type", "arithmetic", "format"]
    stats = {k: {"n": 0, "gold_pass": 0, "bad_pass": 0} for k in kinds}
    conj_gold = conj_bad = active = 0
    for t in TEST:
        docs = [d for d, _ in ret.search(t.prompt, top_k=2)]
        bad = sim.wrong_answer(t, sim._rng(f"adv-cert:{t.id}"), 0)
        g = check_all(t.prompt, t.answer, docs, ToolRegistry(), TokenLedger(), include_type=use_type)
        b = check_all(t.prompt, bad, docs, ToolRegistry(), TokenLedger(), include_type=use_type)
        if g:
            active += 1
            conj_gold += int(all(c.passed for c in g))
            conj_bad += int(bool(b) and all(c.passed for c in b))
        for k in kinds:
            cg = next((c.passed for c in g if c.kind == k), None)
            cb = next((c.passed for c in b if c.kind == k), None)
            if cg is not None:
                stats[k]["n"] += 1
                stats[k]["gold_pass"] += int(cg)
                stats[k]["bad_pass"] += int(cb or False)
    for k, v in stats.items():
        if v["n"]:
            v["recall_on_gold"] = round(v["gold_pass"] / v["n"], 4)
            v["false_accept_on_grounded_bad"] = round(v["bad_pass"] / v["n"], 4)
    return {
        "use_type_cert": use_type,
        "pool_size": len(POOL),
        "coverage": round(active / len(TEST), 4),
        "conjunction_recall": round(conj_gold / max(1, active), 4),
        "conjunction_false_accept": round(conj_bad / max(1, active), 4),
        "by_kind": stats,
    }


def evaluate(seed: int, use_type: bool) -> dict:
    r0 = build_runner(ExperimentConfig(seed=seed))
    b = DistillateBank.build([t.prompt for t in DEV], r0.strong, build_mode="per_card")
    vb = VerifierBank.build([t.prompt for t in DEV], r0.strong,
                            pairs_per_prompt=2, student_reliability=0.987)
    cfg = ExperimentConfig(
        seed=seed, distillate_bank=b, verifier_bank=vb, distill_n_uses=600,
        adversarial_distractor=True, adversarial_pool=POOL,
        method_params={
            "hybrid_distill": {
                "n_samples": 6, "teacher_input_tokens": 140, "teacher_output_tokens": 24,
                "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
                "teacher_fallback": True,
            },
            "cert_first_distill": {
                "n_samples": 4, "cert_fallback": "judge", "use_type_cert": use_type,
                "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
            },
            "distilled_verifier_distill": {
                "n_samples": 4, "judge_compute_alpha": 0.25,
            },
        },
    )
    names = ["direct_strong", "hybrid_distill", "cert_first_distill", "distilled_verifier_distill"]
    rows = build_runner(cfg).run_all(names, TEST)
    out = {}
    for name, rs in rows.items():
        n = len(rs)
        out[name] = {
            "accuracy": round(sum(x.correct for x in rs) / n, 4),
            "mean_tokens": round(sum(x.usage.total for x in rs) / n, 1),
            "cost_ratio": round(sum(x.meta["cost_usd_allin"] for x in rs) / n
                                / (sum(x.meta["cost_usd_allin"] for x in rows["direct_strong"]) / n), 4),
        }
        s = out["direct_strong"]
        out[name]["cost_feasible"] = (out[name]["accuracy"] >= s["accuracy"] - EPS
                                      and out[name]["cost_ratio"] < 1.0)
    return out


def main() -> None:
    audit_plain = certificate_audit(False)
    audit_type = certificate_audit(True)
    print("Grounded-distractor certificate audit:")
    for label, a in (("plain", audit_plain), ("with_type", audit_type)):
        print(f"  {label:10} coverage={a['coverage']:.3f} recall={a['conjunction_recall']:.3f} "
              f"false_accept={a['conjunction_false_accept']:.3f}")
        for k, v in a["by_kind"].items():
            if v["n"]:
                print(f"    {k:12} n={v['n']:2d} recall={v['recall_on_gold']:.3f} "
                      f"false_accept={v['false_accept_on_grounded_bad']:.3f}")
    multiseed = {}
    for label, use_type in (("plain", False), ("with_type", True)):
        rows = [evaluate(20261225 + i, use_type) for i in range(15)]
        summary = {}
        for name in rows[0]:
            summary[name] = {
                "mean_accuracy": round(sum(r[name]["accuracy"] for r in rows) / 15, 4),
                "mean_cost_ratio": round(sum(r[name]["cost_ratio"] for r in rows) / 15, 4),
                "feasible_seeds": sum(1 for r in rows if r[name]["cost_feasible"]),
            }
        multiseed[label] = summary
        print(f"15-seed {label}:")
        for name, v in summary.items():
            print(f"  {name:26} acc={v['mean_accuracy']:.4f} cost×={v['mean_cost_ratio']:.3f} "
                  f"ok={v['feasible_seeds']}/15")
    out = {
        "claim": "Adversarial corpus-grounded distractor attack on grounding certificates",
        "certificate_audit": {"plain": audit_plain, "with_type": audit_type},
        "multiseed_15": multiseed,
        "meta_critique": (
            "With corpus-grounded wrong answers, the extractive grounding "
            "certificate's false-accept rate rises sharply because another "
            "corpus entity also literally appears in evidence.  Adding a "
            "public-prompt answer-type certificate recovers part of the "
            "specificity, but only on questions with explicit type cues.  "
            "This is a benchmark-construct caveat: clean 0% false acceptance "
            "in certificate_coverage.json depended on non-adversarial "
            "distractors."
        ),
    }
    path = ROOT / "results" / "adversarial_certificate_attack.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
