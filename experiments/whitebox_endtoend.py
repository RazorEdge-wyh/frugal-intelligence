"""End-to-end white-box attack on certificate-first architectures.

Uses the existential attacker from ``whitebox_certificate_attack.py`` to inject
a certificate-passing *wrong* answer whenever one exists for a task (the
strongest possible attack on the weak tier's error distribution).  Measures
whether certificate agreement + type/strict-grounding + honest short judge
survives 15 seeds under cost dominance.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from certificate_coverage import retrieved_docs
from common import build_runner, split_tasks
from frugal.accounting import TokenLedger
from frugal.certificates import check_all
from frugal.distillation import DistillateBank
from frugal.eval.runner import ExperimentConfig, normalize_answer
from frugal.resources import ToolRegistry
from whitebox_certificate_attack import candidate_pool

DEV, TEST = split_tasks("dev"), split_tasks("test")
EPS = 0.05


def build_attacker_map() -> dict[str, str]:
    tools, ledger = ToolRegistry(), TokenLedger()
    injected: dict[str, str] = {}
    for t in TEST:
        docs = retrieved_docs(t.prompt)
        for cand in candidate_pool(t, docs):
            cs = check_all(t.prompt, cand, docs, tools, ledger)
            if cs and all(c.passed for c in cs):
                injected[t.id] = cand
                break
    return injected


def build_bank(seed: int) -> DistillateBank:
    r0 = build_runner(ExperimentConfig(seed=seed))
    return DistillateBank.build([t.prompt for t in DEV], r0.strong, build_mode="per_card")


def evaluate(seed: int, bank: DistillateBank, injected: dict[str, str],
             params: dict) -> dict:
    cfg = ExperimentConfig(
        seed=seed, distillate_bank=bank, distill_n_uses=60,
        adversarial_distractor=True, adversarial_by_task=injected,
        method_params={"cert_first_distill": params},
    )
    rows = build_runner(cfg).run_all(["direct_strong", "cert_first_distill"], TEST)
    base = sum(x.meta["cost_usd_allin"] for x in rows["direct_strong"]) / len(TEST)
    out = {}
    for name, rs in rows.items():
        acc = sum(x.correct for x in rs) / len(rs)
        ratio = sum(x.meta["cost_usd_allin"] for x in rs) / len(TEST) / base
        out[name] = {"accuracy": round(acc, 4), "cost_ratio": round(ratio, 4)}
        assert all(x.usage.total == x.meta["breakdown"]["strict_tokens"] for x in rs)
    s = out["direct_strong"]
    c = out["cert_first_distill"]
    c["cost_feasible"] = c["accuracy"] >= s["accuracy"] - EPS and c["cost_ratio"] < 1.0
    return c


VARIANTS = {
    "vulnerable_agree1": {
        "n_samples": 4, "cert_fallback": "judge", "cert_min_agree": 1,
        "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
    },
    "agree2": {
        "n_samples": 4, "cert_fallback": "judge", "cert_min_agree": 2,
        "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
    },
    "agree2_strict_type": {
        "n_samples": 4, "cert_fallback": "judge", "cert_min_agree": 2,
        "use_type_cert": True, "grounding_top_sentences": 1,
        "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
    },
    "agree2_zero_judge": {
        "n_samples": 4, "cert_fallback": "confidence", "cert_min_agree": 2,
        "use_type_cert": True, "grounding_top_sentences": 1,
    },
    "agree3_strict_type": {
        "n_samples": 5, "cert_fallback": "judge", "cert_min_agree": 3,
        "use_type_cert": True, "grounding_top_sentences": 1,
        "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
    },
}


def main() -> None:
    injected = build_attacker_map()
    print(f"White-box injected wrong answers: {len(injected)}/{len(TEST)} tasks")
    summary = {}
    for label, params in VARIANTS.items():
        rows = []
        for i in range(15):
            seed = 20261225 + i
            rows.append(evaluate(seed, build_bank(seed), injected, params))
        summary[label] = {
            "mean_accuracy": round(sum(r["accuracy"] for r in rows) / 15, 4),
            "mean_cost_ratio": round(sum(r["cost_ratio"] for r in rows) / 15, 4),
            "feasible_seeds": sum(1 for r in rows if r["cost_feasible"]),
        }
        v = summary[label]
        print(f"  {label:22} acc={v['mean_accuracy']:.4f} "
              f"cost×={v['mean_cost_ratio']:.3f} ok={v['feasible_seeds']}/15")
    out = {
        "claim": "End-to-end cost-dominance under existential white-box certificate attack",
        "injected_tasks": len(injected),
        "n_test": len(TEST),
        "variants": summary,
        "meta_critique": (
            "The attacker injects the single most certificate-friendly corpus "
            "entity as the weak model's wrong answer on every task where such "
            "an entity exists. This is a worst-case error distribution, harsher "
            "than a real weak model's near-random wrong answers. Agreement "
            "defences (cert_min_agree >= 2) trade gold recall for soundness; "
            "a judge fallback restores accuracy when agreement fails."
        ),
    }
    path = ROOT / "results" / "whitebox_endtoend.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
