"""Seventh-order audit: observable certificate coverage as a phase boundary.

The first six orders mostly varied *latent* environment parameters
(difficulty, externalisability, copula correlation, judge alpha, detectability).
A deployment engineer cannot measure those before running the system.  This
order instead stratifies tasks by an *observable, public-prompt-only* property:
which deterministic certificates are applicable.

Using the exact retrieval path of ``CertFirstDistill`` and
``applicable_kinds``, TEST tasks split into three disjoint strata:

* ``exact``       -- arithmetic or non-vacuous format certificate;
* ``attribution`` -- grounding predicate only (white-box breakable, 30/30);
* ``none``        -- no applicable certificate.

We then synthesise task mixes with controlled exact-certificate share and
measure whether cost-dominated external distillation survives.  A second axis
sweeps the cheap/frontier price ratio ``r`` on the two extreme mixes.
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import build_runner, split_tasks
from cost_router import BASE_PARAMS, evaluate
from frugal.accounting import TokenLedger
from frugal.certificates import applicable_kinds
from frugal.distillation import DistillateBank, VerifierBank
from frugal.eval.runner import ExperimentConfig
from frugal.methods.exo import triage
from frugal.resources import BM25Retriever
from frugal.types import Price

DEV, TEST = split_tasks("dev"), split_tasks("test")
EPS = 0.05
NAMES = ["direct_strong", "cost_router", "robust_no_consensus",
         "cert_first_distill", "distilled_verifier_distill", "hybrid_distill"]
STRATA = ("exact", "attribution", "none")


def classify(tasks: list, corpus=None) -> dict[str, list]:
    runner = build_runner()
    retriever = BM25Retriever(corpus if corpus is not None else runner.corpus)
    ledger = TokenLedger()
    out: dict[str, list] = {s: [] for s in STRATA}
    for t in tasks:
        docs = []
        if triage(t.prompt)["rag"] >= 0.5:
            docs = [d for d, _ in retriever.search(t.prompt, top_k=2)]
        kinds = set(applicable_kinds(t.prompt, docs, runner.tools, ledger))
        if kinds & {"arithmetic", "format"}:
            stratum = "exact"
        elif "grounding" in kinds:
            stratum = "attribution"
        else:
            stratum = "none"
        out[stratum].append(t)
    return out


def make_mix(pools: dict[str, list], counts: dict[str, int], rng: random.Random) -> list:
    chosen: list = []
    for stratum in STRATA:
        pool = pools[stratum]
        n = counts[stratum]
        for i in range(n):
            if n <= len(pool):
                base = pool[i]
            else:
                base = pool[rng.randrange(len(pool))]
            chosen.append(replace(base, id=f"mix_{stratum}_{i}"))
    rng.shuffle(chosen)
    return chosen


def method_params() -> dict:
    return {
        "cost_router": {**BASE_PARAMS, "confidence_threshold": 0.65,
                        "agree_min": 2, "use_student": True, "use_judge": True,
                        "allow_frontier": True, "detectability_weight": 1.0},
        "robust_no_consensus": {**BASE_PARAMS, "confidence_threshold": 1.01,
                                "use_student": True, "use_judge": True,
                                "allow_frontier": True, "detectability_weight": 1.0},
        "cert_first_distill": {**BASE_PARAMS, "cert_min_agree": 3,
                               "cert_fallback": "judge", "detectability_weight": 1.0,
                               "teacher_input_tokens": 140, "teacher_output_tokens": 24},
        "distilled_verifier_distill": {"n_samples": 4, "judge_compute_alpha": 0.25,
                                       "detectability_weight": 1.0},
        "hybrid_distill": {
            "n_samples": 6, "teacher_input_tokens": 140, "teacher_output_tokens": 24,
            "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
            "teacher_fallback": True, "detectability_weight": 1.0,
        },
    }


def build_cfg(seed: int, bank: DistillateBank, vb: VerifierBank,
              price_ratio: float | None = None) -> ExperimentConfig:
    cfg = ExperimentConfig(
        seed=seed, distillate_bank=bank, verifier_bank=vb, distill_n_uses=60,
        method_params=method_params(),
    )
    if price_ratio is not None:
        sp = cfg.strong_profile.price
        cfg.weak_profile.price = Price(
            input_per_m=sp.input_per_m * price_ratio,
            output_per_m=sp.output_per_m * price_ratio,
            cached_input_per_m=sp.cached_input_per_m * price_ratio,
        )
    return cfg


def summarise(rows: list[dict], names: list[str]) -> dict:
    out = {}
    for name in names:
        out[name] = {
            "mean_accuracy": round(sum(r[name]["accuracy"] for r in rows) / len(rows), 4),
            "mean_cost_ratio": round(sum(r[name]["cost_ratio"] for r in rows) / len(rows), 4),
            "feasible_seeds": sum(1 for r in rows if r[name]["feasible"]),
        }
    return out


def main() -> None:
    pools = classify(TEST)
    print("Observable strata:", {k: len(v) for k, v in pools.items()})

    r0 = build_runner(ExperimentConfig(seed=20261225))
    bank = DistillateBank.build([t.prompt for t in DEV], r0.strong, build_mode="per_card")
    vb = VerifierBank.build([t.prompt for t in DEV], r0.strong,
                            pairs_per_prompt=2, student_reliability=0.987)

    # Controlled exact-certificate share; non-exact remainder keeps the
    # benchmark's attribution:no-certificate ratio (30:7).
    mix_specs = {
        "exact_only": 1.00,
        "p75": 0.75,
        "p50": 0.50,
        "p25": 0.25,
        "attribution_only": 0.00,
        "none_only": 0.00,
        "benchmark": None,
    }
    mixes = {}
    for label, p_exact in mix_specs.items():
        if label == "benchmark":
            counts = {s: len(pools[s]) for s in STRATA}
        elif label == "exact_only":
            counts = {"exact": 60, "attribution": 0, "none": 0}
        elif label == "attribution_only":
            counts = {"exact": 0, "attribution": 60, "none": 0}
        elif label == "none_only":
            counts = {"exact": 0, "attribution": 0, "none": 60}
        else:
            n_exact = int(round(60 * p_exact))
            rem = 60 - n_exact
            counts = {"exact": n_exact,
                      "attribution": int(round(rem * 30 / 37)),
                      "none": rem - int(round(rem * 30 / 37))}
        mixes[label] = counts

    out = {}
    for label, counts in mixes.items():
        rows = []
        for i in range(15):
            seed = 20261225 + i
            rng = random.Random(seed + 7919)
            tasks = make_mix(pools, counts, rng)
            rows.append(evaluate(build_cfg(seed, bank, vb), tasks, names=NAMES))
        out[label] = summarise(rows, NAMES)
        print(f"\nMIX {label:17} exact={counts['exact']:2d} attrib={counts['attribution']:2d} "
              f"none={counts['none']:2d} strong={out[label]['direct_strong']['mean_accuracy']:.4f}")
        for name in NAMES[1:]:
            v = out[label][name]
            print(f"  {name:26} acc={v['mean_accuracy']:.4f} cost×={v['mean_cost_ratio']:.3f} "
                  f"ok={v['feasible_seeds']}/15")

    # Independent OOD certificate-free cohort: removes the 7-task duplication
    # caveat of ``none_only`` by testing the boundary on fresh, unique tasks.
    from frugal.eval.runner import load_skills
    from ood_generalization import generate
    ood_docs, ood_tasks = generate()
    ood_pools = classify(ood_tasks, corpus=ood_docs)
    ood_none = ood_pools["none"]
    ood_rows = []
    for i in range(15):
        seed = 20261225 + i
        ood_rows.append(evaluate(build_cfg(seed, bank, vb), ood_none,
                                 corpus=ood_docs, skills=load_skills(ROOT / "benchmarks" / "skills.json"),
                                 names=NAMES))
    out["ood_none_only"] = summarise(ood_rows, NAMES)
    print(f"\nMIX ood_none_only    n={len(ood_none)} fresh OOD tasks "
          f"strong={out['ood_none_only']['direct_strong']['mean_accuracy']:.4f}")
    for name in NAMES[1:]:
        v = out["ood_none_only"][name]
        print(f"  {name:26} acc={v['mean_accuracy']:.4f} cost×={v['mean_cost_ratio']:.3f} "
              f"ok={v['feasible_seeds']}/15")

    price_names = ["direct_strong", "cost_router", "cert_first_distill"]
    sweep = {}
    for label in ("exact_only", "attribution_only"):
        sweep[label] = {}
        for r in (0.01, 0.05, 0.10, 0.20, 0.30):
            rows = []
            for i in range(15):
                seed = 20261225 + i
                rng = random.Random(seed + 7919)
                tasks = make_mix(pools, mixes[label], rng)
                rows.append(evaluate(build_cfg(seed, bank, vb, price_ratio=r),
                                     tasks, names=price_names))
            sweep[label][f"{r:.2f}"] = summarise(rows, price_names)
            s = sweep[label][f"{r:.2f}"]
            print(f"PRICE {label:17} r={r:.2f} "
                  f"router={s['cost_router']['mean_accuracy']:.4f}@{s['cost_router']['mean_cost_ratio']:.3f}"
                  f"({s['cost_router']['feasible_seeds']}/15) "
                  f"cert={s['cert_first_distill']['mean_accuracy']:.4f}@"
                  f"{s['cert_first_distill']['mean_cost_ratio']:.3f}"
                  f"({s['cert_first_distill']['feasible_seeds']}/15)")

    result = {
        "claim": "Seventh-order phase boundary: observable certificate coverage vs cost dominance",
        "strata_sizes": {k: len(v) for k, v in pools.items()},
        "ood_none_strata_size": len(ood_none),
        "mix_counts": mixes,
        "mixes": out,
        "price_sweep": sweep,
        "meta_critique": (
            "Strata are defined by public-prompt certificate applicability, which "
            "is observable before deployment. Re-sampling from 7 no-certificate "
            "and 17 exact tasks inflates effective n via duplication; the "
            "independent ood_none_only cohort (fresh unique tasks) is included "
            "to check that boundary without duplication. All tasks retain the "
            "default detectability=0.5 and the mechanistic provider is still "
            "driven by latent difficulty, so this tests controller sensitivity "
            "to observable certificate coverage, not real-LLM semantics."
        ),
    }
    path = ROOT / "results" / "certificate_mix_phase.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
