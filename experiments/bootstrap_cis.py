"""Domain-cluster bootstrap confidence intervals for fourth-order headline results.

Task-level iid bootstrap understates uncertainty when tasks share a domain
(computation, factual, multi_hop, ...).  This script resamples the 7 task
domains as clusters across 15 seeds and reports 95% CIs for accuracy, accuracy
gap vs the concise frontier baseline, cost ratio, and P(parity & cost
dominance).  It also reports the iid task-level CI for contrast.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import build_runner, split_tasks
from frugal.distillation import DistillateBank, VerifierBank
from frugal.eval.runner import ExperimentConfig

DEV, TEST = split_tasks("dev"), split_tasks("test")
EPS = 0.05
N_BOOT = 2000
NAMES = ["direct_strong", "cert_first_distill", "distilled_verifier_distill", "hybrid_distill"]


def collect() -> dict:
    """Return per-domain arrays of (accuracy, cost_ratio) for each method/seed."""
    data = defaultdict(lambda: defaultdict(list))
    domains = sorted({t.domain for t in TEST})
    for i in range(15):
        seed = 20261225 + i
        r0 = build_runner(ExperimentConfig(seed=seed))
        bank = DistillateBank.build([t.prompt for t in DEV], r0.strong, build_mode="per_card")
        vb = VerifierBank.build([t.prompt for t in DEV], r0.strong,
                                pairs_per_prompt=2, student_reliability=0.987)
        cfg = ExperimentConfig(
            seed=seed, distillate_bank=bank, verifier_bank=vb, distill_n_uses=60,
            method_params={
                "cert_first_distill": {
                    "n_samples": 4, "cert_min_agree": 2, "use_type_cert": True,
                    "grounding_top_sentences": 1, "cert_fallback": "judge",
                    "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
                },
                "distilled_verifier_distill": {
                    "n_samples": 4, "judge_compute_alpha": 0.25,
                },
                "hybrid_distill": {
                    "n_samples": 6, "teacher_input_tokens": 140, "teacher_output_tokens": 24,
                    "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
                    "teacher_fallback": True,
                },
            },
        )
        rows = build_runner(cfg).run_all(NAMES, TEST)
        base_cost = {t.id: x.meta["cost_usd_allin"]
                     for t, x in zip(TEST, rows["direct_strong"])}
        for name in NAMES:
            for t, x in zip(TEST, rows[name]):
                data[name][t.domain].append({
                    "correct": int(x.correct),
                    "ratio": x.meta["cost_usd_allin"] / max(1e-12, base_cost[t.id]),
                })
    return {"data": {k: dict(v) for k, v in data.items()}, "domains": domains}


def ci(vals: list[float]) -> tuple[float, float]:
    s = sorted(vals)
    return round(s[int(0.025 * len(s))], 4), round(s[int(0.975 * len(s))], 4)


def bootstrap(data: dict, domains: list[str], *, cluster: bool) -> dict:
    rng = random.Random(20261227)
    # Flatten to clusters: domain clusters or individual task clusters.
    if cluster:
        units = {name: [data[name][d] for d in domains] for name in NAMES}
    else:
        units = {}
        for name in NAMES:
            flat = []
            for d in domains:
                for rec in data[name][d]:
                    flat.append([rec])
            units[name] = flat
    n_units = len(units[NAMES[0]])
    out = {}
    for name in NAMES:
        accs, gaps, ratios, feas = [], [], [], []
        for _ in range(N_BOOT):
            idx = [rng.randrange(n_units) for _ in range(n_units)]
            def agg(fn):
                return sum(fn(rec) for j in idx for rec in units[name][j]) / sum(
                    len(units[name][j]) for j in idx)
            def agg_strong(fn):
                return sum(fn(rec) for j in idx for rec in units["direct_strong"][j]) / sum(
                    len(units["direct_strong"][j]) for j in idx)
            a = agg(lambda r: r["correct"])
            s = agg_strong(lambda r: r["correct"])
            cr = agg(lambda r: r["ratio"]) / max(1e-12, agg_strong(lambda r: r["ratio"]))
            accs.append(a)
            gaps.append(a - s)
            ratios.append(cr)
            feas.append(int(a >= s - EPS and cr < 1.0))
        out[name] = {
            "mean_accuracy": round(sum(accs) / N_BOOT, 4),
            "accuracy_ci95": ci(accs),
            "gap_vs_strong": round(sum(gaps) / N_BOOT, 4),
            "gap_ci95": ci(gaps),
            "p_gap_gt_minus_eps": round(sum(g > -EPS for g in gaps) / N_BOOT, 4),
            "mean_cost_ratio": round(sum(ratios) / N_BOOT, 4),
            "cost_ratio_ci95": ci(ratios),
            "p_parity_and_cost_dominance": round(sum(feas) / N_BOOT, 4),
        }
    return out


def main() -> None:
    raw = collect()
    cluster_stats = bootstrap(raw["data"], raw["domains"], cluster=True)
    iid_stats = bootstrap(raw["data"], raw["domains"], cluster=False)
    print("Domain-cluster bootstrap (7 clusters x 15 seeds, B=2000):")
    for m in NAMES:
        v = cluster_stats[m]
        print(f"  {m:26} acc={v['mean_accuracy']:.4f} CI={v['accuracy_ci95']} "
              f"gap={v['gap_vs_strong']:+.4f} CI={v['gap_ci95']} "
              f"cost×={v['mean_cost_ratio']:.3f} CI={v['cost_ratio_ci95']} "
              f"P(feas)={v['p_parity_and_cost_dominance']:.3f}")
    print("Task-level iid bootstrap (for contrast):")
    for m in NAMES:
        v = iid_stats[m]
        print(f"  {m:26} gap_ci95={v['gap_ci95']} cost_ci95={v['cost_ratio_ci95']}")
    out = {
        "claim": "Domain-cluster bootstrap CIs for fourth-order headline results",
        "n_seeds": 15, "n_domains": len(raw["domains"]), "n_boot": N_BOOT,
        "domains": raw["domains"],
        "cluster_bootstrap": cluster_stats,
        "task_iid_bootstrap": iid_stats,
        "meta_critique": (
            "Only 7 domain clusters are available, so cluster bootstrap CIs are "
            "coarse and rely on the exchangeability of domains. The iid task "
            "bootstrap is shown only for contrast and is optimistically narrow "
            "when domain-level effects exist."
        ),
    }
    path = ROOT / "results" / "bootstrap_cis.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
