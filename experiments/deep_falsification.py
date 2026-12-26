#!/usr/bin/env python3
"""Second-order falsification: execute the meta-critiques we wrote but never ran.

Three attacks on our own audit instruments:
  D1 — domain-cluster bootstrap (attacks A2's i.i.d. task assumption),
  D2 — joint multi-parameter world perturbations (attacks WORLD_MODEL_STRESS's
       one-at-a-time assumption),
  D3 — alternative IRT link functions (attacks the logistic form itself).

Each includes a meta-critique of its own validity.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import build_runner, split_tasks
from frugal.eval.runner import ExperimentConfig
from frugal.providers.base import ModelProfile
from frugal.providers.simulated import SimulatedProvider, solve_probability
from frugal.types import CAPABILITIES

TASKS = split_tasks("test")
FROZEN = json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))


def paired_rows(**sim_kwargs) -> dict:
    cfg = ExperimentConfig(method_params={"exo": FROZEN})
    r = build_runner(cfg)
    verb = sim_kwargs.pop("strong_verbosity", None)
    wp, sp = cfg.weak_profile, cfg.strong_profile
    if verb is not None:
        sp = ModelProfile(model_id=sp.model_id, capabilities=sp.capabilities,
                          price=sp.price, input_tokens_base=sp.input_tokens_base,
                          output_tokens_base=sp.output_tokens_base,
                          verbosity=verb, confidence_noise=sp.confidence_noise)
    r.weak = SimulatedProvider(wp, seed=cfg.seed, **sim_kwargs)
    r.strong = SimulatedProvider(sp, seed=cfg.seed, **sim_kwargs)
    exo = r.run("exo", TASKS)
    strong = r.run("direct_strong", TASKS)
    return {
        "by_domain": {
            t.domain: {
                "exo_correct": sum(x.correct for x, tt in zip(exo, TASKS) if tt.domain == t.domain),
                "strong_correct": sum(x.correct for x, tt in zip(strong, TASKS) if tt.domain == t.domain),
                "exo_tokens": sum(x.usage.total for x, tt in zip(exo, TASKS) if tt.domain == t.domain),
                "strong_tokens": sum(x.usage.total for x, tt in zip(strong, TASKS) if tt.domain == t.domain),
                "n": sum(1 for tt in TASKS if tt.domain == t.domain),
            }
            for t in TASKS
        },
        "gap": sum(x.correct for x in strong) / len(strong) - sum(x.correct for x in exo) / len(exo),
        "saving": 1.0 - (sum(x.usage.total for x in exo) / len(exo)) / (
            sum(x.usage.total for x in strong) / len(strong)
        ),
        "exo_tok": sum(x.usage.total for x in exo) / len(exo),
        "strong_tok": sum(x.usage.total for x in strong) / len(strong),
    }


def d1_cluster_bootstrap() -> dict:
    d = paired_rows()
    groups = list(d["by_domain"].values())
    import random
    rng = random.Random(20261225)
    n = len(TASKS)
    gaps, savings = [], []
    for _ in range(5000):
        pick = [rng.choice(groups) for _ in groups]
        ne = sum(g["exo_correct"] for g in pick)
        ns = sum(g["strong_correct"] for g in pick)
        te = sum(g["exo_tokens"] for g in pick)
        ts = sum(g["strong_tokens"] for g in pick)
        gaps.append((ns - ne) / n)
        savings.append(1.0 - te / ts)
    gaps.sort()
    savings.sort()
    ci = lambda arr, q: arr[int(q * (len(arr) - 1))]
    return {
        "attack": "D1: domain-cluster bootstrap (resample 7 domains, not 60 i.i.d. tasks)",
        "n_domains": len(groups),
        "gap_ci95": [round(ci(gaps, 0.025), 4), round(ci(gaps, 0.975), 4)],
        "saving_ci95": [round(ci(savings, 0.025), 4), round(ci(savings, 0.975), 4)],
        "P_gap_le_0.05": round(sum(1 for g in gaps if g <= 0.05) / len(gaps), 4),
        "P_saving_gt_0": round(sum(1 for s in savings if s > 0) / len(savings), 4),
        "meta_critique": (
            "With only 7 domains, cluster bootstrap estimates the sampling variance "
            "extremely coarsely; it is a stricter stress test, not a precise CI."
        ),
    }


def d2_joint_worlds() -> dict:
    grid = list(itertools.product(
        (0.0, 0.55),       # copula_rho
        (1.00, 1.35),      # strong_verbosity
        (0.15, 0.40),      # eta_base (eta_scale = 1 - eta_base)
        (0.35, 0.85),      # weakest_weight
    ))
    rows = []
    for rho, verb, eta, ww in grid:
        d = paired_rows(copula_rho=rho, strong_verbosity=verb,
                        eta_base=eta, eta_scale=1.0 - eta, weakest_weight=ww)
        rows.append({
            "copula_rho": rho, "strong_verbosity": verb,
            "eta_base": eta, "weakest_weight": ww,
            "gap": round(d["gap"], 4), "saving": round(d["saving"], 4),
            "exo_tok": round(d["exo_tok"], 1), "strong_tok": round(d["strong_tok"], 1),
            "under_budget": d["exo_tok"] < d["strong_tok"],
            "within_5pp": d["gap"] <= 0.05,
        })
    n = len(rows)
    worst_budget = min(rows, key=lambda r: r["saving"])
    worst_gap = max(rows, key=lambda r: r["gap"])
    return {
        "attack": "D2: 16 joint multi-parameter world perturbations",
        "n_worlds": n,
        "under_budget": sum(1 for r in rows if r["under_budget"]),
        "near_parity_and_under_budget": sum(1 for r in rows if r["under_budget"] and r["within_5pp"]),
        "worst_token_saving_world": worst_budget,
        "worst_accuracy_gap_world": worst_gap,
        "rows": rows,
        "meta_critique": (
            "16 corner points of a 4-dimensional hypercube are not a random sample "
            "of plausible worlds; they expose interactions but do not assign "
            "probabilities to worlds."
        ),
    }


class LinkProvider(SimulatedProvider):
    """Same margin, different psychometric link function."""

    def __init__(self, profile, link: str, **kwargs):
        super().__init__(profile, **kwargs)
        self.link = link

    def probability(self, task, boost=None) -> float:
        caps = self.profile.with_capabilities()
        if boost:
            eta = self.eta_base + self.eta_scale * task.externalizable
            for c, delta in boost.items():
                if c in caps:
                    caps[c] = max(0.0, min(1.0, caps[c] + eta * delta))
        active = [c for c in CAPABILITIES if task.requirement(c) > 0.05] or ["reasoning"]
        gaps = [float(caps.get(c, 0.0)) - task.requirement(c) for c in active]
        margin = (1.0 - self.weakest_weight) * (sum(gaps) / len(gaps)) + self.weakest_weight * min(gaps) + 0.10
        scale = self.scale_base + self.scale_diff * task.difficulty
        z = margin / scale
        if self.link == "probit":
            return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        if self.link == "clipped_linear":
            return max(0.01, min(0.99, 0.5 + 0.35 * z))
        raise ValueError(self.link)


def d3_link_functions() -> dict:
    rows = []
    for link in ("logistic", "probit", "clipped_linear"):
        cfg = ExperimentConfig(method_params={"exo": FROZEN})
        r = build_runner(cfg)
        if link != "logistic":
            r.weak = LinkProvider(cfg.weak_profile, link, seed=cfg.seed)
            r.strong = LinkProvider(cfg.strong_profile, link, seed=cfg.seed)
        exo = r.run("exo", TASKS)
        strong = r.run("direct_strong", TASKS)
        e_acc = sum(x.correct for x in exo) / len(exo)
        s_acc = sum(x.correct for x in strong) / len(strong)
        e_tok = sum(x.usage.total for x in exo) / len(exo)
        s_tok = sum(x.usage.total for x in strong) / len(strong)
        rows.append({
            "link": link,
            "exo_acc": round(e_acc, 4), "strong_acc": round(s_acc, 4),
            "gap": round(s_acc - e_acc, 4),
            "exo_tok": round(e_tok, 1), "strong_tok": round(s_tok, 1),
            "under_budget": e_tok < s_tok,
            "within_5pp": (s_acc - e_acc) <= 0.05,
        })
    return {
        "attack": "D3: replace logistic IRT link with probit and clipped-linear links",
        "rows": rows,
        "meta_critique": (
            "Link functions are varied while keeping margins and capability vectors "
            "fixed; a real model pair could violate the weakest-link aggregation "
            "itself, which this test does not cover."
        ),
    }


def main() -> None:
    out = {
        "claim": "Second-order falsification of our own audit instruments.",
        "D1_cluster_bootstrap": d1_cluster_bootstrap(),
        "D2_joint_worlds": d2_joint_worlds(),
        "D3_link_functions": d3_link_functions(),
        "meta_meta_critique": (
            "All three attacks still operate inside the mechanistic simulator. They "
            "can show that a conclusion is robust to statistical resampling, world "
            "interactions and link choice, but cannot substitute for real-model "
            "measurement."
        ),
    }
    path = ROOT / "results" / "deep_falsification.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=== D1 cluster bootstrap ===", json.dumps(out["D1_cluster_bootstrap"], indent=2))
    d2 = out["D2_joint_worlds"]
    print(f"=== D2 joint worlds: {d2['under_budget']}/{d2['n_worlds']} under budget, "
          f"{d2['near_parity_and_under_budget']}/{d2['n_worlds']} near parity ===")
    print("  worst saving:", d2["worst_token_saving_world"])
    print("  worst gap:", d2["worst_accuracy_gap_world"])
    print("=== D3 link functions ===")
    for r in out["D3_link_functions"]["rows"]:
        print(" ", r)
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
