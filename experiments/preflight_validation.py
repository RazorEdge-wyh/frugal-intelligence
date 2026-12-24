#!/usr/bin/env python3
"""Meta-audit: does our own pre-flight feasibility test actually predict failure?

``docs/WORLD_MODEL_STRESS.md`` proposes three pre-flight measurements on dev:
  (1) verbosity/scaffold headroom  T_L + T_scaffold < T_H,
  (2) weak/strong error correlation rho,
  (3) task externalisability.

They were asserted, never tested.  Here each of the 21 worlds is measured on
DEV only, and the resulting prediction is scored against the TEST outcome from
``results/world_model_stress.json``.  This is a falsification test of our own
diagnostic instrument.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import build_runner, split_tasks
from frugal.eval.runner import ExperimentConfig
from frugal.methods.exo import triage
from frugal.providers.base import ModelProfile
from frugal.providers.simulated import SimulatedProvider

DEV = split_tasks("dev")
FROZEN = json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))
STRESS = json.loads((ROOT / "results" / "world_model_stress.json").read_text(encoding="utf-8"))


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0


def world_kwargs(label: str) -> dict:
    if label == "baseline":
        return {}
    for rho in (0.0, 0.25, 0.80, 0.95):
        if label == f"copula_rho={rho}":
            return {"copula_rho": rho}
    for eta in (0.15, 0.25, 0.85, 1.0):
        if label == f"eta_base={eta}":
            return {"eta_base": eta, "eta_scale": 1.0 - eta}
    for ww in (0.0, 0.15, 0.60, 0.85):
        if label == f"weakest_weight={ww}":
            return {"weakest_weight": ww}
    for v in (1.00, 1.15, 1.55, 1.80):
        if label == f"strong_verbosity={v}":
            return {"strong_verbosity": v}
    for sd in (0.10, 0.16, 0.30, 0.40):
        if label == f"scale_diff={sd}":
            return {"scale_diff": sd}
    raise ValueError(label)


def preflight(label: str) -> dict:
    kw = dict(world_kwargs(label))
    strong_verbosity = kw.pop("strong_verbosity", None)
    cfg = ExperimentConfig(method_params={"exo": FROZEN})
    runner = build_runner(cfg)
    wprof, sprof = cfg.weak_profile, cfg.strong_profile
    if strong_verbosity is not None:
        sprof = ModelProfile(
            model_id=sprof.model_id, capabilities=sprof.capabilities,
            price=sprof.price, input_tokens_base=sprof.input_tokens_base,
            output_tokens_base=sprof.output_tokens_base,
            verbosity=strong_verbosity, confidence_noise=sprof.confidence_noise,
        )
    runner.weak = SimulatedProvider(wprof, seed=cfg.seed, **kw)
    runner.strong = SimulatedProvider(sprof, seed=cfg.seed, **kw)
    weak = runner.run("direct_weak", DEV)
    strong = runner.run("direct_strong", DEV)
    exo = runner.run("exo", DEV)

    tw = sum(x.usage.total for x in weak) / len(weak)
    ts = sum(x.usage.total for x in strong) / len(strong)
    te = sum(x.usage.total for x in exo) / len(exo)
    v_ratio = ts / tw
    scaffold_ratio = (te - tw) / tw
    rho = pearson([float(x.correct) for x in weak], [float(x.correct) for x in strong])
    # Public-only proxy for externalisability (available before any API call).
    cue_rate = sum(
        1 for t in DEV if max(triage(t.prompt).values()) >= 0.5
    ) / len(DEV)
    latent_ext = sum(t.externalizable for t in DEV) / len(DEV)
    return {
        "world": label,
        "verbosity_ratio_dev": round(v_ratio, 4),
        "scaffold_ratio_dev": round(scaffold_ratio, 4),
        "headroom_required": round(v_ratio - 1.0, 4),
        "headroom_ok": scaffold_ratio < v_ratio - 1.0,
        "error_corr_rho_dev": round(rho, 4),
        "external_cue_rate_public": round(cue_rate, 4),
        "latent_externalizable_mean_diagnostic": round(latent_ext, 4),
        "dev_exo_tokens": round(te, 1),
        "dev_strong_tokens": round(ts, 1),
    }


def confusion(preds: list[bool], actuals: list[bool]) -> dict:
    tp = sum(1 for p, a in zip(preds, actuals) if p and a)
    fp = sum(1 for p, a in zip(preds, actuals) if p and not a)
    tn = sum(1 for p, a in zip(preds, actuals) if not p and not a)
    fn = sum(1 for p, a in zip(preds, actuals) if not p and a)
    n = len(preds)
    return {
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "accuracy": round((tp + tn) / n, 4),
        "precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "recall": round(tp / (tp + fn), 4) if tp + fn else None,
    }


def main() -> None:
    outcomes = {r["world"]: r for r in STRESS["rows"]}
    rows = []
    for label in outcomes:
        p = preflight(label)
        o = outcomes[label]
        p["actual_under_budget"] = o["under_budget"]
        p["actual_near_parity"] = o["within_5pp"]
        p["actual_success"] = o["under_budget"] and o["within_5pp"]
        rows.append(p)
        print(
            f"{label:25s} headroom={str(p['headroom_ok']):5s} rho={p['error_corr_rho_dev']:+.3f} "
            f"| actual budget={str(o['under_budget']):5s} parity={str(o['within_5pp']):5s}"
        )

    rc = confusion([r["headroom_ok"] for r in rows], [r["actual_under_budget"] for r in rows])
    rp = confusion([r["error_corr_rho_dev"] >= 0.25 for r in rows],
                   [r["actual_near_parity"] for r in rows])
    r_comb = confusion(
        [r["headroom_ok"] and r["error_corr_rho_dev"] >= 0.25 for r in rows],
        [r["actual_success"] for r in rows],
    )
    threshold_sweep = []
    for thr in (0.0, 0.15, 0.25, 0.35, 0.50):
        c = confusion([r["headroom_ok"] and r["error_corr_rho_dev"] >= thr for r in rows],
                      [r["actual_success"] for r in rows])
        threshold_sweep.append({"rho_threshold": thr, **c})

    failures = [
        {"world": r["world"], "headroom_ok": r["headroom_ok"], "rho": r["error_corr_rho_dev"],
         "actual_success": r["actual_success"], "actual_under_budget": r["actual_under_budget"]}
        for r in rows
        if (r["headroom_ok"] and r["error_corr_rho_dev"] >= 0.25) != r["actual_success"]
    ]
    out = {
        "claim": "The three pre-flight checks from WORLD_MODEL_STRESS.md are evaluated as predictors, not assumed.",
        "n_worlds": len(rows),
        "rule_headroom_to_budget": rc,
        "rule_rho_to_parity": rp,
        "rule_combined_to_success": r_comb,
        "rho_threshold_sweep": threshold_sweep,
        "misclassified_worlds": failures,
        "rows": rows,
        "meta_critique": (
            "Pre-flight measurements are taken on dev while outcomes are on test; "
            "a dev/test composition shift can break even a correct population-level "
            "condition.  Externalisability is reported as a public cue proxy plus a "
            "latent diagnostic, because real deployments cannot observe latent "
            "externalizable scores."
        ),
    }
    path = ROOT / "results" / "preflight_validation.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nheadroom -> budget:", rc)
    print("rho>=0.25 -> parity:", rp)
    print("combined -> success:", r_comb)
    print("misclassified:", [f["world"] for f in failures])
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
