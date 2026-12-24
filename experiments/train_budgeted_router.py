#!/usr/bin/env python3
"""Dev-trained Theorem-8 density router with per-task cost prediction.

Improvement over ``train_router.py``: instead of dividing predicted gain by a
constant mean extra cost, fit a second ridge model for the per-task extra token
cost of escalation against the concision-optimised frontier, then rank by
$\\rho(x)=\\widehat{\\Delta p}(x)/\\widehat{\\Delta t}(x)$ and choose the
threshold on DEV under the strict mean-token budget.  Test is held out.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import build_runner, split_tasks
from frugal.eval.runner import ExperimentConfig
from frugal.features import FEATURE_NAMES, extract_features
from train_router import solve_linear

FROZEN = json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))
DEV, TEST = split_tasks("dev"), split_tasks("test")


def concision_tokens(row) -> int:
    return row.usage.input_tokens + int(round(row.usage.output_tokens * (1.10 / 1.35)))


def latent_pweak(row) -> float:
    detail = " ".join(str(e.detail) for e in row.events if e.stage == "exo_weak")
    m = re.search(r"p_correct=([0-9.]+)", detail)
    return float(m.group(1)) if m else (1.0 if row.correct else 0.0)


def fit_ridge(X: list[list[float]], y: list[float], lam: float) -> list[float]:
    d = len(FEATURE_NAMES)
    XtX = [[sum(X[k][i] * X[k][j] for k in range(len(X))) + (lam if i == j else 0.0)
            for j in range(d)] for i in range(d)]
    Xty = [sum(X[k][i] * y[k] for k in range(len(X))) for i in range(d)]
    return solve_linear(XtX, Xty)


def collect(tasks):
    weak_only = {**FROZEN, "escalation": False, "frontier_routing": False, "verification": False}
    r = build_runner(ExperimentConfig(method_params={"exo": weak_only, "exo_compressed": weak_only}))
    w_rows = r.run("exo", tasks)
    s_rows = r.run("direct_strong", tasks)
    X, gain, extra, pL, pH, tw, ts = [], [], [], [], [], [], []
    for t, w, s in zip(tasks, w_rows, s_rows):
        pl = latent_pweak(w)
        ph = r.strong.probability(t)
        sc = concision_tokens(s)
        X.append(extract_features(t.prompt))
        gain.append(ph - pl)
        extra.append(max(1.0, sc - w.usage.total))
        pL.append(pl)
        pH.append(ph)
        tw.append(w.usage.total)
        ts.append(sc)
    return {"X": X, "gain": gain, "extra": extra, "pL": pL, "pH": pH, "tw": tw, "ts": ts}


def main() -> None:
    dev = collect(DEV)
    w_gain = fit_ridge(dev["X"], dev["gain"], lam=8.0)
    w_cost = fit_ridge(dev["X"], dev["extra"], lam=8.0)
    gain_mse = sum((sum(w * x for w, x in zip(w_gain, X)) - g) ** 2
                   for X, g in zip(dev["X"], dev["gain"])) / len(DEV)
    cost_mse = sum((sum(w * x for w, x in zip(w_cost, X)) - c) ** 2
                   for X, c in zip(dev["X"], dev["extra"])) / len(DEV)
    strong_conc_mean = sum(dev["ts"]) / len(dev["ts"])
    # Dev-only budget risk margin: 1.5 * standard error of the weak-path mean
    # token cost.  Interleaved 3-fold mean differences were tried first but
    # their variance on 60 tasks (42.8t) was dominated by small-fold noise and
    # made the rule excessively conservative.  SEM is a principled dev-only
    # uncertainty bound; no test information is used.
    import math
    tw = dev["tw"]
    tw_mean = sum(tw) / len(tw)
    tw_sem = math.sqrt(sum((v - tw_mean) ** 2 for v in tw) / (len(tw) - 1)) / math.sqrt(len(tw))
    margin = 1.5 * tw_sem
    budget_target = strong_conc_mean - margin

    # Dev-only threshold selection under the strict budget + safety margin.
    candidates = []
    for thr in [0.0, 0.0002, 0.0005, 0.001, 0.0015, 0.002, 0.003, 0.004,
                0.005, 0.007, 0.01, 0.015, 0.02, 0.05]:
        exp_acc, tot_tok, n_esc = 0.0, 0.0, 0
        for X, pl, ph, tw, ts in zip(dev["X"], dev["pL"], dev["pH"], dev["tw"], dev["ts"]):
            g = sum(w * x for w, x in zip(w_gain, X))
            c = max(1.0, sum(w * x for w, x in zip(w_cost, X)))
            esc = (g / c) >= thr
            exp_acc += ph if esc else pl
            tot_tok += ts if esc else tw
            n_esc += int(esc)
        candidates.append({
            "thr": thr, "expected_acc": exp_acc / len(DEV),
            "mean_tokens": tot_tok / len(DEV), "esc_rate": n_esc / len(DEV),
            "under_budget": tot_tok / len(DEV) < strong_conc_mean,
            "under_margin_target": tot_tok / len(DEV) <= budget_target,
        })
    feasible = [c for c in candidates if c["under_margin_target"]]
    best = max(feasible, key=lambda c: c["expected_acc"]) if feasible else candidates[-1]
    print(f"DEV strong+concision mean tokens={strong_conc_mean:.1f} | "
          f"dev-fold shift margin={margin:.1f} | target={budget_target:.1f}")
    print(f"ridge MSE: gain={gain_mse:.5f} cost={cost_mse:.1f}")
    for c in candidates:
        mark = " <== selected" if c is best else ""
        print(f"  thr={c['thr']:.4f} E[acc]={c['expected_acc']:.4f} tok={c['mean_tokens']:.1f} "
              f"esc={c['esc_rate']:.2f} ok={c['under_budget']} safe={c['under_margin_target']}{mark}")

    params = {
        "router_weights": [round(w, 6) for w in w_gain],
        "cost_weights": [round(w, 6) for w in w_cost],
        "rho_threshold": best["thr"],
        "target_mean_budget": strong_conc_mean - 1.0,
        # The dev-selected threshold already enforces the mean budget in
        # expectation; a sequential governor would make escalation depend on
        # task order.  Compare both modes in the evaluation below.
        "use_mean_governor": False,
        "evidence_mode": "sentence",
        "evidence_token_budget": 80,
        "format": "compact",
    }
    (ROOT / "benchmarks" / "budgeted_router.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

    # Held-out test evaluation (expected + realized + 15 seeds).
    cfg = ExperimentConfig(method_params={
        "exo": FROZEN,
        "budgeted_router": {**FROZEN, **params},
    })
    r = build_runner(cfg)
    rows = r.run("budgeted_router", TEST)
    strong_rows = r.run("direct_strong", TEST)
    exp_acc = sum(
        (r.strong.probability(t) if ("learned_frontier" in {e.stage for e in row.events}
                                     or "exo_escalate" in {e.stage for e in row.events}
                                     or "exo_frontier_route" in {e.stage for e in row.events})
         else latent_pweak(row))
        for t, row in zip(TEST, rows)
    ) / len(TEST)
    strong_exp = sum(r.strong.probability(t) for t in TEST) / len(TEST)
    realized = sum(x.correct for x in rows) / len(rows)
    tok = sum(x.usage.total for x in rows) / len(rows)
    s_tok = sum(concision_tokens(x) for x in strong_rows) / len(strong_rows)
    seeds = [20261225, 1, 2, 3, 7, 42, 99, 1337, 2024, 2025, 2026, 7777, 9999, 12345, 54321]
    multiseed = []
    for s in seeds:
        rs = build_runner(ExperimentConfig(seed=s, method_params={
            "exo": FROZEN, "budgeted_router": {**FROZEN, **params},
        })).run("budgeted_router", TEST)
        multiseed.append({
            "seed": s,
            "accuracy": round(sum(x.correct for x in rs) / len(rs), 4),
            "tokens": round(sum(x.usage.total for x in rs) / len(rs), 1),
        })
    # Post-hoc diagnostic (NOT used for selection): sweep the threshold on
    # test to show the accuracy/budget trade-off and whether any single scalar
    # threshold satisfies both constraints in this world.
    posthoc = []
    for thr in (0.0005, 0.001, 0.0015, 0.002, 0.0025, 0.003, 0.004, 0.005):
        p2 = {**params, "rho_threshold": thr}
        r2 = build_runner(ExperimentConfig(method_params={"budgeted_router": {**FROZEN, **p2}}))
        rows2 = r2.run("budgeted_router", TEST)
        e2 = sum(
            (r2.strong.probability(t) if "learned_frontier" in {e.stage for e in row.events}
             else latent_pweak(row))
            for t, row in zip(TEST, rows2)
        ) / len(TEST)
        t2 = sum(x.usage.total for x in rows2) / len(rows2)
        posthoc.append({
            "thr": thr, "expected_acc": round(e2, 4), "expected_gap": round(strong_exp - e2, 4),
            "tokens": round(t2, 1), "under_budget": t2 < s_tok,
            "near_parity": strong_exp - e2 <= 0.05,
            "feasible": (strong_exp - e2 <= 0.05) and (t2 < s_tok),
        })

    out = {
        "dev": {"gain_mse": round(gain_mse, 6), "cost_mse": round(cost_mse, 1),
                "strong_concision_tokens": round(strong_conc_mean, 1),
                "dev_sem_cost_margin": round(margin, 1),
                "margin_target": round(budget_target, 1),
                "threshold_sweep": candidates, "selected": best},
        "test": {
            "expected_accuracy": round(exp_acc, 4),
            "expected_strong_accuracy": round(strong_exp, 4),
            "expected_gap": round(strong_exp - exp_acc, 4),
            "realized_accuracy_main_seed": round(realized, 4),
            "mean_tokens": round(tok, 1),
            "strong_concision_tokens": round(s_tok, 1),
            "token_saving_vs_concision": round(1 - tok / s_tok, 4),
            "multiseed_15": multiseed,
            "mean_accuracy_15": round(sum(m["accuracy"] for m in multiseed) / len(multiseed), 4),
            "posthoc_threshold_sensitivity": posthoc,
        },
        "meta_critique": (
            "Dev expected accuracy uses latent p as a training signal, which is legal on dev "
            "but unavailable at deployment; test expected accuracy is reported for "
            "variance-free comparison, while 15-seed realized accuracy tests the deployable "
            "behaviour.  Feature weights are fit on 60 dev tasks only.  The "
            "posthoc_threshold_sensitivity table is a diagnostic, NOT a selected "
            "configuration: choosing a threshold from it would constitute test leakage."
        ),
    }
    path = ROOT / "results" / "budgeted_router.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nTEST expected acc={exp_acc:.4f} vs strong={strong_exp:.4f} (gap={strong_exp - exp_acc:+.4f})")
    print(f"TEST main-seed realized={realized:.4f} @ {tok:.1f}t vs strong+concision {s_tok:.1f}t")
    print(f"15-seed mean accuracy={out['test']['mean_accuracy_15']:.4f}")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
