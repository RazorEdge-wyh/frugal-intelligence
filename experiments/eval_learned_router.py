#!/usr/bin/env python3
"""Dev-tune and test-evaluate the learned capability router."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import build_runner, split_tasks
from frugal.eval.runner import ExperimentConfig

router = json.loads((ROOT / "benchmarks" / "router_weights.json").read_text(encoding="utf-8"))
frozen = json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))
common_params = {
    "router_weights": router["weights"],
    "mean_extra_cost": router["dev_mean_extra_cost"],
    "target_mean_budget": frozen["target_mean_budget"],
    "bundle_budget": frozen["bundle_budget"],
    "top_k": frozen["top_k"],
    "verification": False,
}


def evaluate(method: str, params: dict, tasks) -> dict:
    cfg = ExperimentConfig(method_params={"exo": frozen, method: params})
    r = build_runner(cfg)
    rows = r.run(method, tasks)
    strong = r.run("direct_strong", tasks)
    acc = sum(x.correct for x in rows) / len(rows)
    tok = sum(x.usage.total for x in rows) / len(rows)
    s_acc = sum(x.correct for x in strong) / len(strong)
    s_tok = sum(x.usage.total for x in strong) / len(strong)
    return {
        "accuracy": round(acc, 4), "tokens": round(tok, 2),
        "gap": round(s_acc - acc, 4), "saving": round(1 - tok / s_tok, 4),
        "frontier_calls": round(sum(x.meta.get("strong_called", False) for x in rows) / len(rows), 4),
    }


def main() -> None:
    dev, test = split_tasks("dev"), split_tasks("test")
    best = None
    sweep = []
    for thr in [0.0, 0.0005, 0.001, 0.0015, 0.002, 0.003, 0.005, 0.008, 0.02]:
        d = evaluate("learned_router", {**common_params, "rho_threshold": thr}, dev)
        sweep.append({"rho_threshold": thr, **d})
        # Dev rule: highest accuracy among under-budget configs (tie-break: fewer tokens).
        if d["saving"] > 0:
            if best is None or (d["accuracy"], -d["tokens"]) > (best["accuracy"], -best["tokens"]):
                best = {"rho_threshold": thr, **d}
    chosen = best or sweep[0]
    test_res = evaluate("learned_router", {**common_params, "rho_threshold": chosen["rho_threshold"]}, test)
    exo_res = evaluate("exo", frozen, test)
    # Multi-seed robustness check of the learned router vs EXO.
    seeds = [20261225, 1, 42, 1337, 9999]
    multiseed = []
    for seed in seeds:
        p = {**common_params, "rho_threshold": chosen["rho_threshold"]}
        cfg = ExperimentConfig(seed=seed, method_params={"exo": frozen, "learned_router": p})
        r = build_runner(cfg)
        st, ex, le = r.run("direct_strong", test), r.run("exo", test), r.run("learned_router", test)
        sa = sum(x.correct for x in st) / len(st)
        multiseed.append({
            "seed": seed,
            "strong_acc": round(sa, 4),
            "exo_acc": round(sum(x.correct for x in ex) / len(ex), 4),
            "learned_acc": round(sum(x.correct for x in le) / len(le), 4),
            "learned_gap": round(sa - sum(x.correct for x in le) / len(le), 4),
            "learned_tokens": round(sum(x.usage.total for x in le) / len(le), 2),
        })
    out = {
        "dev_sweep": sweep,
        "dev_selected": chosen,
        "test": {"learned_router": test_res, "exo": exo_res},
        "multiseed": multiseed,
        "note": "Router trained and threshold-selected on dev only; test evaluated once.",
    }
    (ROOT / "results" / "learned_router.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Dev sweep (rho threshold):")
    for r in sweep:
        print(f"  thr={r['rho_threshold']:.4f} acc={r['accuracy']:.3f} gap={r['gap']:+.3f} "
              f"tok={r['tokens']:6.1f} saving={r['saving']:+.1%} esc={r['frontier_calls']:.2f}")
    print(f"\nSelected on dev: thr={chosen['rho_threshold']}")
    print("Held-out test:")
    for k, v in out["test"].items():
        print(f"  {k:15s} acc={v['accuracy']:.3f} tok={v['tokens']:.1f} "
              f"gap={v['gap']:+.3f} saving={v['saving']:+.1%} esc={v['frontier_calls']:.2f}")
    print("\nMulti-seed comparison (learned vs EXO):")
    for r in multiseed:
        print(f"  seed={r['seed']:8d} strong={r['strong_acc']:.3f} exo={r['exo_acc']:.3f} "
              f"learned={r['learned_acc']:.3f} gap={r['learned_gap']:+.3f} tok={r['learned_tokens']:.1f}")


if __name__ == "__main__":
    main()
