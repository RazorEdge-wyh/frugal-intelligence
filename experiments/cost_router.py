"""Dev-tuned cost-aware adaptive router: test and OOD validation.

Tunes only the escalation thresholds on DEV (60 tasks), freezes them, then
evaluates on TEST (60 tasks, 15 seeds) and on the independent OOD generator
(100 tasks, 15 seeds).  Reports both cost-dominance feasibility and the
observed escalation rung rates (student / judge / frontier fallback).
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import build_runner, split_tasks
from frugal.distillation import DistillateBank, VerifierBank
from frugal.eval.runner import ExperimentConfig, ExperimentRunner
from frugal.types import Price
from ood_generalization import generate

DEV, TEST = split_tasks("dev"), split_tasks("test")
EPS = 0.05
BASE_PARAMS = {
    "n_samples": 4, "cert_min_agree": 2, "use_type_cert": True,
    "grounding_top_sentences": 1, "judge_compute_alpha": 0.25,
}


def build_cfg(seed: int, params: dict, bank: DistillateBank, vb: VerifierBank,
              *, corpus=None, skills=None) -> ExperimentConfig:
    cfg = ExperimentConfig(
        seed=seed, distillate_bank=bank, verifier_bank=vb, distill_n_uses=60,
        method_params={
            "cost_router": {**BASE_PARAMS, **params},
            "cert_first_distill": {
                **BASE_PARAMS, "cert_fallback": "judge",
            },
            "distilled_verifier_distill": {"n_samples": 4, "judge_compute_alpha": 0.25},
            "hybrid_distill": {
                "n_samples": 6, "teacher_input_tokens": 140, "teacher_output_tokens": 24,
                "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
                "teacher_fallback": True,
            },
        },
    )
    return cfg


def evaluate(cfg: ExperimentConfig, tasks: list, *, corpus=None, skills=None,
             names: list[str] | None = None) -> dict:
    from frugal.eval.runner import load_skills
    if corpus is None:
        runner = build_runner(cfg)
    else:
        runner = ExperimentRunner(corpus=corpus,
                                  skills=skills or load_skills(ROOT / "benchmarks" / "skills.json"),
                                  config=cfg)
    names = names or ["direct_strong", "cost_router", "cert_first_distill",
                      "distilled_verifier_distill", "hybrid_distill"]
    rows = runner.run_all(names, tasks)
    base = sum(x.meta["cost_usd_allin"] for x in rows["direct_strong"]) / len(tasks)
    strong_acc = sum(x.correct for x in rows["direct_strong"]) / len(tasks)
    out = {}
    for name in names:
        rs = rows[name]
        acc = sum(x.correct for x in rs) / len(tasks)
        ratio = sum(x.meta["cost_usd_allin"] for x in rs) / len(tasks) / base
        assert all(x.usage.total == x.meta["breakdown"]["strict_tokens"] for x in rs)
        stages = {}
        for stage in ("student_verify", "teacher_verify", "teacher_fallback"):
            stages[stage] = round(sum(1 for x in rs
                                      if any(e.stage == stage for e in x.events)) / len(tasks), 4)
        out[name] = {"accuracy": round(acc, 4), "cost_ratio": round(ratio, 4),
                     "feasible": acc >= strong_acc - EPS and ratio < 1.0,
                     "escalation_rates": stages}
    return out


def tune_on_dev(seed: int = 20261225) -> tuple[dict, list[dict]]:
    r0 = build_runner(ExperimentConfig(seed=seed))
    bank = DistillateBank.build([t.prompt for t in DEV], r0.strong, build_mode="per_card")
    vb = VerifierBank.build([t.prompt for t in DEV], r0.strong,
                            pairs_per_prompt=2, student_reliability=0.987)
    grid = list(itertools.product(
        (0.65, 0.80, 0.95, 1.01),   # conf_thr (1.01 disables rung 3)
        (2, 3),                     # agree_min
        (True, False),              # use_student
        (True, False),              # use_judge
        (True, False),              # allow_frontier
    ))
    trials = []
    for conf, agree, stu, judge, front in grid:
        p = {"confidence_threshold": conf, "agree_min": agree,
             "use_student": stu, "use_judge": judge, "allow_frontier": front}
        r = evaluate(build_cfg(seed, p, bank, vb), DEV)["cost_router"]
        score = r["accuracy"] if r["cost_ratio"] <= 0.50 else r["accuracy"] - 2.0 * (
            r["cost_ratio"] - 0.50)
        trials.append({"params": p, "accuracy": r["accuracy"],
                       "cost_ratio": r["cost_ratio"], "feasible": r["feasible"],
                       "score": round(score, 4)})
    best = max(trials, key=lambda t: t["score"])
    return best["params"], trials


def main() -> None:
    best_params, trials = tune_on_dev()
    print("DEV-tuned cost_router params:", best_params)
    visible = [t for t in trials if t["feasible"]]
    print(f"DEV feasible configs: {len(visible)}/{len(trials)}; "
          f"best acc={best['accuracy'] if (best := max(visible, key=lambda x: x['accuracy'], default={})) else 0}")
    ood_docs, ood_tasks = generate()
    agg = {}
    for label, tasks, corpus in (("test", TEST, None), ("ood", ood_tasks, ood_docs)):
        rows = []
        for i in range(15):
            seed = 20261225 + i
            r0 = build_runner(ExperimentConfig(seed=seed))
            dev_tasks = tasks if label == "test" else DEV
            bank = DistillateBank.build([t.prompt for t in dev_tasks], r0.strong,
                                        build_mode="per_card")
            vb = VerifierBank.build([t.prompt for t in dev_tasks], r0.strong,
                                    pairs_per_prompt=2, student_reliability=0.987)
            rows.append(evaluate(build_cfg(seed, best_params, bank, vb), tasks,
                                 corpus=corpus))
        agg[label] = {}
        for name in rows[0]:
            agg[label][name] = {
                "mean_accuracy": round(sum(r[name]["accuracy"] for r in rows) / 15, 4),
                "mean_cost_ratio": round(sum(r[name]["cost_ratio"] for r in rows) / 15, 4),
                "feasible_seeds": sum(1 for r in rows if r[name]["feasible"]),
                "escalation_rates": {k: round(sum(r[name]["escalation_rates"][k]
                                                  for r in rows) / 15, 4)
                                     for k in rows[0][name]["escalation_rates"]},
            }
            v = agg[label][name]
            print(f"  {label:4} {name:26} acc={v['mean_accuracy']:.4f} "
                  f"cost×={v['mean_cost_ratio']:.3f} ok={v['feasible_seeds']}/15 "
                  f"esc={v['escalation_rates']}")
    out = {
        "claim": "Dev-tuned cost-aware adaptive router (Theorem 13 cascade)",
        "dev_tuned_params": best_params,
        "dev_trials": trials,
        "test_15seed": agg["test"],
        "ood_15seed": agg["ood"],
        "meta_critique": (
            "Thresholds are tuned on 60 DEV tasks with the same mechanistic "
            "provider and frozen before TEST/OOD evaluation. OOD uses teacher "
            "artefacts built on DEV prompts, so it also tests artefact transfer. "
            "The provider's solve probability remains latent-difficulty driven, "
            "so results validate routing logic, not real-LLM semantic transfer."
        ),
    }
    path = ROOT / "results" / "cost_router.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
