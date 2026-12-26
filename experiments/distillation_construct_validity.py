"""Construct-validity attacks on external distillation.

Three mechanisms are audited that the main distillation experiment took on
faith:

  V1  Attribution: does the offline teacher bank actually contribute anything
      beyond re-injecting the same EXO capability boosts?
  V2  Build cost: is charging 60 teacher demonstrations for 4 generic cards
      defensible, and how does per-card induction change the amortisation?
  V3  Judge realism: does a short judge that degrades on hard items, or that
      must read long candidate traces, still preserve cost dominance?
  V4  Theorem-9 floor: verify numerically that as r -> 0 the all-in cost ratio
      approaches (T_J + B/N)/T_H, i.e. teacher cost cannot be diluted by cheap
      weak tokens.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import build_runner, split_tasks
from frugal.distillation import DistillateBank
from frugal.eval.runner import ExperimentConfig
from frugal.types import Price as TaskPrice

DEV = split_tasks("dev")
TEST = split_tasks("test")
FROZEN = json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))
TEACHER_IN, TEACHER_OUT = 140, 24
N_USES = 60
EPS = 0.05


def bank(build_mode: str = "per_prompt", seed: int = 20261225) -> DistillateBank:
    r = build_runner(ExperimentConfig(seed=seed))
    return DistillateBank.build([t.prompt for t in DEV], r.strong, build_mode=build_mode)


def evaluate(
    b: DistillateBank,
    params: dict,
    *,
    weak_price_ratio: float | None = None,
    seed: int = 20261225,
    methods: list[str] | None = None,
) -> dict:
    cfg = ExperimentConfig(
        seed=seed, distillate_bank=b, distill_n_uses=N_USES, method_params=params,
    )
    if weak_price_ratio is not None:
        sp = cfg.strong_profile.price
        cfg.weak_profile.price = TaskPrice(
            input_per_m=sp.input_per_m * weak_price_ratio,
            output_per_m=sp.output_per_m * weak_price_ratio,
            cached_input_per_m=sp.cached_input_per_m * weak_price_ratio,
        )
    rows = build_runner(cfg).run_all(methods or ["direct_strong", "offline_distill"], TEST)
    strong = rows["direct_strong"]
    s_acc = sum(x.correct for x in strong) / len(strong)
    s_tok = sum(x.usage.total for x in strong) / len(strong)
    s_cost = sum(x.meta["cost_usd"] for x in strong) / len(strong)
    out = {"strong_accuracy": round(s_acc, 4), "strong_tokens": round(s_tok, 1),
           "strong_cost": s_cost, "methods": {}}
    for name, rs in rows.items():
        acc = sum(x.correct for x in rs) / len(rs)
        tok = sum(x.usage.total for x in rs) / len(rs)
        cost = sum(x.meta["cost_usd_allin"] for x in rs) / len(rs)
        out["methods"][name] = {
            "accuracy": round(acc, 4), "mean_tokens": round(tok, 1),
            "cost_ratio_vs_strong": round(cost / s_cost, 4),
            "token_ratio_vs_strong": round(tok / s_tok, 4),
            "cost_feasible": acc >= s_acc - EPS and cost < s_cost,
        }
    return out


def judge_params(**kw) -> dict:
    base = {
        "n_samples": 6, "teacher_input_tokens": TEACHER_IN,
        "teacher_output_tokens": TEACHER_OUT,
        "judge_mode": "blind_short", "judge_capability": 1.0,
        "judge_difficulty_decay": 0.0,
    }
    base.update(kw)
    return {
        "exo": dict(FROZEN), "offline_distill": {},
        "online_teacher_verify": dict(base),
        "hybrid_distill": {**base, "teacher_fallback": True},
    }


def main() -> None:
    bp = bank("per_prompt")
    bc = bank("per_card")

    # V1: attribution of the offline bank
    v1 = {}
    for quality in (1.0, 0.5, 0.0):
        for bundle in (True, False):
            res = evaluate(bp, {"offline_distill": {
                "distill_quality": quality, "use_exo_bundle": bundle,
            }})
            v1[f"q={quality}_bundle={bundle}"] = res["methods"]["offline_distill"]
            h = res["methods"]["offline_distill"]
            print(f"V1 quality={quality:.1f} bundle={bundle!s:5} "
                  f"acc={h['accuracy']:.3f} cost×={h['cost_ratio_vs_strong']:.3f}")
    # without any bank at all
    no_bank = evaluate(None, {"offline_distill": {"use_exo_bundle": True}})
    v1["no_bank_bundle=True"] = no_bank["methods"]["offline_distill"]
    print(f"V1 no_bank                acc={v1['no_bank_bundle=True']['accuracy']:.3f} "
          f"cost×={v1['no_bank_bundle=True']['cost_ratio_vs_strong']:.3f}")

    # V2: build cost semantics
    v2 = {
        "per_prompt": {
            "build_cost_usd": bp.build_cost_usd, "build_tokens": bp.build_tokens,
            "amortized_over_60": bp.amortized_usd(N_USES),
            "evaluation": evaluate(bp, judge_params(), methods=[
                "direct_strong", "offline_distill", "hybrid_distill"]),
        },
        "per_card": {
            "build_cost_usd": bc.build_cost_usd, "build_tokens": bc.build_tokens,
            "amortized_over_60": bc.amortized_usd(N_USES),
            "evaluation": evaluate(bc, judge_params(), methods=[
                "direct_strong", "offline_distill", "hybrid_distill"]),
        },
    }
    for k, v in v2.items():
        h = v["evaluation"]["methods"]["hybrid_distill"]
        print(f"V2 {k:10} build=${v['build_cost_usd']:.6f} tok={v['build_tokens']} "
              f"hybrid acc={h['accuracy']:.3f} cost×={h['cost_ratio_vs_strong']:.3f}")

    # V3: short judge difficulty decay + longer input
    v3 = {"difficulty_decay": {}, "teacher_input_tokens": {}}
    for decay in (0.0, 0.3, 0.6, 1.0):
        r = evaluate(bc, judge_params(judge_difficulty_decay=decay),
                     methods=["direct_strong", "hybrid_distill"])
        h = r["methods"]["hybrid_distill"]
        v3["difficulty_decay"][str(decay)] = h
        print(f"V3 decay={decay:.1f} acc={h['accuracy']:.3f} "
              f"cost×={h['cost_ratio_vs_strong']:.3f} ok={h['cost_feasible']}")
    for t_in in (140, 280, 560, 1120):
        r = evaluate(bc, judge_params(teacher_input_tokens=t_in),
                     methods=["direct_strong", "hybrid_distill"])
        h = r["methods"]["hybrid_distill"]
        v3["teacher_input_tokens"][str(t_in)] = h
        print(f"V3 t_in={t_in:4d} acc={h['accuracy']:.3f} "
              f"cost×={h['cost_ratio_vs_strong']:.3f} ok={h['cost_feasible']}")

    # V4: Theorem-9 floor as r -> 0
    v4 = {}
    for r_price in (0.03, 0.01, 0.001, 0.0001):
        res = evaluate(bc, judge_params(), weak_price_ratio=r_price,
                       methods=["direct_strong", "offline_distill", "hybrid_distill"])
        h = res["methods"]["hybrid_distill"]
        v4[str(r_price)] = h
        print(f"V4 r={r_price:.4f} acc={h['accuracy']:.3f} "
              f"cost×={h['cost_ratio_vs_strong']:.4f} tok×={h['token_ratio_vs_strong']:.2f}")
    s_tok = v2["per_card"]["evaluation"]["strong_tokens"]
    h_tok = v4["0.0001"]["mean_tokens"]
    t_j = TEACHER_IN + TEACHER_OUT
    theoretical_floor = (t_j + bc.amortized_usd(N_USES) / v2["per_card"]["evaluation"]["strong_cost"] * s_tok) / s_tok
    v4["theorem9_floor_prediction"] = {
        "T_J": t_j, "T_H": s_tok, "T_L": h_tok,
        "predicted_floor_cost_ratio": round(theoretical_floor, 4),
        "observed_at_r_1e4": v4["0.0001"]["cost_ratio_vs_strong"],
    }

    out = {
        "claim": "Construct-validity audit of external distillation mechanisms.",
        "V1_bank_attribution": v1,
        "V2_build_cost_semantics": v2,
        "V3_judge_realism": v3,
        "V4_theorem9_floor": v4,
        "meta_critique": (
            "CARD_SPECS targets are hand-authored world-model parameters; "
            "DistillateBank.build charges teacher calls but the stored cards "
            "are fixed templates, not learned from teacher outputs.  V1 tests "
            "whether the cards add anything beyond the EXO bundle; V2 exposes "
            "the arbitrary per-prompt vs per-card build accounting.  The "
            "honest interpretation is that this repository models the *cost "
            "structure* of distillation, not a trained teacher-to-student "
            "distillation pipeline."
        ),
    }
    path = ROOT / "results" / "distillation_construct_validity.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
