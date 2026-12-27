"""White-box audit of the frontier judge and distilled student verifier.

The certificate audit (`whitebox_certificate_attack.json`) showed that
extractive grounding can be satisfied by any corpus entity.  This script asks
the next question: when the weak model's wrong answer is the *most certificate-
friendly* corpus entity, does an honest gold-free `blind_coupled` judge (or a
cheap student verifier distilled from its labels) still reject it?

Measures both per-verdict sensitivity/specificity and end-to-end 15-seed
cost-dominated feasibility under the existential attacker.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from adversarial_certificate_attack import POOL
from common import build_runner, split_tasks
from frugal.accounting import TokenLedger
from frugal.distillation import DistillateBank, VerifierBank
from frugal.eval.runner import ExperimentConfig, normalize_answer
from frugal.providers.simulated import SimulatedProvider
from whitebox_endtoend import build_attacker_map

DEV, TEST = split_tasks("dev"), split_tasks("test")
EPS = 0.05


def verdict_audit(injected: dict[str, str]) -> dict:
    cfg = ExperimentConfig()
    judge = SimulatedProvider(cfg.strong_profile, seed=cfg.seed)
    student = SimulatedProvider(cfg.weak_profile, seed=cfg.seed,
                                verifier_teacher_profile=cfg.strong_profile)
    out = {}
    for mode in ("blind_coupled", "blind_coupled_guess", "blind_compare"):
        for alpha in (0.25, 0.50):
            sens = fa_clean = fa_whitebox = n = 0
            for t in TEST:
                led = TokenLedger(price=judge.price)
                meta = {"teacher": True, "judge_mode": mode,
                        "teacher_input_tokens": 140, "teacher_output_tokens": 24,
                        "judge_compute_alpha": alpha, "judge_capability": 1.0,
                        "judge_distractor_pool": POOL}
                ok, _ = judge.verify(t.answer, t, led, meta=meta)
                sens += int(ok)
                clean = SimulatedProvider(cfg.strong_profile, seed=cfg.seed)._distractor(
                    t, SimulatedProvider(cfg.strong_profile, seed=cfg.seed)._rng(f"c:{t.id}"), 0)
                ok_c, _ = judge.verify(clean, t, led, meta=meta)
                fa_clean += int(ok_c)
                if t.id in injected:
                    ok_w, _ = judge.verify(injected[t.id], t, led, meta=meta)
                    fa_whitebox += int(ok_w)
                    n += 1
            out[f"{mode}_alpha{alpha}"] = {
                "sensitivity_on_gold": round(sens / len(TEST), 4),
                "false_accept_clean": round(fa_clean / len(TEST), 4),
                "false_accept_whitebox": round(fa_whitebox / max(1, n), 4),
                "n_whitebox": n,
            }
    # Student verifier (cheap tier, offline teacher labels).
    sens = fa_clean = fa_wb = n = 0
    for t in TEST:
        led = TokenLedger(price=student.price)
        meta = {"student_verifier": True, "judge_mode": "blind_coupled",
                "teacher_input_tokens": 60, "teacher_output_tokens": 8,
                "judge_compute_alpha": 0.25, "judge_capability": 1.0}
        ok, _ = student.verify(t.answer, t, led, meta=meta)
        sens += int(ok)
        clean = SimulatedProvider(cfg.weak_profile, seed=cfg.seed)._distractor(
            t, SimulatedProvider(cfg.weak_profile, seed=cfg.seed)._rng(f"c:{t.id}"), 0)
        ok_c, _ = student.verify(clean, t, led, meta=meta)
        fa_clean += int(ok_c)
        if t.id in injected:
            ok_w, _ = student.verify(injected[t.id], t, led, meta=meta)
            fa_wb += int(ok_w)
            n += 1
    out["student_verifier_alpha0.25"] = {
        "sensitivity_on_gold": round(sens / len(TEST), 4),
        "false_accept_clean": round(fa_clean / len(TEST), 4),
        "false_accept_whitebox": round(fa_wb / max(1, n), 4),
        "n_whitebox": n,
    }
    return out


def end_to_end(seed: int, bank: DistillateBank, vb: VerifierBank,
               injected: dict[str, str]) -> dict:
    cfg = ExperimentConfig(
        seed=seed, distillate_bank=bank, verifier_bank=vb, distill_n_uses=60,
        adversarial_distractor=True, adversarial_by_task=injected,
        method_params={
            "hybrid_distill": {
                "n_samples": 6, "teacher_input_tokens": 140, "teacher_output_tokens": 24,
                "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
                "teacher_fallback": True,
            },
            "cert_first_distill": {
                "n_samples": 4, "cert_min_agree": 2, "use_type_cert": True,
                "grounding_top_sentences": 1, "cert_fallback": "judge",
                "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
            },
            "distilled_verifier_distill": {
                "n_samples": 4, "judge_compute_alpha": 0.25,
            },
        },
    )
    names = ["direct_strong", "hybrid_distill", "cert_first_distill",
             "distilled_verifier_distill"]
    rows = build_runner(cfg).run_all(names, TEST)
    base = sum(x.meta["cost_usd_allin"] for x in rows["direct_strong"]) / len(TEST)
    out = {}
    for name, rs in rows.items():
        acc = sum(x.correct for x in rs) / len(rs)
        ratio = sum(x.meta["cost_usd_allin"] for x in rs) / len(TEST) / base
        assert all(x.usage.total == x.meta["breakdown"]["strict_tokens"] for x in rs)
        out[name] = {"accuracy": round(acc, 4), "cost_ratio": round(ratio, 4)}
        s = out["direct_strong"]
        out[name]["cost_feasible"] = acc >= s["accuracy"] - EPS and ratio < 1.0
    return out


def main() -> None:
    injected = build_attacker_map()
    verdicts = verdict_audit(injected)
    print("Verdict-level audit under existential wrong answers:")
    for k, v in verdicts.items():
        print(f"  {k:28} sens={v['sensitivity_on_gold']:.3f} "
              f"fa_clean={v['false_accept_clean']:.3f} fa_whitebox={v['false_accept_whitebox']:.3f}")
    summary = {}
    for i in range(15):
        seed = 20261225 + i
        r0 = build_runner(ExperimentConfig(seed=seed))
        bank = DistillateBank.build([t.prompt for t in DEV], r0.strong, build_mode="per_card")
        vb = VerifierBank.build([t.prompt for t in DEV], r0.strong,
                                pairs_per_prompt=2, student_reliability=0.987)
        r = end_to_end(seed, bank, vb, injected)
        for k, v in r.items():
            summary.setdefault(k, []).append(v)
    agg = {}
    for k, rows in summary.items():
        agg[k] = {
            "mean_accuracy": round(sum(r["accuracy"] for r in rows) / 15, 4),
            "mean_cost_ratio": round(sum(r["cost_ratio"] for r in rows) / 15, 4),
            "feasible_seeds": sum(1 for r in rows if r["cost_feasible"]),
        }
        print(f"  15-seed {k:26} acc={agg[k]['mean_accuracy']:.4f} "
              f"cost×={agg[k]['mean_cost_ratio']:.3f} ok={agg[k]['feasible_seeds']}/15")
    out = {
        "claim": "White-box audit of frontier judge and distilled student verifier",
        "injected_tasks": len(injected),
        "verdict_level": verdicts,
        "end_to_end_15seed": agg,
        "meta_critique": (
            "blind_coupled is a *selective verifier*: when its own short solve "
            "fails it abstains (rejects), so its zero false-accept rate is a "
            "design property, not an accident of RNG streams.  Removing "
            "abstention (blind_coupled_guess) or forcing a full independent "
            "answer (blind_compare) with a shared public distractor pool "
            "exposes the irreducible answer-space collision rate.  The "
            "frontier fallback therefore remains essential whenever the "
            "selective verifier abstains."
        ),
    }
    path = ROOT / "results" / "judge_whitebox_audit.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
