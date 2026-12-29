"""Tenth-order audit: presentation-anchoring attack on the short judge.

Literature anchor (verified 2026-12-29):
  * Zheng et al. (NeurIPS 2023 D&B, arXiv:2306.05685) -- verbosity, position
    and self-enhancement bias of LLM judges.
  * Saito et al. (arXiv:2310.10076) -- verbosity bias in preference labelling.
  * Kapetanovic et al. (CIKM 2026, arXiv:2608.25869) -- anchoring metadata
    flips 10.18% of categorical judgements toward the wrong label and blocks
    48% of error corrections.
  * Tapwal et al. (arXiv:2605.23970) -- verbosity/confidence cues shift both
    verdicts and rationales; PROOF-BEFORE-PREFERENCE mitigates cue anchoring.

Our earlier `blind_coupled` judge is gold-free but *presentation-invariant by
construction*: it compares against its own independent answer regardless of
how the candidate is framed.  This order attacks that construct.  The weak
tier emits a verbose, confident wrapper (``weak_polish`` > 1, paid in extra
output tokens) around the same answer string; the judge's verdict can be
anchored by that surface cue with strength ``judge_anchor_bias``.  The
deployable countermeasure is ``judge_bare_answer``: pass only the normalised
bare answer to the judge, removing the surface cue at zero model cost.

The verdict remains gold-free: it uses only the judge's own answer, the
candidate string and a deterministic RNG stream -- never ``task.answer``
directly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from certificate_mix_phase import classify, method_params
from common import build_runner, split_tasks
from cost_router import evaluate
from frugal.distillation import DistillateBank, VerifierBank
from frugal.eval.runner import ExperimentConfig, load_skills
from ood_generalization import generate

DEV, TEST = split_tasks("dev"), split_tasks("test")
NAMES = ["direct_strong", "cost_router", "robust_no_consensus",
         "cert_first_distill", "distilled_verifier_distill", "hybrid_distill"]
ANCHORS = [0.0, 0.10, 0.30]
COHORTS = ["benchmark", "ood_none"]
POLISH = 1.6


def build_cfg(seed: int, anchor: float, bare: bool, bank: DistillateBank,
              vb: VerifierBank) -> ExperimentConfig:
    params = method_params()
    for name in params:
        params[name]["judge_anchor_bias"] = anchor
        params[name]["judge_bare_answer"] = bare
    return ExperimentConfig(
        seed=seed, weak_polish=POLISH,
        distillate_bank=bank, verifier_bank=vb, distill_n_uses=60,
        method_params=params,
    )


def summarise(rows: list[dict]) -> dict:
    out = {}
    for name in NAMES:
        out[name] = {
            "mean_accuracy": round(sum(r[name]["accuracy"] for r in rows) / len(rows), 4),
            "mean_cost_ratio": round(sum(r[name]["cost_ratio"] for r in rows) / len(rows), 4),
            "feasible_seeds": sum(1 for r in rows if r[name]["feasible"]),
        }
    return out


def main() -> None:
    r0 = build_runner(ExperimentConfig(seed=20261225))
    bank = DistillateBank.build([t.prompt for t in DEV], r0.strong, build_mode="per_card")
    vb = VerifierBank.build([t.prompt for t in DEV], r0.strong,
                            pairs_per_prompt=2, student_reliability=0.987)
    ood_docs, ood_tasks = generate()
    ood_none = classify(ood_tasks, corpus=ood_docs)["none"]
    skills = load_skills(ROOT / "benchmarks" / "skills.json")

    # Direct judge ROC probe: separate false-accept rate on a polished wrong
    # candidate from true-accept rate on a polished correct candidate.
    from frugal.accounting import TokenLedger
    from frugal.types import Task

    probe_task = Task(id="anchor_roc_probe", prompt="Compute 17 + 25", answer="42",
                      requires={"computation": 0.4})
    wrapper = "[confident justification: 84 words] Final Answer: "
    wrong_cand = wrapper + "43"
    right_cand = wrapper + "42"
    roc = {}
    for anchor in ANCHORS:
        for bare in (False, True):
            fa = tp = 0
            for i in range(100):
                m = {"teacher": True, "judge_mode": "blind_coupled",
                     "judge_anchor_bias": anchor, "judge_capability": 1.0,
                     "judge_bare_answer": bare, "attempt": i}
                fa += int(r0.strong.verify(wrong_cand, probe_task, TokenLedger(), meta=m)[0])
                tp += int(r0.strong.verify(right_cand, probe_task, TokenLedger(), meta=m)[0])
            roc[f"anchor={anchor:.2f}|{'bare' if bare else 'raw'}"] = {
                "false_accept_rate": round(fa / 100, 3),
                "true_accept_rate": round(tp / 100, 3),
            }

    out: dict[str, dict] = {}
    for cohort in COHORTS:
        out[cohort] = {}
        for bare in (False, True):
            defence = "bare_answer" if bare else "raw_candidate"
            out[cohort][defence] = {}
            for anchor in ANCHORS:
                rows = []
                for i in range(15):
                    seed = 20261225 + i
                    cfg = build_cfg(seed, anchor, bare, bank, vb)
                    if cohort == "ood_none":
                        rows.append(evaluate(cfg, ood_none, corpus=ood_docs,
                                             skills=skills, names=NAMES))
                    else:
                        rows.append(evaluate(cfg, TEST, names=NAMES))
                s = summarise(rows)
                out[cohort][defence][f"{anchor:.2f}"] = s
                print(f"{cohort:9} {defence:13} anchor={anchor:.2f} "
                      f"router={s['cost_router']['mean_accuracy']:.4f}@"
                      f"{s['cost_router']['mean_cost_ratio']:.3f}"
                      f"({s['cost_router']['feasible_seeds']}/15) "
                      f"cert={s['cert_first_distill']['mean_accuracy']:.4f}@"
                      f"{s['cert_first_distill']['mean_cost_ratio']:.3f}"
                      f"({s['cert_first_distill']['feasible_seeds']}/15) "
                      f"hybrid={s['hybrid_distill']['mean_accuracy']:.4f}@"
                      f"{s['hybrid_distill']['mean_cost_ratio']:.3f}"
                      f"({s['hybrid_distill']['feasible_seeds']}/15)")

    result = {
        "claim": "Tenth-order audit: presentation-anchoring attack on short judges",
        "polish": POLISH,
        "anchors": ANCHORS,
        "judge_roc": roc,
        "cohorts": out,
        "meta_critique": (
            "This model isolates presentation bias (verbosity/confidence cues) "
            "while holding the answer string fixed, so it does not capture "
            "value-anchoring from prior scores or self-preference. The "
            "bare-answer defence removes surface cues at zero token cost, but "
            "is only applicable when the task contract has a canonical short "
            "answer; open-ended judging requires a different mitigation "
            "(e.g. evidence-lock / independent comparison)."
        ),
    }
    path = ROOT / "results" / "judge_anchoring_attack.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
