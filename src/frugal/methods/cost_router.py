"""Cost-aware adaptive router (Theorem 13 controller).

Combines every zero-leakage signal into one per-task escalation cascade:

  1. ``n`` cheap weak samples with public-prompt external structure;
  2. sound exact certificates + attribution predicates with ``k``-sample
     agreement  (cheapest, zero paid signal);
  3. weak-sample agreement + confidence gate  (zero paid signal);
  4. offline-distilled cheap student verifier  (cheap price, teacher labels);
  5. selective frontier judge (abstains when unsolved);
  6. full frontier solve as the last resort.

Each rung is entered only when the cheaper rungs did not clear the task, and
every call is billed once through ``MethodContext``.  Thresholds are tuned on
DEV only; the method never inspects hidden task fields.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

from ..certificates import check_all, clears_sound_certificates, sound_predicate_present
from .base import MethodContext
from .distillation import _DistillBase


class CostAwareRouter(_DistillBase):
    name = "cost_router"

    def solve(self, ctx: MethodContext) -> str:
        from ..eval.runner import normalize_answer  # lazy: avoids circular import
        prompt, boost = self.assemble(ctx)
        n = max(1, int(ctx.params.get("n_samples", 4)))
        k_cert = max(1, int(ctx.params.get("cert_min_agree", 2)))
        k_agree = max(2, int(ctx.params.get("agree_min", 2)))
        conf_thr = float(ctx.params.get("confidence_threshold", 0.75))
        ground_top = ctx.params.get("grounding_top_sentences")
        use_student = bool(ctx.params.get("use_student", True))
        use_judge = bool(ctx.params.get("use_judge", True))
        allow_frontier = bool(ctx.params.get("allow_frontier", True))
        cert_kwargs = {
            "include_type": bool(ctx.params.get("use_type_cert", True)),
            **({"grounding_top_sentences": int(ground_top)} if ground_top is not None
               else {"grounding_top_sentences": 1}),
        }
        by_id = {d.id: d for d in ctx.retriever.documents}
        docs = [by_id[i] for i in ctx.last_retrieved if i in by_id]

        answers: list[str] = []
        confs: list[float] = []
        raws: list[str] = []
        cleared: list[str] = []
        any_cert_applicable = False
        for i in range(n):
            resp = ctx.call_model(
                ctx.weak, prompt, stage="sample_weak", boost=boost,
                attempt=i, temperature=0.0 if i == 0 else 0.4,
                thinking_tokens=-40,
            )
            ans = self.final_line(resp.text)
            answers.append(ans)
            confs.append(resp.confidence)
            raws.append(resp.text)
            certs = check_all(ctx.task.prompt, ans, docs, ctx.tools, ctx.ledger,
                              **cert_kwargs)
            if sound_predicate_present(certs):
                any_cert_applicable = True
            if clears_sound_certificates(certs):
                cleared.append(ans)
        if cleared:
            c = Counter(normalize_answer(a) for a in cleared)
            top, votes = c.most_common(1)[0]
            if votes >= k_cert:
                return next(a for a in cleared if normalize_answer(a) == top)

        # Rung 3: raw weak consensus + confidence, no paid signal.
        counts = Counter(normalize_answer(a) for a in answers)
        top, votes = counts.most_common(1)[0]
        best = next(a for a in answers if normalize_answer(a) == top)
        best_conf = max((cf for a, cf in zip(answers, confs)
                         if normalize_answer(a) == top), default=0.0)
        best_raw = next((raw for a, raw in zip(answers, raws)
                         if normalize_answer(a) == top), best)
        gate_consensus = bool(ctx.params.get("require_predicate_for_consensus", False))
        if votes >= k_agree and best_conf >= conf_thr and (
            not gate_consensus or any_cert_applicable
        ):
            return best

        # Rung 4: cheap distilled student verifier (offline teacher labels).
        if use_student and ctx.verifier_bank is not None:
            ok, _ = ctx.call_verifier(
                ctx.weak, self.judge_candidate(ctx, best, best_raw), oracle=False,
                meta={"student_verifier": True, **self.judge_anchor_meta(ctx),
                      "judge_mode": "blind_coupled",
                      "teacher_input_tokens": 60, "teacher_output_tokens": 8,
                      "judge_compute_alpha": float(ctx.params.get("judge_compute_alpha", 0.25)),
                      "detectability_weight": float(ctx.params.get("detectability_weight", 0.0)),
                      "judge_capability": 1.0, "attempt": 0},
            )
            if ok:
                return best

        # Rung 5: selective frontier judge (abstains unless its own solve agrees).
        if use_judge and ctx.strong is not None:
            ok = self.judge_accepts(
                ctx, ctx.strong, self.judge_candidate(ctx, best, best_raw),
                meta={"teacher": True, **self.judge_anchor_meta(ctx),
                      "judge_mode": "blind_coupled",
                      "teacher_input_tokens": int(ctx.params.get("teacher_input_tokens", 140)),
                      "teacher_output_tokens": int(ctx.params.get("teacher_output_tokens", 24)),
                      "judge_compute_alpha": float(ctx.params.get("judge_compute_alpha", 0.25)),
                      "detectability_weight": float(ctx.params.get("detectability_weight", 0.0)),
                      "judge_capability": 1.0, "attempt": 0},
            )
            if ok:
                return best

        # Rung 6: full frontier solve.
        if allow_frontier and ctx.strong is not None:
            resp = ctx.call_model(ctx.strong, ctx.task.prompt, stage="teacher_fallback")
            return self.final_line(resp.text)
        return best


class RobustCostRouter(CostAwareRouter):
    """CostAwareRouter with the weak-consensus shortcut disabled by default.

    Used to quantify the robustness-efficiency tradeoff of trusting poorly
    calibrated weak confidence on high-volume traffic.
    """

    name = "robust_no_consensus"

    def solve(self, ctx: MethodContext) -> str:
        merged = {"confidence_threshold": 1.01, **ctx.params}
        return super().solve(replace(ctx, params=merged))


class CoverageGatedRouter(CostAwareRouter):
    """Consensus rung is enabled only when a public-prompt predicate applies.

    Eighth-order audit showed that raw weak self-agreement becomes a confident
    false-accept engine on certificate-free traffic when the cheap tier has a
    stable misconception (identical wrong answer across attempts).  Requiring
    an applicable certificate or attribution predicate preserves the cheap
    shortcut on instrumented tasks while forcing judge/fallback escalation on
    tasks with no deterministic signal.
    """

    name = "coverage_gated_router"

    def solve(self, ctx: MethodContext) -> str:
        merged = {"require_predicate_for_consensus": True, **ctx.params}
        return super().solve(replace(ctx, params=merged))
