"""Cost-dominated external-distillation methods.

The objective changes relative to the token-dominated experiments:

    Q(Pi o M_L) >= Q(M_H) - eps    AND    Cost(Pi o M_L) < Cost(M_H)

with T(Pi o M_L) allowed to exceed T(M_H) whenever the cheap tier's unit
price is low enough.  Three mechanisms are implemented:

  * ``offline_distill``: teacher artefacts built once, amortised over uses;
  * ``online_teacher_verify``: many cheap weak samples + short frontier judge;
  * ``hybrid_distill``: both, with an optional frontier fallback.

All teacher calls are charged to the ledger at frontier prices.
"""

from __future__ import annotations

from ..formats import EvidenceBlock, render_contract, render_evidence
from ..methods.base import Method, MethodContext
from ..methods.exo import triage
from ..resources import capability_deltas


class _DistillBase(Method):
    """Shared assembly of cheap external structures + teacher distillates."""

    @staticmethod
    def assemble(ctx: MethodContext) -> tuple[str, dict[str, float]]:
        bank = ctx.distillate_bank
        top_m = int(ctx.params.get("distill_top_m", 4))
        coverage = float(ctx.params.get("bank_coverage", 1.0))
        quality = float(ctx.params.get("distill_quality", 1.0))
        use_bundle = bool(ctx.params.get("use_exo_bundle", True))
        fmt = str(ctx.params.get("format", "compact"))

        demand = triage(ctx.task.prompt)
        ctx.ledger.add("router", 14, 0, stage="triage", label="lexical", detail=str(demand))
        prompt = ctx.task.prompt
        boost: dict[str, float] = {"format": 0.28, "planning": 0.14, "reasoning": 0.08}

        if use_bundle:
            if demand["tool"] >= 0.5:
                expr = ctx.tools.extract_expression(ctx.task.prompt)
                if expr is not None:
                    result = ctx.tools.calculator(expr, ctx.ledger)
                    if result is not None:
                        prompt += f"\n[verified calculator result: {result}]"
                        boost["computation"] = 0.75
            if demand["rag"] >= 0.5:
                hits = ctx.retriever.search(ctx.task.prompt, top_k=int(ctx.params.get("top_k", 2)))
                kept = ctx.retriever.trim([d for d, _ in hits], int(ctx.params.get("bundle_budget", 190)))
                ctx.last_retrieved = [d.id for d in kept]
                tok = sum(d.tokens for d in kept)
                ctx.ledger.add(
                    "retrieval", tok, 0, stage="retrieval",
                    label=",".join(d.id for d in kept) or "empty",
                )
                if kept:
                    evidence = render_evidence(
                        [EvidenceBlock(d.id, d.title, d.text) for d in kept], fmt
                    )
                    prompt = f"Evidence:\n{evidence}\n\nQuestion: {prompt}"
                    cov = min(1.0, len(kept) / 2.0)
                    boost["knowledge"] = 0.62 * cov
                    boost["multi_hop"] = 0.50 * cov
            if demand["skill"] >= 0.5:
                skills = ctx.skill_selector.select(ctx.task.prompt, 140, max_skills=3)
                tok = sum(s.tokens for s in skills)
                ctx.ledger.add(
                    "skill", tok, 0, stage="skill",
                    label=",".join(s.id for s in skills) or "none",
                )
                boost = capability_deltas(boost, skills)
                if skills:
                    prompt = "\n".join(s.instruction for s in skills) + "\n\n" + prompt

        if bank is not None:
            cards = bank.retrieve(ctx.task.prompt, top_m=top_m, coverage=coverage)
            if cards:
                tok = sum(c.tokens for c in cards)
                ctx.ledger.add(
                    "skill", tok, 0, stage="distill_card",
                    label=",".join(c.kind for c in cards),
                    detail="amortised teacher artefact",
                )
                for c in cards:
                    for cap, delta in c.targets.items():
                        boost[cap] = boost.get(cap, 0.0) + quality * delta
                prompt = (
                    "Distilled teacher protocols:\n"
                    + "\n".join(f"- {c.text}" for c in cards)
                    + "\n\n"
                    + prompt
                )

        prompt = render_contract(fmt) + "\n\n" + prompt
        scale = float(ctx.params.get("boost_scale", 1.0))
        if scale != 1.0:
            boost = {k: v * scale for k, v in boost.items()}
        return prompt, boost


class OfflineDistill(_DistillBase):
    """Zero online teacher calls; teacher artefacts are amortised offline."""

    name = "offline_distill"

    def solve(self, ctx: MethodContext) -> str:
        prompt, boost = self.assemble(ctx)
        resp = ctx.call_model(ctx.weak, prompt, stage="offline_distill", boost=boost, thinking_tokens=-40)
        return self.final_line(resp.text)


class OnlineTeacherVerify(_DistillBase):
    """Many cheap weak samples judged by a short frontier teacher."""

    name = "online_teacher_verify"

    def _loop(self, ctx: MethodContext) -> tuple[str, bool]:
        prompt, boost = self.assemble(ctx)
        n_samples = int(ctx.params.get("n_samples", 6))
        reliability = float(ctx.params.get("teacher_reliability", 1.0))
        judge_mode = str(ctx.params.get("judge_mode", "oracle_leaky"))
        t_in = int(ctx.params.get("teacher_input_tokens", 28))
        t_out = int(ctx.params.get("teacher_output_tokens", 12))
        judge_output_scale = float(ctx.params.get("judge_output_scale", 1.0))
        judge_capability = float(ctx.params.get("judge_capability", 1.0))
        judge_difficulty_decay = float(ctx.params.get("judge_difficulty_decay", 0.0))

        best = ""
        best_conf = -1.0
        for i in range(n_samples):
            resp = ctx.call_model(
                ctx.weak, prompt, stage="sample_weak", boost=boost,
                attempt=i, temperature=0.0 if i == 0 else 0.4,
                thinking_tokens=-40,
            )
            ans = self.final_line(resp.text)
            if ctx.strong is None:
                if resp.confidence > best_conf:
                    best, best_conf = ans, resp.confidence
                continue
            ok, _ = ctx.call_verifier(
                ctx.strong, ans, oracle=False,
                meta={
                    "teacher": True,
                    "teacher_reliability": reliability,
                    "teacher_input_tokens": t_in,
                    "teacher_output_tokens": t_out,
                    "judge_mode": judge_mode,
                    "judge_output_scale": judge_output_scale,
                    "judge_capability": judge_capability,
                    "judge_difficulty_decay": judge_difficulty_decay,
                    "attempt": i,
                },
            )
            if ok:
                return ans, True
            if resp.confidence > best_conf:
                best, best_conf = ans, resp.confidence
        return best, False

    def solve(self, ctx: MethodContext) -> str:
        ans, _ = self._loop(ctx)
        return ans


class HybridDistill(OnlineTeacherVerify):
    """Offline teacher cards + weak multi-sample + frontier judge + fallback."""

    name = "hybrid_distill"

    def solve(self, ctx: MethodContext) -> str:
        ans, accepted = self._loop(ctx)
        if (
            not accepted
            and bool(ctx.params.get("teacher_fallback", True))
            and ctx.strong is not None
        ):
            resp = ctx.call_model(ctx.strong, ctx.task.prompt, stage="teacher_fallback")
            return self.final_line(resp.text)
        return ans


class AdaptiveJudgeDistill(_DistillBase):
    """Confidence-gated short judge: pay for a verdict only when uncertain.

    Tests whether confidence can cheaply gate the frontier judge without
    inheriting confidence miscalibration.  Above ``confidence_threshold`` the
    best weak sample is accepted directly; below it, the blind short judge
    arbitrates, with a frontier fallback if all candidates are rejected.
    """

    name = "adaptive_judge_distill"

    def solve(self, ctx: MethodContext) -> str:
        prompt, boost = self.assemble(ctx)
        n_samples = int(ctx.params.get("n_samples", 4))
        conf_thr = float(ctx.params.get("confidence_threshold", 0.80))
        judge_mode = str(ctx.params.get("judge_mode", "blind_short"))
        t_in = int(ctx.params.get("teacher_input_tokens", 140))
        t_out = int(ctx.params.get("teacher_output_tokens", 24))

        candidates: list[tuple[str, float]] = []
        for i in range(n_samples):
            resp = ctx.call_model(
                ctx.weak, prompt, stage="sample_weak", boost=boost,
                attempt=i, temperature=0.0 if i == 0 else 0.4,
                thinking_tokens=-40,
            )
            candidates.append((self.final_line(resp.text), resp.confidence))
        best = max(candidates, key=lambda x: x[1])

        if best[1] >= conf_thr or ctx.strong is None:
            return best[0]

        for i, (ans, _) in enumerate(candidates):
            ok, _ = ctx.call_verifier(
                ctx.strong, ans, oracle=False,
                meta={"teacher": True, "judge_mode": judge_mode,
                      "teacher_input_tokens": t_in, "teacher_output_tokens": t_out,
                      "judge_capability": float(ctx.params.get("judge_capability", 1.0)),
                      "attempt": i},
            )
            if ok:
                return ans
        if bool(ctx.params.get("teacher_fallback", True)):
            resp = ctx.call_model(ctx.strong, ctx.task.prompt, stage="teacher_fallback")
            return self.final_line(resp.text)
        return best[0]


class ToolOracleDistill(_DistillBase):
    """Zero-judge deployable baseline: deterministic verifier + confidence gate.

    No frontier judge ever inspects a candidate.  On items with an extractable
    arithmetic expression, the deterministic calculator supplies an exact
    acceptance test; on all other items the weak model samples ``n_samples``
    candidates and the highest-confidence one is used, with an optional
    frontier fallback when confidence falls below ``confidence_threshold``.
    Everything depends only on the public prompt.
    """

    name = "tool_oracle_distill"

    def solve(self, ctx: MethodContext) -> str:
        prompt, boost = self.assemble(ctx)
        n_samples = int(ctx.params.get("n_samples", 4))
        conf_thr = float(ctx.params.get("confidence_threshold", 0.75))
        expr = ctx.tools.extract_expression(ctx.task.prompt)
        calc_result = None
        if expr is not None:
            calc_result = ctx.tools.calculator(expr, ctx.ledger)
            if calc_result is not None:
                prompt += f"\n[verified calculator result: {calc_result}]"
                boost["computation"] = 0.75

        best = ""
        best_conf = -1.0
        for i in range(n_samples):
            resp = ctx.call_model(
                ctx.weak, prompt, stage="sample_weak", boost=boost,
                attempt=i, temperature=0.0 if i == 0 else 0.4,
                thinking_tokens=-40,
            )
            ans = self.final_line(resp.text)
            if calc_result is not None and ans == str(calc_result):
                return ans
            if resp.confidence > best_conf:
                best, best_conf = ans, resp.confidence

        if (
            calc_result is None
            and ctx.strong is not None
            and best_conf < conf_thr
            and bool(ctx.params.get("confidence_fallback", True))
        ):
            resp = ctx.call_model(ctx.strong, ctx.task.prompt, stage="teacher_fallback")
            return self.final_line(resp.text)
        return best
