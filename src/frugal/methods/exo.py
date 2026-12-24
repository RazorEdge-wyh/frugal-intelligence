"""EXO: selective, budget-aware exoskeleton controller.

EXO instantiates the thesis end to end:
  1. cheap lexical triage identifies the *public* capability demand,
  2. a budgeted bundle of external structures (tool / retrieval / skills /
     compact protocol) is assembled and cached for reuse,
  3. the weak model executes the directed protocol,
  4. verification is engaged ONLY when confidence is low and budget allows,
  5. escalation to the frontier model is engaged ONLY as a last resort and
     never if it would violate the strict total-token cap.

Every stage is charged to the ledger; nothing is free.
"""

from __future__ import annotations

import re
from collections import Counter

from ..formats import EvidenceBlock, render_contract, render_evidence
from ..resources import EvidenceCompressor, capability_deltas
from .base import Method, MethodContext, within_mean_budget

CONTRACT = render_contract("prose")  # default format; kept for compatibility

FACTUAL_CUES = (
    "what is", "which ", "who ", "when ", "where ", "according to", "capital",
    "defined as", "year", "born", "city", "how many years", "事实", "哪一年",
    "是什么", "首都", "发明", "根据",
)
PROCEDURAL_CUES = ("step", "procedure", "format", "json", "schema", "list", "步骤", "格式", "流程", "表格")
ABSTRACT_CUES = ("therefore", "must ", "necessary", "if a then", "all ", "no ", "next number", "odd one out", "sequence", "逻辑", "推理", "必然")


def triage(prompt: str) -> dict[str, float]:
    """Cheap, transparent, non-LLM capability demand estimate from public text.

    ``frontier`` estimates the probability that the query has *low
    externalizability* and therefore needs frontier parametric reasoning
    rather than retrieval/tools/skills.  This is a prompt-only routing signal
    in the spirit of RouteLLM / capability routing.
    """
    low = prompt.lower()
    out = {"tool": 0.0, "rag": 0.0, "skill": 0.0, "frontier": 0.0}
    if re.search(r"expr\s*=|表达式|计算\s*[0-9+\-*/()]", low):
        out["tool"] = 1.0
    factual = sum(1 for c in FACTUAL_CUES if c in low)
    if factual:
        out["rag"] = min(1.0, 0.55 + 0.15 * factual)
    procedural = sum(1 for c in PROCEDURAL_CUES if c in low)
    if procedural:
        out["skill"] = min(1.0, 0.50 + 0.15 * procedural)
    abstract = sum(1 for c in ABSTRACT_CUES if c in low)
    external_cues = max(out["tool"], out["rag"], out["skill"])
    if abstract >= 1 and external_cues < 0.30:
        out["frontier"] = min(0.95, 0.65 + 0.15 * abstract)
    return out


class EXO(Method):
    name = "exo"

    def solve(self, ctx: MethodContext) -> str:
        hard_budget = ctx.params.get("hard_budget")
        hard_budget = int(hard_budget) if hard_budget is not None else None
        bundle_budget = int(ctx.params.get("bundle_budget", 240))
        escalate_threshold = float(ctx.params.get("escalate_threshold", 0.45))
        use_verification = bool(ctx.params.get("verification", True))
        use_escalation = bool(ctx.params.get("escalation", True))

        # Controlled variant: execute the same external bundle with the
        # frontier model as the primary (equal-scaffolding comparison).
        use_strong_primary = bool(ctx.params.get("use_strong_primary", False))
        executor = ctx.strong if (use_strong_primary and ctx.strong is not None) else ctx.weak
        if use_strong_primary:
            use_escalation = False
            need_frontier_override = False
        else:
            need_frontier_override = True

        target_mean = ctx.params.get("target_mean_budget")
        target_mean = float(target_mean) if target_mean is not None else None
        fmt = str(ctx.params.get("format", "prose"))

        def affordable(reserve: int) -> bool:
            if target_mean is not None:
                return within_mean_budget(ctx, reserve, target_mean)
            if hard_budget is None:
                return True
            return ctx.ledger.strict_tokens + reserve <= hard_budget

        demand = triage(ctx.task.prompt)
        ctx.ledger.add("router", 14, 0, stage="triage", label="lexical", detail=str(demand))
        need_frontier = demand["frontier"] >= float(ctx.params.get("frontier_threshold", 0.70))

        # Capability routing: low-externalizability queries bypass the weak
        # model entirely (paying frontier tokens once instead of weak+frontier).
        if (
            ctx.params.get("frontier_routing", True)
            and need_frontier_override
            and need_frontier
            and ctx.strong is not None
            and affordable(330)
        ):
            resp = ctx.call_model(ctx.strong, ctx.task.prompt, stage="exo_frontier_route")
            return self.final_line(resp.text)

        # ---- Stage 1: assemble budgeted external bundle (cacheable) ----
        llm_planner = bool(ctx.params.get("plan_cache_llm", False))
        plan = ctx.cache.lookup(ctx.task.prompt)
        if plan is None and llm_planner:
            ctx.ledger.add("model_input", 30, stage="plan_gen", label="planner")
            ctx.ledger.add("model_output", 0, 18, stage="plan_gen", label="planner")
        elif plan is not None and llm_planner:
            ctx.ledger.add("model_input", 30, cached_tokens=30, stage="plan_replay", label="planner")
            ctx.ledger.add("model_output", 0, 2, stage="plan_replay", label="planner")
        if plan is None:
            plan = []
            if demand["tool"] >= 0.5:
                plan.append("tool")
            if demand["rag"] >= 0.5 and bundle_budget >= 100:
                plan.append("rag")
            if demand["skill"] >= 0.5 or (
                demand["rag"] >= 0.5 and "according to" in ctx.task.prompt.lower()
            ):
                plan.append("skill")
            # Always use the compact protocol; it has a small fixed cost and
            # improves weak-model compliance (Humains-Junior / CRF).
            plan.append("protocol")
            ctx.cache.store(ctx.task.prompt, plan)
        else:
            ctx.ledger.add(
                "cache", 14, 0, stage="cache", label="bundle_plan", detail="reused"
            )

        prompt = ctx.task.prompt
        boost: dict[str, float] = {"format": 0.28, "planning": 0.14, "reasoning": 0.08}

        if "tool" in plan and affordable(40):
            expr = ctx.tools.extract_expression(ctx.task.prompt)
            if expr is not None:
                result = ctx.tools.calculator(expr, ctx.ledger)
                if result is not None:
                    prompt += f"\n[verified calculator result: {result}]"
                    boost["computation"] = 0.75

        if "rag" in plan and affordable(80):
            hits = ctx.retriever.search(ctx.task.prompt, top_k=int(ctx.params.get("top_k", 2)))
            mode = str(ctx.params.get("evidence_mode", "full"))
            if mode == "sentence" and ctx.compressor is not None:
                allowed = {d.id for d, _ in hits}
                snips = ctx.compressor.select(
                    ctx.task.prompt,
                    int(ctx.params.get("evidence_token_budget", 55)),
                    allowed_docs=allowed,
                    max_sentences=int(ctx.params.get("evidence_max_sentences", 3)),
                )
                doc_ids = sorted({s.doc_id for s in snips})
                ctx.last_retrieved = doc_ids
                tok = sum(s.tokens for s in snips)
                ctx.ledger.add(
                    "retrieval", tok, 0, stage="retrieval_compressed",
                    label=",".join(doc_ids) or "empty",
                )
                if snips:
                    evidence = render_evidence(
                        [EvidenceBlock(s.doc_id, s.title, s.text) for s in snips], fmt
                    )
                    prompt = f"Evidence:\n{evidence}\n\nQuestion: {prompt}"
                    cov = min(1.0, len(doc_ids) / 2.0)
                    boost["knowledge"] = 0.62 * cov
                    boost["multi_hop"] = 0.50 * cov
            else:
                kept = ctx.retriever.trim([d for d, _ in hits], min(bundle_budget, 190))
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

        if "skill" in plan and affordable(60):
            skills = ctx.skill_selector.select(ctx.task.prompt, min(140, bundle_budget), max_skills=3)
            tok = sum(s.tokens for s in skills)
            ctx.ledger.add(
                "skill", tok, 0, stage="skill",
                label=",".join(s.id for s in skills) or "none",
            )
            boost = capability_deltas(boost, skills)
            if skills:
                prompt = "\n".join(s.instruction for s in skills) + "\n\n" + prompt

        prompt = render_contract(fmt) + "\n\n" + prompt

        # ---- Stage 2: executor (weak by default; frontier in equal-scaffold control) ----
        # ``boost_scale`` is a sensitivity knob for format-parsing loss; 1.0
        # means the external payload is parsed perfectly.
        scale = float(ctx.params.get("boost_scale", 1.0))
        if scale != 1.0:
            boost = {k: v * scale for k, v in boost.items()}
        resp = ctx.call_model(
            executor, prompt, stage="exo_weak", boost=boost, thinking_tokens=-40
        )
        ans = self.final_line(resp.text)
        confidence = resp.confidence

        # ---- Stage 3: conditional verification ----
        if use_verification and confidence < float(ctx.params.get("verify_threshold", 0.60)) and affordable(120):
            try:
                ok, _ = ctx.call_verifier(executor, ans, oracle=True)
                if not ok:
                    resp2 = ctx.call_model(
                        executor, prompt, stage="exo_retry", boost=boost,
                        attempt=1, temperature=0.6,
                    )
                    ans2 = self.final_line(resp2.text)
                    ok2, _ = ctx.call_verifier(executor, ans2, oracle=True)
                    if ok2 or resp2.confidence > confidence:
                        ans, confidence = ans2, resp2.confidence
            except NotImplementedError:
                pass

        # ---- Stage 4: conditional escalation (budget-gated) ----
        if (
            use_escalation
            and ctx.strong is not None
            and confidence < escalate_threshold
            and affordable(220)
        ):
            handoff = (
                f"A cheaper scaffolded model answered: {ans} "
                f"(confidence {confidence:.2f}). Verify and correct.\n\n"
                f"Task: {ctx.task.prompt}"
            )
            strong = ctx.call_model(ctx.strong, handoff, stage="exo_escalate")
            ans = self.final_line(strong.text)

        return ans


class EXOCompressed(EXO):
    """EXO with extractive sentence-level evidence compression."""

    name = "exo_compressed"

    def solve(self, ctx: MethodContext) -> str:
        ctx.params = {**ctx.params, "evidence_mode": "sentence"}
        return super().solve(ctx)
