"""Skill library routing with budget control and causal masking.

ASSAY (2025) shows skills have *heterogeneous causal effects*: per-task
masking of negative-effect skills improved DeepSeek-V3 by +47.4% relative on
AppWorld hard split.  WebDev-Skills-Bench (2026) shows skills hurt easy tasks
and that every injected skill taxes every query.  Therefore this method:
  * selects skills by public-prompt triggers only,
  * enforces a strict skill-token budget,
  * supports ``masked`` skill ids (ASSAY-style causal masking),
  * supports reuse via ``PlanCache`` (amortisation).
"""

from __future__ import annotations

from .base import Method, MethodContext
from ..resources import capability_deltas


class SkillRouted(Method):
    name = "skills"

    def __init__(self, masked: set[str] | None = None) -> None:
        self.masked = set(masked or [])

    def solve(self, ctx: MethodContext) -> str:
        budget = int(ctx.params.get("skill_budget", 180))
        cache_plan = ctx.cache.lookup(ctx.task.prompt)
        if cache_plan is not None:
            skills = [ctx.skill_selector.skills[s] for s in cache_plan if s in ctx.skill_selector.skills]
            ctx.ledger.add(
                "cache", sum(s.tokens for s in skills), 0,
                stage="cache", label="skill_plan", detail="reused plan",
            )
        else:
            skills = ctx.skill_selector.select(ctx.task.prompt, budget, masked=self.masked)
            ctx.cache.store(ctx.task.prompt, [s.id for s in skills])
            ctx.ledger.add(
                "skill", sum(s.tokens for s in skills), 0,
                stage="skill", label=",".join(s.id for s in skills) or "none",
                detail="triggered skills",
            )
        # Trigger-detection / routing overhead (a cheap classifier still costs tokens).
        ctx.ledger.add("router", 12, 0, stage="router", label="skill_trigger", detail="lexical")

        instructions = "\n".join(s.instruction for s in skills)
        prompt = f"{instructions}\n\nTask: {ctx.task.prompt}" if instructions else ctx.task.prompt
        boost = capability_deltas({}, skills)
        resp = ctx.call_model(ctx.weak, prompt, stage="skills", boost=boost)
        return self.final_line(resp.text)
