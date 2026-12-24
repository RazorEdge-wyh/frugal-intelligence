"""Confidence-gated weak-to-strong cascade.

RouteLLM (ICLR 2025) and FrugalGPT (TMLR) show that routing / cascading
achieves 3-7x cost reduction while retaining 95%+ of frontier quality.  We
charge the weak attempt, the escalation attempt, AND the router overhead,
because otherwise cascade savings are systematically overstated.
"""

from __future__ import annotations

from .base import Method, MethodContext


class ConfidenceCascade(Method):
    name = "cascade"

    def solve(self, ctx: MethodContext) -> str:
        if ctx.strong is None:
            raise ValueError("ConfidenceCascade requires a frontier provider")
        threshold = float(ctx.params.get("threshold", 0.62))
        ctx.ledger.add("router", 16, 0, stage="router", label="confidence_gate", detail="lexical")

        first = ctx.call_model(ctx.weak, ctx.task.prompt, stage="cascade_weak")
        ans = self.final_line(first.text)
        if first.confidence >= threshold:
            return ans

        handoff = (
            f"A cheaper model proposed: {ans} (confidence {first.confidence:.2f}).\n"
            f"Review and correct if necessary.\n\nTask: {ctx.task.prompt}"
        )
        second = ctx.call_model(ctx.strong, handoff, stage="cascade_strong")
        return self.final_line(second.text)
