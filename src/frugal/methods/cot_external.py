"""Externalised chain-of-thought / scratchpad.

Externalising intermediate steps reduces effective task difficulty by
decomposition, but has two well-documented costs for weak models:
  1. every scratchpad token is billable, and
  2. errors propagate along the chain (SMART, arXiv:2504.09923 shows most
     small-model failures occur at a few *critical* steps, not uniformly).
"""

from __future__ import annotations

from .base import Method, MethodContext


class ExternalCoT(Method):
    name = "external_cot"

    def solve(self, ctx: MethodContext) -> str:
        n_steps = int(ctx.params.get("steps", 4))
        scratch = (
            f"Plan: {n_steps} short steps. "
            "Write each step to the external buffer, then commit to one answer."
        )
        ctx.ledger.add(
            "scratchpad", 18 + 7 * n_steps, 0,
            stage="scratchpad", label="protocol", detail=f"{n_steps} steps",
        )
        prompt = f"{scratch}\n\nTask: {ctx.task.prompt}"
        boost = {"reasoning": 0.14, "planning": 0.08}
        resp = ctx.call_model(
            ctx.weak,
            prompt,
            stage="external_cot",
            boost=boost,
            thinking_tokens=28 * n_steps,
        )
        return self.final_line(resp.text)
