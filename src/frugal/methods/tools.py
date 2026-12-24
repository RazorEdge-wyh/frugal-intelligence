"""Deterministic tool augmentation (Program-of-Thought / T1 style).

PAL (arXiv:2211.10435), PoT (arXiv:2211.12588) and T1 (arXiv:2504.04718)
show that offloading exact computation to an interpreter lets a 1B model beat
an 8B model on arithmetic-heavy reasoning.  In our framework the tool result
is appended to the prompt, and the capability boost to ``computation`` is
conditional on actually finding and executing an expression from the *public*
prompt (no hidden gold expression is ever used).
"""

from __future__ import annotations

from .base import Method, MethodContext


class ToolAugmented(Method):
    name = "tools"

    def _run_tool(self, ctx: MethodContext) -> str | None:
        expr = ctx.tools.extract_expression(ctx.task.prompt)
        if expr is None:
            ctx.ledger.add("tool", 6, 0, stage="tool", label="detect", detail="no expression found")
            return None
        return ctx.tools.calculator(expr, ctx.ledger)

    def solve(self, ctx: MethodContext) -> str:
        result = self._run_tool(ctx)
        prompt = ctx.task.prompt
        boost: dict[str, float] = {}
        if result is not None:
            prompt += f"\n[verified calculator result: {result}]"
            boost["computation"] = 0.75
            boost["reasoning"] = 0.05
        resp = ctx.call_model(ctx.weak, prompt, stage="tools", boost=boost)
        return self.final_line(resp.text)
