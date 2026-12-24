"""Compact directed prompt programs (prompt-level concept distillation).

Motivation
----------
Black-box prompt optimisation exhibits *inverse scaling*: it disproportionately
helps small models (arXiv:2505.08303).  Concept Distillation (NAACL 2025)
induces compact rules from a weak model's errors and injects them into the
prompt without weight updates.  Exoskeleton Reasoning (arXiv:2510.25933)
shows that *minimal directed protocol compliance*, not verbose CoT, is the
mechanism that stabilises small models.  Concise reward / length-regularised
reasoning (arXiv:2511.09158, arXiv:2505.07961) shows brevity itself raises
accuracy per token.

This method deliberately uses a SHORT contract: +~30 prompt tokens, fewer
output tokens, and targeted boosts to format / planning / reasoning.
"""

from __future__ import annotations

from .base import Method, MethodContext


CONTRACT = (
    "Follow the protocol exactly. Be concise. "
    "Verify units and signs. End with 'Final Answer: <answer>'."
)


class PromptProgram(Method):
    name = "prompt_program"

    def __init__(self, concepts: list[str] | None = None) -> None:
        self.concepts = list(concepts or [])

    def solve(self, ctx: MethodContext) -> str:
        rules = " ".join(self.concepts[: ctx.params.get("max_concepts", 3)])
        prompt = f"{CONTRACT}\n{rules}\n\nTask: {ctx.task.prompt}".strip()
        boost = {"format": 0.22, "planning": 0.14, "reasoning": 0.05}
        resp = ctx.call_model(
            ctx.weak,
            prompt,
            stage="prompt_program",
            boost=boost,
            thinking_tokens=-60,  # concise contract shortens output
        )
        return self.final_line(resp.text)
