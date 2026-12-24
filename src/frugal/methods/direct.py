"""Baselines: unaided weak model and unaided frontier model."""

from __future__ import annotations

from .base import Method, MethodContext


class DirectWeak(Method):
    name = "direct_weak"

    def solve(self, ctx: MethodContext) -> str:
        resp = ctx.call_model(ctx.weak, ctx.task.prompt, stage="direct")
        return self.final_line(resp.text)


class DirectStrong(Method):
    name = "direct_strong"

    def solve(self, ctx: MethodContext) -> str:
        if ctx.strong is None:
            raise ValueError("DirectStrong requires a frontier provider")
        resp = ctx.call_model(ctx.strong, ctx.task.prompt, stage="direct")
        return self.final_line(resp.text)
