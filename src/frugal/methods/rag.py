"""Retrieval-augmented generation with dynamic context trimming.

"Less LLM, More Documents" (arXiv:2510.02657) shows that increasing retrieval
corpus coverage can substitute for generator parameter count.  The catch is
that retrieved passages are *input tokens*, so we implement budgeted trimming
and report the full retrieval token cost (which many papers omit from
efficiency claims).
"""

from __future__ import annotations

from .base import Method, MethodContext


class RAG(Method):
    name = "rag"

    def solve(self, ctx: MethodContext) -> str:
        top_k = int(ctx.params.get("top_k", 3))
        context_budget = int(ctx.params.get("context_budget", 260))
        hits = ctx.retriever.search(ctx.task.prompt, top_k=top_k)
        kept = ctx.retriever.trim([d for d, _ in hits], context_budget)
        ctx.last_retrieved = [d.id for d in kept]
        retrieved_tokens = sum(d.tokens for d in kept)
        ctx.ledger.add(
            "retrieval", retrieved_tokens, 0,
            stage="retrieval", label=",".join(d.id for d in kept) or "empty",
            detail=f"top_k={top_k} kept={len(kept)}/{len(hits)}",
        )
        evidence = "\n".join(f"[{d.id}] {d.title}: {d.text}" for d in kept)
        prompt = (
            f"Use only the evidence below when relevant; do not invent facts.\n{evidence}\n\n"
            f"Question: {ctx.task.prompt}"
            if evidence else ctx.task.prompt
        )
        # Coverage increases with kept docs; multi_hop benefits when >=2 docs.
        coverage = min(1.0, len(kept) / max(1, top_k))
        boost = {
            "knowledge": 0.62 * coverage,
            "multi_hop": 0.40 * coverage if len(kept) >= 2 else 0.12 * coverage,
        }
        resp = ctx.call_model(ctx.weak, prompt, stage="rag", boost=boost)
        return self.final_line(resp.text)
