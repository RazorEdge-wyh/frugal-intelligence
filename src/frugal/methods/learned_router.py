"""Public-prompt learned capability router (Theorem 8 ratio rule).

Predicts the recoverable frontier gain $p_H-p_L$ from dev-trained ridge
coefficients over public prompt features, converts it to the knapsack priority
$\\rho=\\widehat{\\Delta p}/\\widehat{\\Delta t}$, and escalates the highest-$\\rho$
queries directly to the frontier.  All other queries use the EXO weak bundle.
"""

from __future__ import annotations

from dataclasses import replace

from ..features import extract_features
from .base import MethodContext, within_mean_budget
from .exo import EXO


class LearnedRouter(EXO):
    name = "learned_router"

    def solve(self, ctx: MethodContext) -> str:
        weights = ctx.params.get("router_weights")
        cost_weights = ctx.params.get("cost_weights")
        thr = float(ctx.params.get("rho_threshold", 0.003))
        mean_cost = float(ctx.params.get("mean_extra_cost", 80.0))
        target = ctx.params.get("target_mean_budget")

        if weights and ctx.strong is not None:
            x = extract_features(ctx.task.prompt)
            gain = sum(w * xi for w, xi in zip(weights, x))
            if cost_weights:
                pred_cost = max(1.0, sum(w * xi for w, xi in zip(cost_weights, x)))
            else:
                pred_cost = mean_cost
            rho = max(0.0, gain) / pred_cost
            ctx.ledger.add("router", 16, 0, stage="learned_router", label="ridge",
                           detail=f"gain={gain:.3f} pred_cost={pred_cost:.1f} rho={rho:.4f}")
            if ctx.params.get("use_mean_governor", True) and target is not None:
                ok = within_mean_budget(ctx, int(round(pred_cost)), float(target))
            else:
                ok = True
            if rho >= thr and ok:
                resp = ctx.call_model(
                    ctx.strong, ctx.task.prompt, stage="learned_frontier",
                    max_tokens=int(ctx.params.get("strong_max_tokens", 512)),
                    meta={"concision": float(ctx.params.get("strong_concision", 1.0))},
                )
                return self.final_line(resp.text)
        else:
            ctx.ledger.add("router", 10, 0, stage="learned_router", label="fallback")

        weak_params = dict(ctx.params)
        weak_params["frontier_routing"] = False
        weak_params["escalation"] = False
        return EXO().solve(replace(ctx, params=weak_params))


class BudgetedRouter(LearnedRouter):
    """LearnedRouter with compressed evidence and compact encoding by default."""

    name = "budgeted_router"

    def solve(self, ctx: MethodContext) -> str:
        defaults = {
            "evidence_mode": "sentence",
            "evidence_token_budget": 80,
            "format": "compact",
            "strong_concision": 1.10 / 1.35,
            "use_mean_governor": False,
        }
        merged = {**defaults, **ctx.params}
        return super().solve(replace(ctx, params=merged))
