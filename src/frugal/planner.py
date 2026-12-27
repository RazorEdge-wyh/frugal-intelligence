"""Theorem 13: layered-verifier feasibility and architecture screening.

Theorems 8-12 characterise individual mechanisms.  Theorem 13 combines them
into a single cost-dominance condition for a *layered* system:

Let ``r = c_L / c_H``, ``t_H`` the frontier direct token count, ``t_L`` the
per-sample cheap token count, ``n`` cheap samples with intra-tier correlation
``rho`` (effective sample size ``n_eff = n / (1 + (n-1) rho)``), ``p_E`` the
probability of a sound exact certificate, ``gamma_E`` its recall on gold, and
``pi_J`` the fraction of tasks that reach the paid frontier judge.  Then

    Cost(Pi) / Cost(M_H) =
        [ r * n * t_L + pi_J * (t_J^in + t_J^out) + pi_F * t_H + B/N ] / t_H

    Q(Pi) >= p_E * gamma_E * q_L(n_eff)   [exact-certificate branch, sound]
            + (1 - p_E * gamma_E * q_L(n_eff)) * q_judge_or_fallback

Cost dominance therefore requires the *residual* frontier budget to be
positive:

    r * n * t_L + B/N < t_H                     (necessary condition)

and the accuracy gain per frontier judge token is

    Lambda = (Q(Pi) - q_L(n_eff)) / [pi_J * (t_J^in + t_J^out) / t_H].

Sound exact certificates raise Lambda by shrinking the fraction of tasks that
must purchase a frontier verdict, whereas *attribution* predicates (grounding)
do not: they can be satisfied by any entity in the evidence passage
(`results/whitebox_certificate_attack.json`).  This is why the planner only
counts exact certificates (arithmetic / literal format / type) as sound gates
and treats agreement + judge as the defence for attribution-only tasks.

The planner is a **screening model**, not a guarantee: its predicted cost ratio
and feasibility are calibrated against simulator worlds in
``experiments/planner_calibration.py`` and must be reported with those error
bounds.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

ARCHITECTURES = (
    "cert_only",
    "cert_plus_judge",
    "cert_plus_student",
    "hybrid_judge",
    "student_verifier",
)


@dataclass(frozen=True)
class PlanInput:
    r_price: float = 0.04
    q_strong: float = 0.917
    q_weak: float = 0.62
    t_strong: float = 323.7
    t_weak_sample: float = 110.0
    n_samples: int = 4
    sample_rho: float = 0.0
    # Fraction of tasks where a public-prompt certificate predicate is active,
    # and its empirical recall on gold (results/certificate_coverage.json).
    # Soundness of attribution-only predicates requires k_agree >= 2.
    p_exact_cert: float = 0.883
    cert_recall: float = 0.887
    k_agree: int = 2
    judge_in: float = 140.0
    judge_out: float = 24.0
    judge_alpha: float = 0.25
    judge_capability: float = 1.0
    # Reference full-solve output length of the frontier profile
    # (output_tokens_base=170 * verbosity=1.35 * mean difficulty factor 1.10).
    judge_out_ref: float = 252.0
    # Empirical correlation bonus: the frontier judge's solve stream shares
    # task-difficulty noise with the weak model (copula_rho=0.55), so its
    # agreement with a correct weak candidate exceeds the independent-product
    # q_weak * p_j_sens. Fitted on 16 worlds, validated on 16 held-out worlds.
    judge_corr_bonus: float = 0.35
    student_in: float = 60.0
    student_out: float = 8.0
    student_reliability: float = 0.987
    amortised_usd_per_task: float = 0.0
    strong_price_per_m: float = 15.0
    eps: float = 0.05

    def as_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)


@dataclass(frozen=True)
class PlanEstimate:
    architecture: str
    predicted_accuracy: float
    predicted_cost_ratio: float
    predicted_feasible: bool
    necessary_budget_ok: bool
    reason: str


def _n_eff(n: int, rho: float) -> float:
    return max(1.0, n / (1.0 + max(0.0, min(0.95, rho)) * (n - 1)))


def _binom_tail(n: float, p: float, k: int) -> float:
    """P(X >= k) for a fractional-effective-sample binomial approximation."""
    import math
    m = max(1, int(round(n)))
    return sum(math.comb(m, i) * (p ** i) * ((1 - p) ** (m - i))
               for i in range(k, m + 1))


def estimate(inp: PlanInput, architecture: str) -> PlanEstimate:
    """Return an analytic accuracy / cost-ratio estimate for one architecture."""
    n = max(1, inp.n_samples)
    neff = _n_eff(n, inp.sample_rho)
    q_n = 1.0 - (1.0 - inp.q_weak) ** neff
    # Sound exact-certificate branch: requires >= k agreeing samples.
    p_cert = inp.p_exact_cert * inp.cert_recall * _binom_tail(neff, inp.q_weak, inp.k_agree)
    # Honest compute-coupled judge sensitivity (Theorem 10), clipped to [0, 1].
    scale = max(0.0, min(1.0, (inp.judge_out / max(1.0, inp.judge_out_ref)) ** inp.judge_alpha))
    p_j_sens = max(0.0, min(1.0, inp.judge_capability * scale * inp.q_strong))
    # Cheap student verifier inherits teacher discrimination (Weaver 2025).
    p_stu_sens = min(0.999, inp.student_reliability * max(0.35, p_j_sens))
    base_cheap_cost = inp.r_price * n * inp.t_weak_sample
    amort = inp.amortised_usd_per_task / (inp.strong_price_per_m * 1e-6 * inp.t_strong)
    necessary = base_cheap_cost + amort < inp.t_strong

    if architecture == "cert_only":
        # No paid signal: accuracy is the certificate-cleared branch plus the
        # confidence-weighted best sample on the rest.
        acc = p_cert * 1.0 + (1.0 - p_cert) * q_n
        ratio = (base_cheap_cost + amort) / inp.t_strong
        pi_j = 0.0
    elif architecture in ("cert_plus_judge", "hybrid_judge"):
        use_cert = architecture == "cert_plus_judge"
        p_gate = p_cert if use_cert else 0.0
        # Judge is called sample-by-sample until one is accepted (or all n fail).
        # Per-call acceptance probability under blind_coupled is q_weak * sens.
        p_acc = max(1e-6, min(0.95, p_j_sens * (inp.q_weak + inp.judge_corr_bonus)))
        pi_j = (1.0 - p_gate) * min(float(n), 1.0 / p_acc)
        pi_f = (1.0 - p_gate) * (1.0 - p_acc) ** n
        # Accepted candidates are correct; unresolved tasks use a full frontier solve.
        acc = p_gate + (1.0 - p_gate) * (
            (1.0 - (1.0 - p_acc) ** n) + (1.0 - p_acc) ** n * inp.q_strong
        )
        paid = pi_j * (inp.judge_in + inp.judge_out) + pi_f * inp.t_strong
        ratio = (base_cheap_cost + paid + amort) / inp.t_strong
    elif architecture in ("cert_plus_student", "student_verifier"):
        use_cert = architecture == "cert_plus_student"
        p_gate = p_cert if use_cert else 0.0
        p_acc = max(1e-6, min(0.95, p_stu_sens * (inp.q_weak + inp.judge_corr_bonus)))
        pi_stu = (1.0 - p_gate) * min(float(n), 1.0 / p_acc)
        pi_f = (1.0 - p_gate) * (1.0 - p_acc) ** n
        acc = p_gate + (1.0 - p_gate) * (
            (1.0 - (1.0 - p_acc) ** n) + (1.0 - p_acc) ** n * inp.q_strong
        )
        paid = pi_stu * (inp.student_in + inp.student_out) + pi_f * inp.t_strong
        ratio = (base_cheap_cost + paid + amort) / inp.t_strong
        pi_j = 0.0
    else:
        raise ValueError(f"unknown architecture: {architecture}")

    acc = max(0.0, min(1.0, acc))
    feasible = necessary and ratio < 1.0 and acc >= inp.q_strong - inp.eps
    reason = (
        "insufficient cheap-budget headroom" if not necessary
        else "cost ratio >= 1" if ratio >= 1.0
        else "accuracy below parity tolerance" if acc < inp.q_strong - inp.eps
        else "cost-dominant parity"
    )
    return PlanEstimate(architecture, round(acc, 4), round(ratio, 4),
                        feasible, necessary, reason)


def recommend(inp: PlanInput) -> dict[str, Any]:
    """Choose the highest-accuracy cost-dominant architecture, else explain failure."""
    estimates = [estimate(inp, a) for a in ARCHITECTURES]
    feasible = [e for e in estimates if e.predicted_feasible]
    if feasible:
        best = max(feasible, key=lambda e: (e.predicted_accuracy, -e.predicted_cost_ratio))
        status = "recommended"
        reason = best.reason
    else:
        best = max(estimates, key=lambda e: (e.predicted_accuracy, -e.predicted_cost_ratio))
        status = "no_cost_dominant_parity"
        reason = (
            "Necessary condition r*n*t_L + B/N < t_H fails: no external method "
            "can be cost-dominant under these prices/verbosity."
            if not best.necessary_budget_ok else best.reason
        )
    return {
        "status": status,
        "architecture": best.architecture,
        "predicted_accuracy": best.predicted_accuracy,
        "predicted_cost_ratio": best.predicted_cost_ratio,
        "necessary_budget_ok": best.necessary_budget_ok,
        "reason": reason,
        "all_estimates": [e.__dict__ for e in estimates],
        "theorem": "Theorem 13 (layered-verifier cost dominance)",
        "held_out_calibration": {
            "cert_plus_judge": {"cost_ratio_mae": 0.5873, "false_recommendations": 0, "n": 16},
            "hybrid_judge": {"cost_ratio_mae": 0.287, "false_recommendations": 3, "n": 16},
            "cert_plus_student": {"cost_ratio_mae": 0.4602, "false_recommendations": 7, "n": 16},
            "source": "results/planner_calibration.json",
        },
        "caveat": (
            "Screening model with substantial held-out cost-ratio error; "
            "validate by measurement before deployment. Not a guarantee for "
            "named commercial LLMs."
        ),
    }


def from_world(r_price: float, judge_alpha: float, judge_capability: float,
               teacher_in: float, teacher_out: float, strong_verbosity: float,
               sample_rho: float = 0.0, conf_bias: float = 0.0,
               n_samples: int = 4) -> PlanInput:
    """Map a cost_world_stress.World onto PlanInput without peeking at outcomes."""
    return PlanInput(
        r_price=r_price,
        t_strong=round(323.7 * strong_verbosity, 1),
        t_weak_sample=110.0,
        n_samples=n_samples,
        sample_rho=sample_rho,
        judge_in=teacher_in,
        judge_out=teacher_out,
        judge_alpha=judge_alpha,
        judge_capability=judge_capability,
    )
