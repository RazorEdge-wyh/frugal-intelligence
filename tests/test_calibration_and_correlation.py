"""Regression tests for the two simulator bugs found by repeated auditing.

Bug 1: ``u = 0.55*u_common + 0.45*u_model`` is not Uniform(0,1), so empirical
       accuracy exceeded the intended latent p.  Fixed with a Gaussian copula.
Bug 2: the ``common`` noise stream hashed ``model_id`` and the runner used
       ``seed+1`` for strong, so ``copula_rho`` never induced weak/strong error
       correlation.  Fixed by sharing the seed and stripping ``model_id`` from
       the shared stream.
"""

from __future__ import annotations

import math

from frugal.accounting import TokenLedger
from frugal.eval.runner import ExperimentConfig
from frugal.providers.simulated import SimulatedProvider
from frugal.types import Task


def pearson_corr(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0


def _task(i: int) -> Task:
    return Task(
        id=f"cal-{i}",
        prompt="test",
        answer="1",
        difficulty=0.3 + 0.4 * ((i % 7) / 6.0),
        externalizable=0.5,
        requires={"reasoning": 0.5},
    )


def test_marginal_calibration_is_uniform():
    cfg = ExperimentConfig()
    provider = SimulatedProvider(cfg.weak_profile, seed=cfg.seed)
    tasks = [_task(i) for i in range(400)]
    expected = []
    realized = []
    for i, t in enumerate(tasks):
        p = provider.probability(t)
        expected.append(p)
        # Vary attempt to get independent draws at the same latent p.
        resp = provider.generate(t.prompt, TokenLedger(), task=t, meta={"attempt": i})
        realized.append(float(resp.meta["correct"]))
    mean_p = sum(expected) / len(expected)
    mean_r = sum(realized) / len(realized)
    assert abs(mean_p - mean_r) < 0.03, (mean_p, mean_r)


def test_copula_rho_produces_real_error_correlation():
    cfg = ExperimentConfig()
    tasks = [_task(i) for i in range(600)]
    correlations = {}
    for rho in (0.0, 0.55, 0.95):
        # Both tiers share the seed, exactly as ExperimentRunner now does.
        w = SimulatedProvider(cfg.weak_profile, seed=cfg.seed, copula_rho=rho)
        s = SimulatedProvider(cfg.strong_profile, seed=cfg.seed, copula_rho=rho)
        wc, sc = [], []
        for t in tasks:
            wc.append(float(w.generate(t.prompt, TokenLedger(), task=t).meta["correct"]))
            sc.append(float(s.generate(t.prompt, TokenLedger(), task=t).meta["correct"]))
        correlations[rho] = pearson_corr(wc, sc)
    # Binary correctness correlation is bounded by the marginal gap
    # (p_L ~ 0.55 vs p_H ~ 0.94): at least p_H - p_L of pairs are (0, 1),
    # so even latent u correlation 0.95 caps the phi coefficient near 0.3.
    assert abs(correlations[0.0]) < 0.15, correlations
    assert correlations[0.95] > 0.20, correlations
    assert correlations[0.95] > correlations[0.0] + 0.15, correlations
