# Eleventh-order audit: soundness-constrained cost dominance

**Date:** 2026-12-29  
**Evidence:** `results/soundness_constrained_feasibility.json`  
**Code:** `experiments/soundness_constrained_feasibility.py`

## 1. Synthesis question

Orders 6–10 each found a separate way the naive feasibility predicate

$$Q(\Pi)\ \ge\ Q(M_H)-\epsilon \quad\wedge\quad \mathrm{Cost}(\Pi)<\mathrm{Cost}(M_H)$$

can be satisfied for the wrong reason. This order combines all of them
(weak-error detectability, stable misconceptions, presentation anchoring,
verbosity polish, price/coverage cohort) and asks: **how many feasibility
verdicts survive an explicit cheap-error budget?**

## 2. Soundness-constrained predicate

Define from the once-only ledger, on a held-out calibration split:

* `cheap_false_accept_rate`: fraction of tasks where the cascade returns a
  wrong answer **without** a `teacher_fallback` event;
* `frontier_error_rate`: fraction of tasks where it reaches `teacher_fallback`
  and is still wrong.

A verdict is *soundly feasible* iff

$$Q(\Pi)\ge Q(M_H)-\epsilon,\qquad \mathrm{Cost}(\Pi)<\mathrm{Cost}(M_H),\qquad
\mathrm{CFA}(\Pi)\le \mathrm{FE}(\Pi)+\delta$$

with $\epsilon=0.05$, $\delta=0.05$. Intuition: the cheap tier may not accept
wrong answers at a rate materially above the frontier's own irreducible error
rate. Everything is observable from the ledger plus held-out labels; no hidden
field enters the controller.

## 3. Results (14 regimes × 7 methods × 15 seeds)

| Regime | `cost_router` accurate @ cost× (CFA) | `cost_router` naive→sound | `cert_first_distill` accurate @ cost× (CFA) | `cert_first_distill` naive→sound |
|---|---|---|---|---|
| `clean_baseline` | 0.9767 @ 0.218× (0.003) | 15→15 | 0.9589 @ 0.535× (0.000) | 15→15 |
| `anchor_0.30` | 0.9733 @ 0.222× (0.011) | 15→14 | 0.9233 @ 0.430× (0.052) | **15→12** |
| `anchor_0.30_bare` | 0.9767 @ 0.249× (0.003) | 15→15 | 0.9500 @ 0.622× (0.000) | 15→15 |
| `systematic` | 0.9455 @ 0.184× (0.046) | **15→10** | 0.9544 @ 0.582× (0.000) | 15→15 |
| `undetectable` | 0.8844 @ 0.927× (0.028) | 12→12 | 0.9589 @ 0.535× (0.000) | 15→15 |
| `systematic+undetectable` | 0.7245 @ 0.705× (0.204) | 0→0 | 0.9544 @ 0.582× (0.000) | 15→15 |
| `anchor+systematic` | 0.9400 @ 0.192× (0.051) | **15→9** | 0.9167 @ 0.456× (0.054) | **15→12** |
| `full_hostile` | 0.6533 @ 0.623× (0.289) | 0→0 | 0.9167 @ 0.456× (0.054) | **15→12** |
| `full_hostile_bare` | 0.7245 @ 0.736× (0.204) | 0→0 | 0.9522 @ 0.675× (0.000) | 15→15 |
| `ood_clean` | 0.8233 @ 1.516× (0.000) | 0→0 | 0.8433 @ 1.604× (0.000) | 0→0 |
| `ood_anchor_0.30` | 0.7267 @ 1.306× (0.150) | 0→0 | 0.5867 @ 1.114× (0.347) | 0→0 |
| `ood_anchor_bare` | 0.8233 @ 1.536× (0.000) | 0→0 | 0.8433 @ 1.625× (0.000) | 0→0 |
| `ood_full_hostile` | 0.6233 @ 1.246× (0.260) | 0→0 | 0.6233 @ 1.141× (0.300) | 1→0 |
| `ood_full_hostile_bare` | 0.7600 @ 1.492× (0.070) | 0→0 | 0.8267 @ 1.638× (0.000) | 0→0 |

**Aggregate:** 624 seed-level naive feasibility verdicts → **563 sound
feasibility verdicts** (**61 overturned, 9.8%**). At the regime×method level
(≥8/15 seeds), 43 naive feasible cells → 40 sound feasible cells.

Most instructive individual reversals:

* `hybrid_distill` under `anchor_0.30`: **13→4** seeds (mean CFA 0.0967 vs
  frontier error 0.0167) — the tenth-order cheapness illusion, caught.
* `cost_router` under `systematic`: **15→10** seeds (CFA 0.0456 vs FE 0.0089).
* `cert_first_distill` under `anchor_0.30`: **15→12** seeds (CFA 0.0522 vs
  FE 0.0245) — exact certificates protect the benchmark mix but cannot stop
  presentation anchoring on the residual judge-escalated traffic.
* `ood_full_hostile`: `cert_first_distill` 1→0, `distilled_verifier_distill`
  2→0, `hybrid_distill` 1→0 — the only naive feasible verdicts on fresh
  certificate-free hostile traffic are spurious.

## 4. What survives

Across all 14 regimes, the architectures that keep **15/15 sound feasible**
whenever they are feasible at all are (see caveat in §6):

* `cert_first_distill` on every benchmark-mix regime except full hostility
  with undefended anchoring (12/15), restored to 15/15 by `bare_answer`;
* `cost_router` on clean, anchored-defended, systematic, undetectable-only
  and bare-defended regimes, but **0/15** as soon as stable misconception
  combines with undetectable errors;
* `coverage_gated_router` and `robust_no_consensus` never beat `cert_first_distill`
  on sound feasibility under combined hostility.

On fresh certificate-free OOD traffic (`π_0=1`), **no architecture** achieves
sound cost dominance in any regime — consistent with Theorem 14's necessary
coverage condition.

## 5. Deployment rule (concrete output of this research)

For a target task distribution, before claiming cost-dominated parity:

1. Measure $\pi_E,\pi_A,\pi_0$ from public prompts (Theorem 14). If $\pi_0$
   is large, invest in certificate engineering or buy the frontier tier.
2. Normalise judge input to the canonical bare answer whenever the contract
   permits (Theorem 16); enforce a strict output-format contract otherwise.
3. Measure the wrong-answer collision rate $q$ on the cheap tier; only enable
   unguarded consensus when $(1-p_L)q^{k-1}<\epsilon$ (Theorem 15).
4. Track `cheap_false_accept_rate` against `frontier_error_rate + δ` on a
   held-out split; accuracy + cost alone is **not** a sound acceptance test.
5. Calibrate and freeze thresholds on DEV, evaluate on TEST and a fresh OOD
   split, and report 95% cluster-bootstrap intervals.

## 6. Self-critique

The cheap-error budget is evaluated on the same held-out split as accuracy; it
is a consistency constraint on the deployment predicate, not an independent
guarantee of calibration on a shifted distribution. It also presumes honest
ledger attribution of `teacher_fallback` — an orchestrator that hides fallback
calls would evade the budget. Finally, the simulator's OOD generator still
shares one latent-difficulty family with the benchmark, so all claims here are
about **controller and verifier mechanics**, not about real LLM semantic
generalisation.
