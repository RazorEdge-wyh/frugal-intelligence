# World-Model Stress Test: Questioning the Simulator Itself

Attacks A1–A8 test the claim *inside* our simulator. This test
(`experiments/world_model_stress.py`, `results/world_model_stress.json`)
perturbs the simulator's **own generative assumptions** across 21 world models:

| Assumption | Values tested |
|---|---|
| `copula_rho` (error correlation weak↔strong) | 0.00, 0.25, 0.55 (baseline), 0.80, 0.95 |
| `eta_base` (strength of external information) | 0.15, 0.25, 0.40 (baseline), 0.85, 1.00 |
| `weakest_weight` (error propagation severity) | 0.00, 0.15, 0.35 (baseline), 0.60, 0.85 |
| `strong_verbosity` (frontier output length multiplier) | 1.00, 1.15, 1.35 (baseline), 1.55, 1.80 |
| `scale_diff` (difficulty sharpness) | 0.10, 0.16, 0.22 (baseline), 0.30, 0.40 |

**Result: 20/21 worlds under budget; 19/21 near parity (≤5pp) AND under budget.**

The two failures are the most informative rows in the whole repository:

| World | EXO | Frontier | Gap | Token saving | Budget? |
|---|---:|---:|---:|---:|:---:|
| `copula_rho=0.0` (independent errors) | 0.783 | 0.850 | +6.7pp | +15.1% | ✅ |
| `strong_verbosity=1.0` (frontier not verbose) | 0.817 | 0.767 | −5.0pp | **−5.1%** | ❌ |

### What this identifies as load-bearing

1. **Verbosity asymmetry.** The token advantage disappears when the frontier
   emits no more tokens than the weak model. The conclusion does *not* rest on
   the frontier being "dumber"; it rests on the frontier spending more tokens
   per query (overthinking / verbose reasoning), which external scaffolding
   helps the weak model avoid. A real frontier model configured in concise
   mode (or a non-reasoning model) removes this advantage.
2. **Error correlation.** When weak and strong errors are independent
   ($\rho=0$), the frontier succeeds on tasks the weak model cannot recover,
   and prompt-only triage (7% escalation) is too conservative. For
   $\rho\ge0.25$ the advantage reappears.

### Meta-critique of this stress test

Perturbing one parameter at a time ignores interactions — e.g.
`copula_rho=0.0` combined with `strong_verbosity=1.0` would be worse than
either alone. The world model remains an IRT construction; real model pairs
may violate its functional form altogether. Its value is diagnostic: it names
the two measurable pre-flight quantities that determine whether a real
weak/strong pair can satisfy the feasibility inequality.

### Pre-flight feasibility test for your own model pair

1. Measure the **verbosity ratio** $v_H/v_L = \mathbb{E}[T_H]/\mathbb{E}[T_L]$
   on dev. Save $T_{\text{scaffold}}$ from a small EXO pilot. A necessary
   condition is $T_L + T_{\text{scaffold}} < T_H$, i.e.
   $T_{\text{scaffold}}/T_L < v_H/v_L - 1$.
2. Measure the **error correlation** $\rho$ of weak vs. strong binary
   correctness on dev. If $\rho\approx0$, invest in a learned capability router
   (RouteLLM-style) rather than confidence-only escalation.
3. Measure the **externalisability** of your task distribution. If most tasks
   are novel abstraction with no tool/corpus anchor, no external scaffold will
   close the parametric gap.
