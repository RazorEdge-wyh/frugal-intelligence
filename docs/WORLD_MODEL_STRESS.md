# World-Model Stress Test & Pre-Flight Validation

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

**Result (final calibrated world): 20/21 worlds under budget; 9/21 near parity
(≤5pp) AND under budget.**

A critical bug was found during this audit: the `common` noise stream hashed
`model_id` and the runner used `seed+1` for the strong tier, so `copula_rho`
never induced real weak↔strong error correlation. After fixing the shared
stream (`tests/test_calibration_and_correlation.py`), the baseline world became
harder for EXO and the near-parity rate dropped to 9/21.

### What is load-bearing

1. **Frontier verbosity / concision asymmetry.** At `strong_verbosity=1.0`,
   EXO consumes *more* tokens than the frontier (−2.3% saving). A frontier
   configured for brevity removes the token advantage entirely.
2. **Controller quality vs. world feasibility.** `experiments/feasibility_phase.py`
   shows an exact 0/1 knapsack oracle is feasible in **38/42** cells of the
   (capability gap, verbosity) grid, while prompt-only EXO is feasible in only
   **20/42**. The world rarely makes the strict inequality impossible; our
   controller is what fails to reach it.
3. **Error correlation is measurable but bounded.** With p_L≈0.55 and
   p_H≈0.94, even latent correlation ρ_u=0.95 caps the *binary* correctness
   correlation near 0.30. Measuring ρ on binary correctness is therefore a weak
   diagnostic (see below).

### Meta-critique of this stress test

Perturbing one parameter at a time ignores interactions. The world model
remains an IRT construction; real model pairs may violate its functional form
altogether. Its value is diagnostic: it names the measurable pre-flight
quantities that determine feasibility.

---

## Empirical validation of our own pre-flight test

`experiments/preflight_validation.py` takes the three proposed pre-flight
measurements on **dev** in each of the 21 worlds and scores their predictions
against the **test** outcome (`results/preflight_validation.json`):

| Decision rule | TP | FP | TN | FN | Accuracy |
|---|---:|---:|---:|---:|---:|
| `headroom_ok` → `under_budget` | 20 | 1 | 0 | 0 | **95.2%** |
| `rho >= 0.25` → `near_parity` | 8 | 11 | 1 | 1 | **42.9%** |
| combined → `success` | 8 | 11 | 1 | 1 | **42.9%** |

The token-headroom check works; the binary error-correlation criterion
**does not** discriminate parity for prompt-only EXO (11 false positives).
It is retained as a diagnostic of *task/model complementarity*, not as a
reliability guarantee.

### Revised pre-flight feasibility test for your own model pair

1. **Verbosity / scaffold headroom (validated).** Measure
   $T_H/T_L$ and $T_{\text{scaffold}}$ on dev. Necessary condition:
   $T_L + T_{\text{scaffold}} < T_H$. Include frontier concision in $T_H$:
   compare against the **best cheap frontier configuration**, not its default
   verbose mode.
2. **Error correlation (weak diagnostic).** Measure ρ of binary correctness
   on dev, but account for the marginal-gap ceiling: with very different
   base rates, high latent correlation still yields low binary ρ. Prefer
   measuring the *recoverable gap* $p_H(x)-p_L(x)$ on hard dev items and
   feeding it to a density router.
3. **Externalisability (structural).** If most tasks are novel abstraction
   with no tool/corpus anchor, no external scaffold will close the parametric
   gap.
4. **NEW — controller headroom.** Before concluding impossibility, compare
   your controller to the exact knapsack upper bound under the same token
   ceiling. If the oracle is feasible but your router is not, the fix is
   routing, not more scaffolding.
