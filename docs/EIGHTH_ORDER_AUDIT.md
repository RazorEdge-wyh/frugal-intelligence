# Eighth-order audit: correlated samples and stable misconceptions

> This order attacks the cheapest surviving mechanism in the architecture —
> weak `k`-sample self-agreement — and finds the most serious construct
> validity failure in our own simulator and controller.

---

## 1. Why this attack matters

Orders 5–7 left `CostAwareRouter`'s consensus rung (`agree_min=2`) as the main
reason cost dominance held at 0.12–0.23×. But every previous experiment used
`sample_rho=0` and attempt-distinct wrong-answer generation:
`_distractor` appends `#attempt` for multiple-choice letters and hashes
`gold + str(attempt)` for non-numeric answers. Thus two independent failures
almost never produce the *same* wrong string, making agreement a de facto
correctness detector. Real small models do not enjoy this luxury: a stable
misconception or deterministic arithmetic slip can reproduce the **same wrong
answer** across temperatures.

We added `ExperimentConfig.systematic_error` / `SimulatedProvider.systematic_error`
with a deterministic `_stable_distractor(task)` shared by all attempts on a
task, and swept `sample_rho ∈ {0, .25, .5, .75, 1}` plus
`systematic_error = 0.8` across three cohorts (benchmark, attribution-only,
20 fresh OOD certificate-free tasks) and benign/hostile conditions
(`experiments/correlation_phase.py`, `make correlation-phase`).

---

## 2. Evidence (`results/correlation_phase.json`)

### 2.1 Pure sample correlation (`systematic_error=0`)

| Cohort / condition | `cost_router` ρ=0 → ρ=1 | `cert_first_distill` ρ=0 → ρ=1 |
|---|---|---|
| benchmark, benign | 0.9767 @ 0.218× → 0.9744 @ 0.256× (15/15 both) | 0.9589 @ 0.535× → 0.9378 @ 0.627× (15/15 both) |
| benchmark, hostile | 0.8844 @ 0.927× (12/15) → 0.8711 @ 0.951× (11/15) | 0/15 both |
| attribution-only, benign | 0.9844 @ 0.137× → 0.9767 @ 0.205× (15/15 both) | 15/15 both |
| OOD cert-free, benign | 0.8100 @ 1.032× (6/15) → 0.8467 @ 1.012× (6/15) | 0/15 both |

Pure correlation raises cost modestly but does **not** collapse the router:
when correlated attempts all fail, they also tend to return different wrong
strings, so agreement declines and the router escalates.

### 2.2 Stable misconception (`systematic_error=0.8`) — the actual collapse

| Cohort / condition | `cost_router` | `cert_first_distill` | `robust_no_consensus` | `direct_strong` |
|---|---|---|---|---|
| benchmark, systematic, ρ=0.50 | 0.9455 @ 0.184× (15/15) | 0.9544 @ 0.582× (15/15) | 15/15 | ~0.88 |
| benchmark, systematic, ρ=1.00 | 0.9289 @ 0.193× (15/15) | 0.9378 @ 0.627× (15/15) | 15/15 | ~0.88 |
| **benchmark, systematic_hostile, ρ=0.50** | **0.7245 @ 0.705× (0/15)** | 0.8911 @ 1.377× (0/15) | 0/15 | ~0.88 |
| **attribution_only, systematic_hostile, ρ=0.50** | **0.6967 @ 0.699× (0/15)** | 0.8611 @ 1.424× (0/15) | 3/15 | ~0.86 |
| **OOD cert-free, systematic, ρ=0.50** | **0.3433 @ 0.284× (0/15)** *(pre-repair)* | 0.4667 @ 0.662× (0/15) | 0/15 | 0.8067 |
| **OOD cert-free, systematic_hostile, ρ=0.50** | **0.3133 @ 0.301× (0/15)** *(pre-repair)* | 0.4167 @ 0.632× (0/15) | 0/15 | 0.8067 |

**Interpretation (pre-repair).** With a stable misconception, `k`-sample
agreement became a *confident false-accept engine*: the same wrong answer
passed the agreement rung on every attempt, so the router never bought a judge
or frontier fallback and spent only 0.28–0.30× while losing 45–49 percentage
points of accuracy. On the benchmark mix, exact certificates protected most
tasks in benign conditions (15/15), but under the hostile combination the
consensus rung still dragged `cost_router` to 0/15 @ 0.705×.

**Ninth-order root cause and repair.** The catastrophic false accept was *not*
only the raw consensus rung: `use_type_cert=True` allowed the `type` predicate
(year / numeric / person) to act as sole accept evidence. A numeric
misconception `gold ± Δ` passes a numeric-type check, so `cert_min_agree`
cleared the stable wrong answer cheaply. After restricting accept evidence to
`ACCEPT_PREDICATE_KINDS` (arithmetic, format, grounding, grounding_strict),
all deterministic results were regenerated and the OOD cert-free systematic
cohort became **0.8133 @ 1.595× (0/15)** for `cost_router` — accuracy restored
to frontier level (0.8067) at above-frontier cost. The pre-repair numbers are
retained above as evidence of the construct failure, and Theorem 15's
$P_{\mathrm{FA}}$ bound now explicitly excludes `type` from $C$.

This is a **construct-level correction to our own earlier results**: the
consensus gate was never sound by itself; it was implicitly relying on
attempt-distinct distractors *and* an over-strong type predicate. Any real
deployment must measure the wrong-answer collision rate $q$ on its own cheap
tier before enabling consensus-based early exit.

---

## 3. Meta-critique of the critique

`systematic_error=0.8` is intentionally harsh: it means 80% of tasks have a
single deterministic misconception shared by all samples, which is closer to
a greedy deterministic small model than to a temperature-sampled one. For
models with high sampling diversity, $q$ is lower and consensus is safer.
Conversely, **greedy decoding at temperature 0 with `n_samples>1` is
literally the $q=1$ case**, so any pipeline that "diversifies" by repeating a
near-deterministic weak model is exactly the regime that fails here. Both
sides of the critique are therefore real.

---

## 4. Eighth-order verdict

Consensus is safe **only when paired with a soundness gate** (exact
certificate, or attribution predicate + strict grounding) or when the
empirical wrong-answer collision rate $q$ is measured and low. On
certificate-free traffic with stable misconceptions, disabling consensus is
mandatory; see Theorem 15 in `docs/THEORY.md` and the coverage-gated
controller in `docs/NINTH_ORDER_AUDIT.md` (if present).
