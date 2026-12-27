# Ninth-order audit: coverage-gated consensus and the `type`-certificate repair

> Eighth-order stress found a catastrophic false-accept channel. The first
> constructive fix (coverage-gated consensus) was insufficient; the actual
> root cause was a construct error in how we classified answer-type predicates.
> Both attempts and their measured effects are recorded here.

---

## 1. Attempt 1: `CoverageGatedRouter`

We added `CoverageGatedRouter` (`src/frugal/methods/cost_router.py`, 23rd
registered method) which disables the raw weak-consensus rung (rung 3) unless
`any_cert_applicable` is true for the task. On cleaner regimes it costs a
little more (benchmark clean 0.9733 @ 0.295× vs `cost_router` 0.9767 @ 0.218×,
both 15/15) and on attribution-only traffic it is identical (0.9844 @ 0.137×).
But on OOD certificate-free tasks with stable misconceptions it changed
**nothing** (0.3433 @ 0.284× for both). That result falsified the hypothesis
that rung 3 was the sole culprit.

---

## 2. Root cause: `type` was acting as an accept gate

`CostAwareRouter` and `CertFirstDistill` set `use_type_cert=True`, and treated
*any* non-vacuous certificate conjunction as sufficient to clear a candidate.
`check_type_consistency` only checks the **answer type** (year / numeric /
person). On the OOD `open_reasoning` word problems, `_stable_distractor`
produces `gold ± Δ`, which is numeric and therefore passes the numeric-type
predicate. All four weak samples return the same wrong number, so
`cert_min_agree` cleared it and the router exited at rung 2 with 0.28× cost
and 0.34 accuracy.

This also corrects a fourth-order taxonomy statement: the earlier white-box
audit reported 0/23 breaks for "public answer-type predicates" only because
its attacker generated wrong answers of a different type. A type predicate is
a **consistency filter**, not an exact certificate.

**Repair** (`src/frugal/certificates.py`):

```python
ACCEPT_PREDICATE_KINDS = frozenset(
    {"arithmetic", "format", "grounding", "grounding_strict"}
)

def sound_predicate_present(certs: list[Certificate]) -> bool:
    return any(c.kind in ACCEPT_PREDICATE_KINDS for c in certs)

def clears_sound_certificates(certs: list[Certificate]) -> bool:
    return sound_predicate_present(certs) and all(c.passed for c in certs)
```

Both `CostAwareRouter` and `CertFirstDistill` now use
`clears_sound_certificates` for their accept gates and
`sound_predicate_present` for coverage gating. All 44 deterministic
experiments were regenerated on the repaired code (`results/*.json`);
real-API result files were left untouched.

---

## 3. Evidence after repair (`results/coverage_gated_defence.json`, `results/correlation_phase.json`)

| Cohort / condition | `cost_router` (post-repair) | `coverage_gated_router` | `cert_first_distill` | `direct_strong` |
|---|---|---|---|---|
| benchmark clean | 0.9767 @ 0.218× (15/15) | 0.9733 @ 0.295× (15/15) | 0.9589 @ 0.535× (15/15) | 0.8800 |
| benchmark systematic_hostile | 0.7245 @ 0.705× (0/15) | 0.7555 @ 0.822× (1/15) | 0.8911 @ 1.377× (0/15) | 0.8600 |
| attribution clean | 0.9844 @ 0.137× (15/15) | 0.9844 @ 0.137× (15/15) | 0.9600 @ 0.536× (15/15) | 0.8633 |
| attribution systematic_hostile | 0.6967 @ 0.699× (0/15) | 0.6967 @ 0.699× (0/15) | 0.8611 @ 1.424× (0/15) | 0.8422 |
| OOD cert-free clean | 0.8233 @ 1.516× (0/15) | 0.8233 @ 1.516× (0/15) | 0.8433 @ 1.604× (0/15) | 0.8067 |
| **OOD cert-free systematic** | **0.8133 @ 1.595× (0/15)** | **0.8133 @ 1.595× (0/15)** | 0.8267 @ 1.618× (0/15) | 0.8067 |

**Key reading.** The repair eliminates the 46pp catastrophic accuracy loss on
OOD cert-free systematic traffic (0.3433 → 0.8133, matching frontier 0.8067),
but the cost rises from 0.284× to **1.595×**: once the false-accept shortcut
is closed, there is no cheap signal left on $\mathcal{X}_0$, so the controller
must pay for the frontier. `coverage_gated_router` adds a small benefit only
on `benchmark_systematic_hostile` (0.7555 @ 0.822×, 1/15 vs 0.7245 @ 0.705×,
0/15); on all other cells it ties `cost_router`.

Other regenerated values that moved: `cost_router` OOD 15-seed **0.9433 @
0.5615× (15/15)** (was 0.9393 @ 0.481×); `cert_first_distill` OOD
**0.9493 @ 0.6806× (15/15)** (was 0.9440 @ 0.601×); seventh-order
`ood_none_only` **0.8233 @ 1.516× (0/15)** (was 0.8100 @ 1.032×, 6/15).
Fifth-order TEST 0.9789 @ 0.2015× (15/15), combined worst-case 1/15,
sixth-order detectability stress, white-box certificate defence
(0.980 @ 0.328×, 15/15), cluster bootstrap and real pricing were unchanged.

---

## 4. Critique of the critique

One might argue that the ninth-order repair simply makes the controller
consistently expensive on hard traffic, so it "wins" by giving up on cost
dominance. That is correct, and it is the intended honesty: a cheap false
accept is not a solution. The complementary objection is that `type`
predicates *are* useful when the cheap tier's errors are mostly out-of-type;
we therefore keep them as rejection filters inside the conjunction, only
forbidding them from being sole accept evidence.

**Ninth-order verdict.** The final architecture has three explicit soundness
boundaries: (i) exact certificates as accept gates, (ii) attribution
predicates plus $k$-agreement, (iii) no cheap accept on $\mathcal{X}_0$ when
wrong-answer collision rate $q$ can be high. Cost dominance is a property of
the *instrumented* traffic share $1-\pi_0$, not of the weak model alone.
