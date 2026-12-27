# Sixth-order audit: weak-error detectability and the real-API control loop

> Anti-overclaim section. This order asks a question our previous five orders
> could not answer: *what if weak-model errors are not equally checkable?*
> It also closes the real-API single-model pilot honestly rather than treating
> "protocol compliance" as evidence of a weak/frontier cost advantage.

---

## 1. Motivation and construct

Zhou et al. (ICLR 2026, arXiv:2509.17995) show that errors made by weaker
models differ substantially in **detectability** by a stronger verifier.
Our simulator previously encoded only `difficulty` and `externalizable`, so a
short frontier judge enjoyed a constant solve probability on every wrong
candidate. That silently assumes all wrong answers are equally easy to refute.

We added an environment-side latent `Task.detectability ∈ [0, 1]` in
`src/frugal/types.py` and propagated `detectability_weight` into the judge
metadata of `OnlineTeacherVerify`, `DistilledVerifierDistill`, `HybridDistill`,
`CertFirstDistill`, `CostAwareRouter` and `RobustCostRouter`. In
`src/frugal/providers/simulated.py`:

```python
det_w = float(meta.get("detectability_weight", 0.0))
if det_w > 0.0:
    det = float(getattr(task, "detectability", 0.5))
    p_judge *= max(0.05, (1.0 - det_w) + det_w * det)
judge_solved = u < p_judge
```

When `detectability` is low, the selective `blind_coupled` judge abstains more
often, so more tasks reach the full frontier fallback: accuracy is protected by
escalation, but cost rises. This isolates the *economic* price of
hard-to-verify errors.

`experiments/detectability_stress.py` (`make detectability-stress`) sweeps
`detectability ∈ {0.00, 0.25, 0.50, 0.75, 1.00, heterogeneous, 0.00_hostile}`
over 15 seeds; `heterogeneous` sets `detectability = max(0.05, 1 - difficulty)`;
`0.00_hostile` additionally applies zero prompt-only compliance
(`boost_scale=0`) and weak-confidence miscalibration (`bias=0.20`).

---

## 2. Evidence (`results/detectability_stress.json`)

Accuracy / cost ratio relative to `direct_strong` (0.8800 / 1.000×);
`ok` = seeds meeting both parity (≤5pp gap) and cost dominance (<1×).

| detectability | `cost_router` | `robust_no_consensus` | `cert_first_distill` | `distilled_verifier_distill` | `hybrid_distill` |
|---|---|---|---|---|---|
| 0.00 | 0.9767 @ 0.235× (15/15) | 0.9544 @ 0.537× (15/15) | 0.9556 @ 0.582× (15/15) | 0.8933 @ 1.471× (0/15) | 0.8956 @ 2.247× (0/15) |
| 0.25 | 0.9767 @ 0.230× (15/15) | 0.9567 @ 0.498× (15/15) | 0.9622 @ 0.507× (15/15) | 0.9278 @ 1.173× (0/15) | 0.9311 @ 1.711× (0/15) |
| 0.50 | 0.9767 @ 0.218× (15/15) | 0.9600 @ 0.455× (15/15) | 0.9678 @ 0.428× (15/15) | 0.9555 @ 0.905× (15/15) | 0.9600 @ 1.230× (0/15) |
| 0.75 | 0.9789 @ 0.206× (15/15) | 0.9633 @ 0.419× (15/15) | 0.9800 @ 0.353× (15/15) | 0.9744 @ 0.733× (15/15) | 0.9800 @ 0.925× (12/15) |
| 1.00 | 0.9789 @ 0.202× (15/15) | 0.9667 @ 0.387× (15/15) | 0.9822 @ 0.314× (15/15) | 0.9855 @ 0.623× (15/15) | 0.9900 @ 0.742× (15/15) |
| heterogeneous | 0.9767 @ 0.227× (15/15) | 0.9600 @ 0.473× (15/15) | 0.9633 @ 0.462× (15/15) | 0.9456 @ 0.969× (10/15) | 0.9522 @ 1.328× (0/15) |
| **0.00_hostile** | **0.8844 @ 0.974× (10/15)** | 0.9067 @ 1.119× (0/15) | 0.9067 @ 1.248× (0/15) | 0.8844 @ 1.517× (0/15) | 0.8844 @ 2.351× (0/15) |

**Load-bearing findings**

1. **Judge-dependent architectures fail first.** At `det=0.00`, both
   `distilled_verifier_distill` (0/15) and `hybrid_distill` (0/15) lose cost
   dominance; at `det=0.50` the student verifier recovers 15/15 while
   `hybrid_distill` stays 0/15. The boundary is governed by how often the
   verifier must abstain and buy a full frontier solve.
2. **Certificate-first is detectability-robust in benign conditions** (15/15
   from det=0.00 to 1.00), because exact certificates and `k`-sample agreement
   never query the judge's detectability channel — but it degrades to 1.248×
   under the hostile combination.
3. **The hostile regime is the real boundary.** When zero compliance,
   miscalibration and undetectable errors coincide, *every* method except
   `cost_router` loses cost dominance outright; `cost_router` itself falls to
   10/15 at 0.974×, i.e. right at the parity line. This is not a victory: it
   means the margin that looked like 0.202× in the fifth order was purchased
   by a calibrated weak consensus rung that the hostile regime disables.
4. **Meta-critique of our own experiment**: `detectability` is an exogenous
   latent parameter, not measured from real question semantics or named model
   pairs. It quantifies the *economic sensitivity* to hard-to-verify errors,
   in the spirit of Zhou et al., not an empirical estimate of any real
   model's detectability curve.

---

## 3. Real-API single-model pilot (`results/real_cert_first_pilot.json`)

`experiments/real_cert_first_pilot.py --limit 10` (`make real-cert-pilot`)
completed on the anonymous Pollinations endpoint (`openai-fast` /
Nemotron 3.5 Lightning). Ten tasks, one model used in both arms.

| Metric | Value |
|---|---|
| `direct_accuracy` | 0.80 |
| `cert_first_accuracy` | 0.80 |
| `mean_direct_tokens` | 153.7 |
| `mean_cert_first_tokens` | 345.4 (2.25× direct) |
| `certificate_accept_rate` | 0.80 |
| `judge_call_rate` | 0.20 |
| `judge_compliance_rate` | 1.00 (2/2 strict JSON verdicts) |

**What it validates**: certificate parsers on real model text, strict
JSON-schema judge compliance (4/4 on the earlier probe, 2/2 here), and
once-only real usage accounting.

**What it falsifies / fails to show**:

* On both tasks where direct failed (`t062` gold `156`, direct `178`; `t064`
  gold `495`, direct `<495>`), certificates rejected both samples and the
  judge returned `REJECT` — **2/2 correct refusals**. But the recovery answer
  was also wrong (`29`; `<495>`), so **0/2 recoveries**. Accuracy is therefore
  identical to direct (0.80) while spending 2.25× tokens.
* `t064` also exposes exact-match grading fragility: `<495>` vs `495` is a
  formatting wrapper, not necessarily a reasoning failure.
* One anonymous model in both arms cannot establish a weak/frontier advantage.
  With `/models` currently returning exactly one anonymous model and no user
  API credentials in this environment, **all quantitative weak/frontier
  advantage claims remain simulation-derived**.

---

## 4. Critique of our own critique

One could argue that `0.00_hostile` is an unfair stacked worst case and that
we should discard it. We explicitly do **not**: the point of a falsification
regime is that it is allowed to be stacked, because real deployments can
simultaneously face uncalibrated weak confidence, non-compliant outputs and
hard-to-verify errors. Conversely, one could argue that `detectability` is too
cruel to the judge because even a frontier model can usually spot a wrong
answer. That is also true, and is exactly why `det=0.50` and `det=1.00` are
reported alongside `det=0.00`: the honest conclusion is a **phase boundary**,
not a universal win or a universal failure.

**Sixth-order verdict**: cost-dominated external distillation is robust when
at least one of (a) exact certificates cover the task, (b) weak confidence is
calibrated, or (c) errors are detectable by a short judge. It loses cost
dominance when all three fail simultaneously. The real API pilot validates
the control loop but provides **zero** evidence of accuracy or cost advantage.
