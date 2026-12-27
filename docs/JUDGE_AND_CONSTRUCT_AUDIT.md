# Second-order audit of external distillation

> **Third-order correction (2026-12-26).** §1–§7 below remain a faithful record
> of the second-order round, but `blind_short` was subsequently found to be a
> **latent-oracle gate** (its acceptance probability is still conditioned on
> `is_correct`, invariant to judge compute exponent α). All cost numbers below
> were regenerated after the batched-sampling refactor (`blind_compare` =
> 2.177×, `blind_short` = 0.798× / 0.454× `per_card`). The genuinely gold-free
> `blind_coupled` judge, deterministic certificates, cheap student verifier,
> and real constrained-output probe are documented in
> [`THIRD_ORDER_AUDIT.md`](THIRD_ORDER_AUDIT.md) and Theorems 10–12 of
> [`THEORY.md`](THEORY.md).

This document records the falsification round that followed the initial
cost-dominated result in [`EXTERNAL_DISTILLATION.md`](EXTERNAL_DISTILLATION.md).
The initial result claimed 0.983 accuracy at 0.644× frontier cost.  Auditing
the judge itself exposed a **ground-truth leak** that made the original verdict
undeployable, and auditing the offline bank exposed an **arbitrary build-cost
convention**.  Everything below is mechanistic-simulation evidence.

---

## 1. The leak (J0)

`SimulatedProvider.verify()` originally computed

```python
is_correct = self._extract_answer(candidate) == task.answer
verdict = rng.random() < sens if is_correct else rng.random() > spec
```

even in `teacher=True` mode.  A deployed frontier judge **never sees
`task.answer`**; it must either solve the problem itself or rely on a
deterministic verifier.  The leak was not caught by the earlier seven
meta-audits because they only perturbed `reliability` and token cost, not the
information available to the judge.

Three judge protocols are now implemented and behaviourally distinguished by
`tests/test_external_distillation.py::test_blind_judges_do_not_read_ground_truth`
(setting `judge_capability=0` forces both blind modes to reject everything,
while the leaky mode still accepts ~50% of correct candidates):

| Judge mode | Reads gold answer? | Sensitivity | Specificity | Hybrid accuracy | All-in cost × frontier | Cost-dominant |
|---|---|---:|---:|---:|---:|---|
| `oracle_leaky` (legacy) | **yes — undeployable** | 0.900 | 0.867 | 0.983 | 0.644 | upper bound only |
| `blind_short` (optimistic) | no | 0.667 | 0.900 | 0.983 | 0.728 | yes (per_prompt build) |
| `blind_compare` (honest solve-and-compare) | no | 0.750 | 0.883 | 0.983 | **2.107** | **no** |

**Consequence.** The honest "judge solves independently, then compares"
protocol costs **more than direct frontier generation** (2.107×), because it
pays for many weak samples *plus* a full frontier solve per rejected candidate.
Cost dominance survives only when the judge emits a short verdict without
re-solving — which is economically attractive precisely because it is
*assuming* the judge can discriminate without paying for reasoning.

`blind_short` remains optimistic: its latent `judge_solved` draw is independent
of the 24 output tokens actually emitted.  Sections 2 and 3 price out that
optimism explicitly.

---

## 2. Judge capability and input-length breaking points (J1, V3, F3)

The judge's effective capability is now an explicit parameter
`judge_capability` (probability of independently solving the item relative to
the frontier) and its input footprint is `teacher_input_tokens`.

| Short-judge capability | 1.0 | 0.8 | 0.6 | 0.4 | 0.2 | 0.0 |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid accuracy | 0.983 | 0.983 | 0.967 | 0.983 | 0.967 | 0.917 |
| Cost × frontier | 0.728 | 0.796 | 0.957 | **1.228** | **1.854** | **2.737** |

Cost dominance collapses once short-judge capability drops below ~0.6.  With
the more defensible `per_card` build cost, the collapse moves to ~0.4.

The **two-dimensional feasibility map** (`results/distillation_fair_baseline.json`,
15 cells) is the sharpest boundary:

| Weak price ratio r \ judge input | 140 | 280 | 420 | 560 |
|---|---:|---:|---:|---:|
| 0.03 | ✓ 0.398 | ✓ 0.607 | ✓ 0.815 | ✗ 1.024 |
| 0.08 | ✓ 0.437 | ✓ 0.645 | ✓ 0.854 | ✗ 1.062 |
| 0.15 | ✓ 0.491 | ✓ 0.699 | ✓ 0.908 | ✗ 1.116 |
| 0.30 | ✓ 0.607 | ✓ 0.815 | ✗ 1.024 | ✗ 1.232 |
| 0.50 | ✓ 0.761 | ✓ 0.970 | ✗ 1.178 | ✗ 1.387 |

**Interpretation.** If a real judge must read full candidate reasoning traces
(`t_in ≥ 560` tokens), cost dominance fails at every price ratio tested,
because the frontier-priced judge input alone exceeds the entire cost of a
direct frontier answer.  Short verdicts work only on tasks where the candidate
can be presented compactly (short answer + short rubric).

Difficulty-dependent judge decay (`judge_difficulty_decay`) degrades accuracy
from 0.983 to 0.917–0.983 while cost remains ≤ 0.947× under `per_card`; this
particular attack is **survived** in this world model.

---

## 3. Construct validity of the offline teacher bank (V1, V2)

`DistillateBank.build` charged 60 teacher demonstrations (10,399 tokens,
$0.06920) to produce **four hand-authored generic protocol cards** (162
tokens).  The teacher's generated text was discarded; the cards' capability
boosts were hand-set in `CARD_SPECS`.  This is a modelling shortcut, not a
trained teacher-to-student distillation pipeline, and must be disclosed.

* **Attribution (V1).** With the EXO bundle held on, `distill_quality`
  1.0 → 0.0 drops `offline_distill` accuracy 0.883 → 0.833, matching the
  no-bank control (0.833).  The cards contribute a genuine **+5.0pp**,
  but they also add **0.353×** frontier cost under `per_prompt` build.
* **Build accounting (V2).** Charging one teacher call per distinct card
  (`per_card`: 681 tokens, $0.00458) instead of per prompt raises no accuracy
  difference (0.983 in both) but lowers hybrid cost from **0.728× to 0.401×**.
  The main experiment retains `per_prompt` as the conservative default; the
  fair-baseline and construct-validity experiments report both.

**Honest statement.** This repository models the *cost structure and control
logic* of external distillation.  It does not demonstrate that a teacher's
generated artefacts were learned from its outputs.

---

## 4. Correlated sampling, price ratio and fair frontier baselines (J2, J3, F1, F2, F4)

* **Correlated weak samples (J2).** With `sample_rho` 0 → 1, hybrid accuracy
  falls 0.983 → 0.900 while cost ratio rises 0.728 → 0.818.  Best-of-N is
  eroded but does not collapse, because the teacher judge filters wrong
  candidates.
* **Price ratio (J3).** Cost dominance holds up to r ≈ 0.30 (0.934×) and
  fails at r ≥ 0.50 (1.088×) under `oracle_leaky` build; with `per_card` it
  holds to r = 0.50 (0.761×).  Cheap-tier price ratio is a first-class
  feasibility parameter, not a footnote.
* **Sample count (J3).** n = 1 → 2 gives 0.950 → 0.983; n ≥ 4 saturates.
  Brute-force sampling is not the lever; the judge is.
* **Fair frontier baseline (F1).** Giving the frontier the same external
  bundle (`strong_exo`) yields 0.917 @ 321.3t, 0.857× cost — cheaper than
  direct frontier generation, but still dominated by `hybrid_distill`
  (0.983 @ 0.401×).  The strong baseline is now optimised on both quality
  and cost axes.
* **Externalisability strata (F2).** High stratum (n=36): hybrid 1.000 vs
  strong 0.889 at 0.367×; low stratum (n=24): 0.958 vs 0.958 at 0.449×.
  On the hard, low-externalisability stratum distillation buys **cost
  savings at equal accuracy**, not an accuracy gain — which is consistent
  with Proposition 3.
* **15 seeds under the most defensible accounting (`per_card` +
  `blind_short`):** 0.960 vs strong 0.880, cost **0.384×**, **15/15**
  feasible.  This is the strongest surviving form of the result, and it
  explicitly depends on the short-judge assumption.

---

## 5. Theorem 9 refined

The initial statement used $T_J$ as the per-call judge token count.  The
correct quantity is the **expected** frontier-priced judge and fallback token
expenditure per task, $\bar T_J = \mathbb{E}[\#\text{judge calls}]\cdot(t_{in}+t_{out}) + \mathbb{E}[\#\text{fallbacks}]\cdot T_H$.

As $r\to0$ (V4), the measured cost ratio converges to **0.3748**, which is
strictly below $t_{in}+t_{out}=164$ over $T_H=323.7$ (= 0.507) because not
every task triggers a judge call or a fallback.  This confirms the qualitative
theorem — frontier-priced signals cannot be diluted by $r$ — while correcting
the quantitative coefficient.  The true hard floor is $\bar T_J/T_H$, not
$(t_{in}+t_{out})/T_H$.

---

## 6. Zero-judge deployable ceiling and the confidence-calibration tradeoff

`ToolOracleDistill` is the strictest leak-free system: **no frontier judge ever
sees a candidate**.  It uses only the deterministic calculator (28% of test
items have an extractable expression) and weak self-confidence for routing,
with a frontier fallback below a confidence threshold.

| Method | Accuracy | Tokens | All-in cost × frontier | Strong calls |
|---|---:|---:|---:|---:|
| `direct_strong` | 0.917 | 323.7 | 1.000 | 0% |
| `offline_distill` | 0.883 | 291.1 | 0.040 | 0% |
| `tool_oracle_distill` (calibrated confidence) | **0.983** | 984.1 | **0.167** | 8% |
| `hybrid_distill` (`blind_short`, `per_card`) | **0.983** | 725.1 | 0.401 | 0% |

With calibrated confidence, the zero-judge system is both cheaper and more
accurate than any judge-based method.  **That advantage is an assumption, not
a result.**  Real small models are often overconfident.  Perturbing weak
confidence (`weak_confidence_bias=0.20`, `confidence_noise=0.25`) over 15
seeds:

| Method | Mean accuracy vs strong | Mean cost × | Feasible seeds |
|---|---:|---:|---:|
| `tool_oracle_distill` (no judge) | 0.8456 vs 0.8800 | 0.079 | **8/15** |
| `hybrid_distill` (`blind_short`) | **0.9600 vs 0.8800** | 0.384 | **15/15** |

**Design principle.** Confidence routing is extremely cheap but fragile to
miscalibration; a short frontier judge is more expensive yet, because it does
not rely on the weak model's self-assessment, it absorbs the miscalibration
risk.  When the cheap tier is poorly calibrated, budget should go to the
frontier's short verdict rather than to more weak samples plus self-scoring.

**Can confidence cheaply gate the judge?** `AdaptiveJudgeDistill` tests this
directly (accept best sample above a confidence threshold, call `blind_short`
only below it).  Under `bias=0.20`, `noise=0.25`, 15 seeds (threshold 0.80):

| Method | Mean accuracy | Mean cost × | Feasible seeds |
|---|---:|---:|---:|
| `tool_oracle_distill` (no judge) | 0.8456 | 0.079 | 8/15 |
| `adaptive_judge_distill` (confidence-gated judge) | 0.8011 | 0.096 | **6/15** |
| `hybrid_distill` (unconditional `blind_short`) | **0.9600** | 0.384 | **15/15** |

Overconfidence suppresses judge calls (5% at threshold 0.80), so gating the
judge on weak confidence **inherits the very miscalibration it was meant to
avoid**.  Only threshold 1.01 (always judge) recovers 0.983 accuracy, at
0.450× cost — worse than unconditional `hybrid_distill` (0.401×).  This is a
structural, not a tuning, failure: if the cheap tier's self-score is
unreliable, it cannot be trusted to decide when to buy a reliable signal.

---

## 7. Real-API short-judge probe (negative qualitative evidence)

`experiments/real_judge_probe.py` (`make judge-probe`) sent 4 short
ACCEPT/REJECT verdict requests to the anonymous Pollinations endpoint, two
with the gold answer and two with a distractor.  Result
(`results/real_judge_probe.json`):

* **Protocol compliance 0/4.** The model ignored the verifier contract and
  answered the question directly (`FINAL ANSWER: APOLLO 11`, etc.).
  Sensitivity/specificity are therefore **undefined**, not 0/1.
* Mean real input 62.8 tokens, output 19.2 tokens — cheap, but not a verdict.

This is a small, single-model probe and does **not** refute a frontier model
explicitly trained or constrained to act as a verifier.  It does show that the
simulator's `blind_short` assumption — a 24-token, discriminative verdict from
an unadapted model — is **not free in practice**, echoing the Humains-Junior
finding (L-12) that prompt-only protocol compliance on small models was not
significant (p=0.08).  Combined with §2's input-length boundary, this is the
main reason the cost-dominated result remains conditional on deploying a
*verifier-adapted* frontier model.

---

## 8. Reproduce

```bash
make judge-audit       # results/judge_leakage_audit.json
make construct-audit   # results/distillation_construct_validity.json
make fair-baseline     # results/distillation_fair_baseline.json
make deployable        # results/deployable_ceiling.json
make judge-probe       # results/real_judge_probe.json (real API, rate-limited)
```
