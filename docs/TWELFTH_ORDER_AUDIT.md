# Twelfth-order audit: open-ended judge defences under anchoring

**Date:** 2026-12-29  
**Evidence:** `results/open_ended_judge_defence.json`  
**Code:** `src/frugal/providers/simulated.py` (`judge_evidence_lock`,
`evidence_lock_tokens`), `src/frugal/methods/distillation.py`
(`_DistillBase.judge_accepts`, `judge_votes`), `experiments/open_ended_judge_defence.py`

## 1. Question

Tenth-order Theorem 16 recommended presentation-normalised judging
(`judge_bare_answer=True`) as a zero-cost repair for anchoring. That defence
requires a canonical short answer, which **open-ended tasks do not have**.
What can be done when the judge must see prose?

We evaluate two literature-grounded alternatives:

* **Evidence-lock / PROOF-BEFORE-PREFERENCE** (Tapwal et al.,
  arXiv:2605.23970): the judge emits its own answer before deciding, billed as
  `evidence_lock_tokens = 24` extra output tokens; in our protocol this sets
  effective anchoring $a=0$ while preserving the presentation text.
* **Two-vote judging** (`judge_votes = 2`): two independent judge draws on
  distinct RNG streams must both accept, reducing the anchored false-accept
  probability from $a$ to $a^2$ at 2× judge spend on escalated traffic.

Both are evaluated on the benchmark mix and 20 fresh certificate-free OOD
tasks with `weak_polish=1.6`, $\beta\in\{0,0.30\}$, 15 seeds, under the
Eleventh-order soundness budget $\mathrm{CFA}\le\mathrm{FE}+0.05$.

## 2. Results (sound-feasible seeds / 15)

| Cohort | $\beta$ | Defence | `cost_router` | `cert_first_distill` | `hybrid_distill` |
|---|---:|---|---|---|---|
| benchmark | 0.00 | raw | 0.9767 @ 0.238× (15) | 0.9589 @ 0.555× (15) | 0.9600 @ 1.260× (0) |
| benchmark | 0.30 | **raw** | 0.9733 @ 0.222× (14) | 0.9233 @ 0.430× (12) | **0.8867 @ 0.896× (4)** |
| benchmark | 0.30 | `bare_answer` | 0.9767 @ 0.249× (15) | 0.9500 @ **0.622×** (15) | 0.9344 @ 1.686× (0) |
| benchmark | 0.30 | `evidence_lock` | 0.9767 @ 0.245× (15) | **0.9589 @ 0.658×** (15) | 0.9600 @ 1.595× (0) |
| benchmark | 0.30 | `votes2` | 0.9756 @ 0.233× (15) | 0.9400 @ 0.727× (15) | 0.8867 @ 0.896× (4) |
| benchmark | 0.30 | `lock+votes2` | 0.9767 @ 0.251× (15) | 0.9467 @ 0.923× (12) | 0.9600 @ 1.595× (0) |
| OOD $\mathcal{X}_0$ | 0.30 | **raw** | 0.7267 @ 1.306× (0) | **0.5867 @ 1.114× (0)** | **0.5233 @ 1.159× (0)** |
| OOD $\mathcal{X}_0$ | 0.30 | `bare_answer` | 0.8233 @ 1.536× (0) | 0.8433 @ 1.625× (0) | 0.8600 @ 1.882× (0) |
| OOD $\mathcal{X}_0$ | 0.30 | `evidence_lock` | 0.8233 @ 1.612× (0) | 0.8433 @ 1.932× (0) | 0.8600 @ 2.316× (0) |
| OOD $\mathcal{X}_0$ | 0.30 | `votes2` | 0.7600 @ 1.439× (0) | 0.7967 @ 1.861× (0) | 0.5233 @ 1.159× (0) |
| OOD $\mathcal{X}_0$ | 0.30 | `lock+votes2` | 0.8167 @ 1.686× (0) | 0.8133 @ 2.243× (0) | 0.8600 @ 2.316× (0) |

## 3. Interpretation

1. **Evidence-lock is the exact open-ended counterpart of bare-answer
   normalisation.** At $\beta=0.30$ it reproduces the $\beta=0.00$ baselines
   on both cohorts (`cert_first_distill` 0.9589 benchmark, 0.8433 OOD),
   costing only the extra locked-answer tokens: 0.555×→0.658× on benchmark,
   1.625×→1.932× on OOD.
2. **Bare-answer remains strictly cheaper** where applicable (0.622× vs
   0.658× for `cert_first_distill` benchmark), so the defence hierarchy is
   `bare_answer` (0 cost) ≺ `evidence_lock` (+24 verdict tokens) ≺ `votes2`
   (2× judge calls).
3. **Vote averaging is a weaker, partial repair.** It lifts
   `cert_first_distill` to 15/15 sound seeds (0.9400 @ 0.727×) and
   `cost_router` to 15/15 (0.9756 @ 0.233×), but leaves `hybrid_distill`
   unchanged at 4/15 because `judge_votes` is wired only into
   `CertFirstDistill` and `CostAwareRouter` — an implementation gap we record
   rather than hiding.
4. **Over-defence has a real cost.** Combining `evidence_lock` with `votes2`
   pushes `cert_first_distill` on the clean/no-anchor benchmark down to
   12/15 sound seeds (0.9467 @ 0.923×): the extra judge spend crosses the
   cost-dominance line on harder seeds. Defences must be sized to the measured
   anchoring risk, not stacked blindly.
5. **No defence creates cost dominance on $\mathcal{X}_0$.** Even with
   perfect anchoring removal, all architectures remain above 1.0× on fresh
   certificate-free OOD traffic — Theorem 14's coverage condition dominates
   judge hygiene.

## 4. Self-critique

Evidence-lock is modelled as a clean intervention that zeroes the presentation
cue; a real judge asked to solve before judging could still anchor on its own
emitted answer, and two-vote independence is stronger than correlated judge
errors in practice. The `votes2` wiring gap across architectures is explicit
and affects only the `hybrid_distill` rows.
