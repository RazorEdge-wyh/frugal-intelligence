# External distillation under cost-dominated objectives

This document records the **second objective** studied in this repository,
introduced after the user clarified that the constraint is *total USD cost*,
not raw token count: a weak model may consume **more tokens and more time**
provided its unit price is lower, and the frontier model's intelligence is
transferred through **external distillation** rather than paid for on every
request.

> Scientific status: all numbers here come from the deterministic mechanistic
> simulator (`src/frugal/providers/simulated.py`).  They are reproducible
> evidence about *accounting, control logic and feasibility boundaries*, not
> empirical measurements of named real models.
>
> **Important revision (second- and third-order audits).** The main numbers
> below use the legacy `oracle_leaky` judge, which reads `task.answer` and is
> **not deployable**.  The second-order audit removed that leak; the third-order
> audit then found that `blind_short` still conditioned its verdict on
> `is_correct` (a latent-oracle gate).  All cost-dominated numbers below were
> regenerated after the batched-sampling refactor: honest solve-and-compare
> costs **2.177×** and fails; `blind_short` gives **0.798×** (0.454× under
> `per_card`); the fully gold-free `blind_coupled` judge survives only for
> compute exponent α≤0.25.  The strongest surviving mechanisms are
> `cert_first_distill` and `distilled_verifier_distill`.
> See [`JUDGE_AND_CONSTRUCT_AUDIT.md`](JUDGE_AND_CONSTRUCT_AUDIT.md),
> [`THIRD_ORDER_AUDIT.md`](THIRD_ORDER_AUDIT.md), and Theorems 10–12 in
> [`THEORY.md`](THEORY.md).

---

## 1. Two objective functions, two different answers

| Objective | Constraint | Result in this repository |
|---|---|---|
| **Token-dominated** (original task) | $T(\Pi\circ M_L) < T(M_H)$ | **Falsified** for the naive claim: fair, brevity-optimised frontier wins 15/15 seeds (`results/strong_baseline_audit.json`) |
| **Cost-dominated** (clarified task) | $\mathrm{Cost}(\Pi\circ M_L) < \mathrm{Cost}(M_H)$, $T$ unrestricted | **Feasible**: 15/15 seeds reach parity at 0.652× cost with 1.77× tokens (`results/external_distillation.json`) |

These are not contradictory.  The token-dominated test demands that the weak
system be *more token-efficient* than the frontier; the cost-dominated test
only demands that it be *cheaper*, which is a strictly weaker economic
requirement when $c_L \ll c_H$.

---

## 2. Theorem 9: the cost-dominated feasibility inequality

Let $c_L,c_H$ be the per-token prices of the cheap and frontier tiers,
$r=c_L/c_H$.  Let $T_H$ be the frontier's direct-answer token count.  Split
the scaffolded system's tokens into

* $T_L$: cheap-tier generation plus externally injected retrieval / skills /
  protocols / distillate cards, billed at $c_L$;
* $T_J$: **expected** frontier-priced judgement and fallback expenditure per
  task, i.e. $\mathbb{E}[\#\text{judge calls}]\cdot(t_{in}+t_{out}) +
  \mathbb{E}[\#\text{fallbacks}]\cdot T_H$, billed at $c_H$;
* $B$: one-off teacher build cost for reusable external artefacts, amortised
  over $N$ deployments.

Then

$$
\frac{\mathrm{Cost}(\Pi\circ M_L)}{\mathrm{Cost}(M_H)}
= r\,\frac{T_L}{T_H} + \frac{T_J + B/N}{T_H} < 1
\iff
T_L < \frac{T_H - T_J - B/N}{r},
$$

with the **hard necessary condition**

$$
T_J + B/N < T_H .
$$

**Corollaries.** As $r\to 0$, the cheap tier may spend up to $\sim T_H/r$
tokens, which is exactly the "more tokens and time, lower unit price" regime.
But $T_J$ and $B/N$ are billed at frontier prices and **cannot be diluted by
$r$**; this is why pure weak-model token scaling (long CoT, Best-of-N with no
teacher) is not a substitute for a teacher signal, and why an overly expensive
judge destroys the advantage (audit M7).

The quality half of the objective, $Q(\Pi\circ M_L)\ge Q(M_H)-\varepsilon$,
additionally requires that the teacher's judgement be **verifiable** on the
task distribution.  See §6.

---

## 3. Three external-distillation mechanisms

Implemented in `src/frugal/distillation.py` and `src/frugal/methods/distillation.py`:

1. **Offline teacher artefacts (`offline_distill`).**  The frontier teacher
   drafts solving protocols once on dev prompts (`DistillateBank.build`),
   charging its build cost to a separate ledger.  At deployment, cards are
   selected by public-prompt BM25 and injected into the weak executor; zero
   online teacher calls.  All-in cost = weak inference + $B/N$.
2. **Online short teacher judge (`online_teacher_verify`).**  The weak model
   samples $n$ candidates (more tokens, cheap), and the frontier model only
   emits a short accept/reject verdict at frontier prices.  This is the
   verification-asymmetry lever (Cobbe et al., 2021; Zheng et al., 2023).
3. **Hybrid (`hybrid_distill`).**  Offline cards + weak multi-sample + short
   judge + an optional frontier fallback if every candidate is rejected.
   Under a reliable judge the fallback rarely triggers, so hybrid coincides
   with (2) on the main seed; it diverges when the judge is degraded.

**Information boundary.** `DistillateBank.build` takes only public prompt
strings; it never stores task answers, latent capability requirements, or
support-document ids.  Only generic protocol cards are retained at inference.

**Accounting.** Strict token accounting (`TokenLedger.strict_tokens`) is
unchanged.  The dollar-denominated amortisation is carried separately in
`EvalResult.meta["amortized_usd"]` and `meta["cost_usd_allin"]`, and only
methods that actually consume a teacher card pay it.  This avoids polluting
the token invariant with a USD quantity.

---

## 4. Main results (`results/external_distillation.json`)

Test set $n=60$, main seed, bank built on 60 dev prompts at $B=\$0.06920$,
amortised over $N=60$ uses.  Price ratio $r=0.04$ (weak $0.10/0.30 vs
frontier $2.50/10.00 per M tokens).  Teacher judge = 140 input + 24 output
tokens (conservative: ~50% of a frontier generation, not a 12-token oracle).

| Method | Accuracy | Tokens | Token × frontier | All-in cost × frontier | Cost-dominant feasible |
|---|---:|---:|---:|---:|---|
| `direct_strong` | 0.917 | 323.7 | 1.00 | 1.000 | — |
| `exo` (frozen config) | 0.850 | 267.6 | 0.83 | 0.085 | no (gap 6.7pp) |
| `offline_distill` | 0.883 | 291.1 | 0.90 | 0.367 | **yes** |
| `online_teacher_verify` | 0.983 | 573.4 | 1.77 | 0.644 | **yes** |
| `hybrid_distill` | 0.983 | 573.4 | 1.77 | 0.644 | **yes** |

**15 seeds:** `online_teacher_verify` / `hybrid_distill` mean accuracy
**0.961** vs frontier **0.880** (−8.1pp *gap in the frontier's favour is
negative*, i.e. the distilled system wins by 8.1pp), mean cost ratio
**0.652**, **15/15 seeds** both ≥ frontier − 5pp and under frontier cost;
**0/15** under frontier *token* count.  This is the cleanest possible
illustration that the objective change is decisive.

### Amortisation curve ($N$)

| Uses $N$ | 1 | 10 | 60 | 600 | 6000 |
|---|---:|---:|---:|---:|---:|
| `offline_distill` cost × | 21.05 | 2.12 | 0.367 | 0.051 | 0.020 |
| `hybrid_distill` cost × | 21.33 | 2.40 | 0.644 | 0.328 | 0.297 |

Offline distillation is an **economies-of-scale** mechanism: at $N=1$ it is
20× more expensive than just calling the frontier; it only becomes attractive
after enough reuse.

### Price-ratio and sample-count sensitivity

* $r\in\{0.02,0.04,0.10,0.20,0.50\}$: cost ratio 0.635 → 0.926, feasible at
  every ratio; at $r=1.00$ (equal prices) cost ratio 1.229, **fails**.
* Weak samples $n=1\to16$: accuracy 0.967 → 0.983 (saturates by $n=2$),
  token ratio 1.63 → 1.77, cost ratio 0.802 → 0.644.  The teacher judge, not
  brute-force sampling, supplies most of the gain.

---

## 5. Seven meta-audits (questioning the favourable result)

| Audit | Attack | Outcome |
|---|---|---|
| M1 | Frontier also brevity-optimised (1.10/1.35) | Strong 0.917@276.0t; hybrid still 0.983 at 0.780× cost — **survives** |
| M2 | Only 25–50% of teacher cards available | `offline_distill` 0.883→0.833; teacher-judge path unchanged 0.983 — **survives** |
| M3 | Distillation quality 1.0→0.4 | `offline_distill` 0.883→0.850; teacher-judge unchanged — **survives** |
| M4 | Weak tier not cheap ($r\ge0.5$) | $r=0.50$ marginal (0.926×); $r=1.0$ **fails** |
| M5 | Weak protocol compliance 1.0→0.4 | teacher-judge 0.983→0.950, still ≥ 0.867 — **survives** |
| M6 | Teacher judge reliability 1.0→0.0 | 0.983 → 0.850; feasibility **collapses at 0.0** |
| M7 | Teacher judgement 2× / 4× more expensive | 2× → 0.916× (**survives**); 4× → 1.462× (**fails**) |

The two real breaking points are exactly the two terms in Theorem 9:
**frontier judge reliability** and **frontier judge cost**.

---

## 6. Construct validity: what the simulator is assuming

Be explicit about the strongest assumption in this line:

* The legacy `oracle_leaky` judge decides accept/reject by comparing a
  candidate with the latent gold answer (sensitivity 0.900, specificity 0.867).
  **This is ground-truth leakage and is not deployable.**  It is retained only
  as an upper bound.  Deployable blind judges (`blind_short`, `blind_compare`)
  and their breaking points are audited in
  [`JUDGE_AND_CONSTRUCT_AUDIT.md`](JUDGE_AND_CONSTRUCT_AUDIT.md).
* On such unverifiable tasks, a real frontier judge has no oracle access; its
  reliability degrades toward the quality of its own generation, which is
  precisely the M6 collapse regime.  Do not extrapolate the +8.1pp result to
  unverifiable distributions.
* Real-model confirmation is still missing: no paired weak/frontier API
  experiment has been completed (anonymous endpoint rate limits, see
  `docs/LIMITS.md`).

---

## 7. Reproduce

```bash
make distill        # experiments/external_distillation.py
```

Outputs `results/external_distillation.json`.  To run a real-model version,
supply `FRUGAL_BASE_URL` / `FRUGAL_API_KEY` and a weak/frontier provider pair
to `ExperimentConfig`; the same `DistillateBank` and `cost_usd_allin` fields
apply unchanged.
