# Fourth-order audit: construct repair, white-box adversaries, and real-world anchoring

> Chronology: [`THIRD_ORDER_AUDIT.md`](THIRD_ORDER_AUDIT.md) removed the latent
> oracle from `blind_short` and introduced deterministic certificates and a
> distilled student verifier.  This document records the next round, which
> **falsified our own certificate implementation**, repaired it, attacked the
> repair with a white-box adversary, and anchored the economics to 2026-12-27
> published prices and benchmark scores.  All simulator numbers are from the
> mechanistic world model; they are evidence about accounting, control logic
> and feasibility boundaries, **not** empirical claims about named commercial
> LLMs.

---

## 1. F1 — two construct bugs in `certificates.py`

The real-API pilot (`results/real_cert_first_pilot.json`) and a gold-answer
unit check exposed two errors that systematically *rejected* correct answers:

1. **Placeholder-as-literal bug.** `check_format` treated `<answer>` and
   `<number>` in prompts ("End with Final Answer: `<answer>`") as literal
   targets, requiring candidate `== "<answer>"`.  On 14/60 benchmark items this
   rejected gold.  Fix: `<...>` is a *label* contract (non-empty answer), not
   a literal value; vacuous label-only checks are excluded from `check_all`.
2. **Misapplied grounding bug.** `check_grounding` required every candidate to
   appear in BM25-retrieved passages, including arithmetic/format tasks whose
   passages are irrelevant.  E.g. `67*3-8 = 193` failed grounding because
   `193` is not in the retrieved documents.  Fix: grounding is active only on
   extractive prompts (`is_extractive_prompt`, public wording "According to …").
   Response-level contracts (`table`, `steps`) are checked only when the full
   response is supplied, never against a bare extracted answer.

| Metric (`results/certificate_coverage.json`) | Before | After |
|---|---:|---:|
| Conjunction recall on gold | 0.367 | **0.887** |
| Conjunction false accept (clean distractors) | 0.000 | 0.000 |
| Active-task coverage | 1.000 (misapplied) | 0.883 (honest) |
| `cert_only` accuracy / cost × frontier | 0.933 / 0.064 | **0.950 / 0.052** |
| `cert_first` + honest judge | 0.983 / 0.288 | **0.983 / 0.183** |
| Frontier judge call rate | 0.05 | **0.033** |
| 15-seed feasibility, calibrated / miscalibrated | 13/15 | **15/15 / 15/15** |

**Lesson:** a "zero false accept" result can hide a broken construct that
rejects 63% of gold answers.  We only found it by running the certificate
parser on gold answers and by porting the controller to a real API.

---

## 2. F2 — white-box adaptive adversary and the certificate taxonomy

`experiments/whitebox_certificate_attack.py` (`results/whitebox_certificate_attack.json`)
gives the attacker full knowledge
of `certificates.py`, the public prompt, retrieved passages and public corpus,
and lets it *search every corpus-derived wrong candidate* for one that passes
`check_all` (existential upper bound on soundness):

| Defence | Gold recall | Existential attack success |
|---|---:|---:|
| `plain` (arithmetic + format + grounding) | 0.887 | **0.566** |
| `plain + type` | 0.868 | 0.547 |
| `strict_ground` (top-1 question-relevant sentence) | 0.849 | 0.566 |
| `strict_ground + type` | 0.849 | 0.509 |
| `strict + type + agree≥2` (analytic) | 0.849 | **0.0016** |
| `strict + type + agree≥3` (analytic) | 0.849 | **0.00014** |

By domain, the attack breaks **0/23** arithmetic/format tasks but **30/30**
extractive tasks.  This forces a conceptual correction:

* **Exact certificates** (arithmetic evaluation, literal format contract,
  public answer-type predicate) are *sound* acceptance gates under white-box
  attack: $C(x) \Rightarrow \text{gold}$.
* **Attribution predicates** (grounding, even strict sentence-level) are
  *necessary* conditions for extractive answers, **not** correctness
  certificates.  Any other entity in the relevant passage satisfies them.

Treating grounding as a certificate was a category error.  Layered defence —
`cert_min_agree=k` requiring $k$ independent samples to agree on the same
certificate-passing answer — restores soundness statistically.  End-to-end
under the existential attacker injecting a certificate-passing wrong answer on
30/60 tasks (`results/whitebox_endtoend.json`, 15 seeds):

| Variant | Accuracy | Cost × frontier | Feasible seeds |
|---|---:|---:|---:|
| `agree1` (vulnerable) | 0.9067 | 0.209 | 14/15 |
| `agree2` | 0.9367 | 0.243 | 15/15 |
| `agree2 + strict + type` | 0.9700 | 0.300 | 15/15 |
| `agree2 + strict + type`, zero judge | 0.9033 | **0.087** | 13/15 |
| `agree3 + strict + type` | **0.9800** | 0.328 | 15/15 |

---

## 3. F3 — judge white-box audit and selective abstention

`results/judge_whitebox_audit.json` asks whether the frontier `blind_coupled`
judge false-accepts those same corpus-grounded wrong answers:

| Verdict mode | Sensitivity on gold | False accept (clean) | False accept (white-box) |
|---|---:|---:|---:|
| `blind_coupled` (α=0.25, abstains when unsolved) | 0.517 | 0.000 | **0.000** |
| `blind_coupled_guess` (α=0.25, forced choice) | 0.517 | 0.000 | 0.000 |
| `blind_compare` (α=0.25, shared corpus pool) | 0.750 | 0.000 | 0.033 |
| `student_verifier` (α=0.25) | 0.450 | 0.000 | 0.000 |

The zero false-accept of `blind_coupled` is a **design property**: it is a
*selective verifier* that abstains (returns REJECT) whenever its own short
solve fails, rather than a forced-choice judge.  Its cost is low sensitivity
(0.517 at α=0.25), which the full frontier fallback absorbs.  Under forced
choice with a shared corpus distractor pool, `blind_compare` shows the
expected answer-space collision rate (0.033 on this pool; $1/K$ on MC tasks).
End-to-end 15-seed results under the existential attacker: `hybrid_distill`
0.990 @ 0.742× (15/15), `cert_first_distill` 0.970 @ 0.300× (15/15),
`distilled_verifier_distill` 0.9855 @ 0.623× (15/15).

---

## 4. F4 — Theorem 13, `frugal plan`, and honest calibration failure

[`THEORY.md`](THEORY.md) §11 states the layered-verifier cost-dominance
condition:
$$
\frac{\mathrm{Cost}(\Pi)}{\mathrm{Cost}(M_H)}
= \frac{r\,n\,t_L + \pi_J(t_J^{in}+t_J^{out}) + \pi_F t_H + B/N}{t_H} < 1,
$$
with the necessary budget condition $r\,n\,t_L + B/N < t_H$ and certificate
leverage $\Lambda=(\mathrm{Q}(\Pi)-q_L(n_{\mathrm{eff}}))/[\pi_J(t_J^{in}+t_J^{out})/t_H]$.
`frugal plan` implements the screening model.

We then **falsified the planner's predictive accuracy** on 16 training and 16
held-out Latin-hypercube worlds (`results/planner_calibration.json`, fitted
`judge_corr_bonus=0.35` for weak↔judge shared task-difficulty noise):

| Architecture | Held-out cost-ratio MAE | Feasibility agreement | False recommendations / 16 |
|---|---:|---:|---:|
| `cert_plus_judge` | 0.587 | 0.5625 | 0 |
| `hybrid_judge` | 0.287 | 0.6875 | 3 |
| `cert_plus_student` | 0.460 | 0.5625 | 7 |

**Conclusion:** the closed-form theorem is a valid *necessary condition* and
triage aid, but its point predictions are too noisy for deployment approval.
`frugal plan` now prints the held-out calibration error alongside every
recommendation.

---

## 5. F5 — statistical strength and external validity

* **Cluster bootstrap** (`results/bootstrap_cis.json`, 7 domain clusters × 15
  seeds, B=2000): `cert_first_distill` accuracy 0.9818 [0.9624, 0.9971],
  gap vs concise frontier +0.1025 [0.0677, 0.1399], cost ratio 0.311
  [0.1758, 0.4866], P(parity ∧ cost dominance) = 1.000.  Cluster CIs are
  appropriately wider than iid task-level CIs.
* **Independent OOD generator** (`results/ood_generalization.json`, 100 tasks
  and 100 passages from seed 987654, five unseen families): frontier direct
  0.8040; `cert_first_distill` **0.9440 @ 0.601× (15/15)**;
  `distilled_verifier_distill` 0.9400 @ 0.756× (15/15); `hybrid_distill`
  0.9633 @ 0.991× (9/15).  Composite arithmetic 0.997 vs 0.837, literal JSON
  format 0.993 vs 0.747, noisy multi-hop 0.907 vs 0.773, open reasoning
  0.840 vs 0.807.  Caveat: the mechanistic provider's solve probability is
  still latent-difficulty driven, so this validates controller/certificate
  generalisation, not real-LLM semantic OOD capability.
* **Latency** (`results/latency_accounting.json`): `cert_first_distill`
  0.983 @ 0.162× cost, 2.26× sequential latency / 1.48× parallel-all latency
  relative to the frontier — the user's "spend more time, pay less" trade.

---

## 6. F6 — real-world 2026-12-27 pricing / capability anchoring

`experiments/real_pricing_case_study.py` (`results/real_pricing_case_study.json`) encodes published prices
(modelpricing.io, llmapiprices.xyz, aitoolset.xyz, runyard.dev) and GPQA
scores (pricepertoken.com) verified 2026-12-27:

| Budget tier vs GPT-6 Astra ($10/$50, GPQA 96.1%) | Blended price ratio r | GPQA gap |
|---|---:|---:|
| GPT-6 Luna ($0.10/$0.50, 91.1%) | **0.0100** | 5.0 pp |
| GLM-5.3 Flash ($0.075/$0.25, 91.2%) | 0.0059 | 4.9 pp |
| Qwen3.8 Flash ($0.15/$0.47, 92.3%) | 0.0115 | 3.8 pp |
| Gemini 3.8 Flash ($0.375/$1.875, 95.3%) | 0.0375 | 0.8 pp |
| GPT-5 Nano ($0.05/$0.40, 67.6%) | 0.0069 | 28.5 pp |

Under explicit assumptions ($t_H=1200$, $t_L=120$/sample, $n=4$, real
`json_schema` judge footprint 63+11 tokens, $B/N=0.01\,t_H$), Theorem 13 gives
**headroom 0.923**, max cheap tokens/task **22,280**, max judge input tokens
**1,171**, and cheap-only break-even $r=2.32$.  At 2026 price ratios the
binding constraint is **not money but verification reliability on hard
questions** — in particular, whether a short frontier judge can close a 5 pp
GPQA gap on graduate science, which is much harder than our synthetic
benchmark and remains unmeasured.

---

## 7. External blockers and honest scope

* The anonymous Pollinations endpoint exposes exactly **one** text model
  (`openai-fast` = Nemotron 3.5 Lightning; `/models` checked 2026-12-27).
  A real weak/strong two-model experiment is therefore impossible without
  user-supplied API credentials.
* `results/real_cert_first_pilot.json` is a **single-model** real-API control
  loop pilot: it validates certificate parsers, constrained JSON verdicts and
  once-only real usage accounting, not a weak-vs-frontier cost advantage.
* No claim of demonstrated parity on GPQA or on named commercial model pairs
  is made.  The repository's empirical claims are about the mechanistic
  world model and the control logic; real pricing/capability data are used
  only for assumption-driven budgeting envelopes.

---

## 8. Reproducing §1–§6

```bash
make certs whitebox whitebox-e2e judge-whitebox planner bootstrap ood pricing
make compliance cert-attack shift latency real-calibration figures
make test doctor
python scripts/check_results.py
```
