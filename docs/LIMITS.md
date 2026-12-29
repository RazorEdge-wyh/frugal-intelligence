# Limits, Failure Modes & Deployment Checklist

> An honest research artifact must document where it fails as carefully as
> where it succeeds. This file is the anti-overclaim section.

---

## 1. The headline claim and what actually survived

The original claim — *weak + EXO matches the frontier within 5pp at strictly
fewer tokens* — is **falsified in the baseline calibrated world** once two
simulator bugs are fixed and the frontier baseline is made fair:

* Bug 1: `common` noise hashed `model_id` and the runner used `seed+1` for the
  strong tier, so `copula_rho` was a no-op. Fixed with a shared noise stream;
  locked by `tests/test_calibration_and_correlation.py`.
* Bug 2: `Environment` was recreated per task, so `within_mean_budget()` never
  accumulated spend and degenerated into a per-task cap. Fixed with a
  persistent per-method environment.
* Fair baseline: the frontier is given the same prompt contract and a brevity
  setting, with **no** capability inflation.

Final measured state:

| Statement | Status |
|---|---|
| `EXO` beats weak baseline by >30pp at 17.3% fewer tokens than `direct_strong` | **Survives** |
| `EXO` within 5pp of `direct_strong` | **Fails** (+6.7pp main seed, +5.78pp ± 5.27pp over 15 seeds) |
| `EXO` beats `strong + protocol + concision` | **Fails** (0/15 seeds; 0.8089@267.6t vs 0.8800@248.7t) |
| Strict inequality is *structurally* impossible | **Fails** (oracle feasible in 38/42 phase cells) |
| A dev-trained Theorem-8 density router satisfies it vs unoptimised frontier | **Survives in expectation** (0.8374@266.4t vs 0.8512@276.0t) |

---

## 2. Where external scaffolding cannot close the gap

1. **Low-externalisability reasoning.** Novel abstraction, creative synthesis,
   long-horizon planning with many dependent decisions, and unindexed world
   knowledge have $\eta(x)\approx 0$. The low-externalisability stratum has
   only 5 tasks in our test split (too small to generalise). No prompt wording
   substitutes for missing internal capacity; the only lever is selective
   escalation, which costs frontier tokens.
2. **Concision-optimised frontier.** This is the single largest load-bearing
   assumption. When the frontier is allowed the same brevity protocol, it wins
   on both accuracy and tokens in our world model. A real deployment must
   compare against the *optimised* frontier, not a verbose default.
3. **Controller quality.** Oracle feasibility (38/42 cells) vs prompt-only EXO
   feasibility (20/42) shows that missing the inequality is often a routing
   failure, not a scaffolding failure. Dev-only threshold calibration is
   brittle to dev→test cost shift (our 3-fold margin 42.8t was too
   conservative; the SEM margin 13.9t selected a feasible operating point).
4. **Exact-match fragility on real models.** Scaffolded prompts change output
   style (citations, commentary, JSON wrappers). A real deployment must use a
   task-appropriate grader (semantic / unit test / schema validator), not raw
   string equality. See `results/real_smoke/`.
5. **Error propagation in weak chains.** Adding CoT steps to a weak model
   increases the number of opportunities for an early mistake to poison the
   trajectory. SMART's finding that errors concentrate at a few critical steps
   is why selective hinting beats uniform verbose CoT.
6. **Skill negative transfer.** Skills are not uniformly beneficial
   (ASSAY, WebDev-Skills-Bench). Trigger-based routing can activate a skill
   that hurts an easy query; causal masking is necessary as a library grows.
7. **Retrieval precision vs. coverage.** Adding more passages is not free and
   not always beneficial. Our `scale=2/4` sentence-splitting experiment
   *reduced* accuracy while reducing tokens because top-k slots were consumed
   by fragments from fewer distinct documents.
8. **Construct validity of evidence compression.** Sentence-level extraction
   was validated on an **atomic-fact corpus** (`anaphoric_sentence_fraction =
   0.0` in `results/evidence_compression.json`). Coreference-heavy or
   narrative documents would degrade extractive compression on real models;
   our simulator cannot model that loss of coherence.
9. **Format parsing fidelity is not measured.** The simulator treats encoding
   format as cost-only (accuracy invariant at full boost retention). The
   break-even retention sweep in `results/format_ablation.json` is a
   sensitivity analysis, not empirical evidence about real LLM parsing.
10. **Pre-flight error-correlation check is unreliable.** In 21 perturbed
    worlds, `rho >= 0.25` predicted parity at only 42.9% accuracy (11 false
    positives). Token headroom predicted budget success at 95.2%.
11. **Accounting dependence.** Attack A3 shows that under punitive
    double-counting of injected text, EXO exceeds the token budget by 9.4%.
    Correct accounting is defensible, but every result must state its
    counting convention.
12. **Protocol-compliance assumption (construct validity, added after the
    2026-12-26 literature audit).** Our simulator grants prompt-only scaffold
    boosts without behavioural fine-tuning. The primary inspiration for `EXO`,
    Humains-Junior (arXiv:2510.25933), reports the opposite: prompt-only
    scaffolding on the small model was **not significant (p = 0.08, +3.5pp)**;
    fine-tuning for protocol compliance alone added **0.0pp**; only the
    combination yielded **+17.7pp (p < 0.001)**. Thus `EXO`'s accuracy numbers
    presuppose a protocol-compliant weak executor and are **not** predictions
    for an arbitrary off-the-shelf weak model. See
    `docs/LITERATURE_AND_COMMUNITY_AUDIT.md` §2.
13. **Second-order falsification of our own audit instruments**
    (`results/deep_falsification.json`): a 7-domain cluster bootstrap gives a
    gap 95% CI of `[-0.050, +0.217]` (only 49.2% probability of ≤5pp parity);
    among 16 joint multi-parameter worlds only 8/16 stay under budget and 6/16
    meet both parity and budget; replacing the logistic IRT link with probit or
    clipped-linear changes accuracy by up to +8.3pp. Single-parameter world
    stress therefore understates joint fragility.
14. **Routing-estimator ceiling** (`results/router_rank_diagnostics.json`):
    even escalating in *true* $\rho$ order up to the concise frontier's token
    ceiling reaches expected accuracy 0.8128 vs frontier 0.8512 on test — a
    3.84pp gap. On this benchmark the strict token budget, not only estimator
    quality, binds.
15. **Ground-truth leakage in the original short judge (corrected)**
    (`docs/JUDGE_AND_CONSTRUCT_AUDIT.md`): the legacy `oracle_leaky` judge
    directly compared the candidate with `task.answer` before adding noise.
    This is **not deployable**.  Removing the leak gives three regimes:
    `blind_short` (0.728× cost, optimistic), `blind_compare` (2.107×, fails),
    and `oracle_leaky` (0.644×, upper bound only).  The surviving result
    depends on a short judge that can discriminate without re-solving.
16. **Amortisation and judge-cost sensitivity** (`results/external_distillation.json`):
    offline teacher artefacts cost 21× the frontier at $N=1$ use under
    `per_prompt` build and only break even near $N\approx30$–60; a teacher
    judge priced 4× higher raises all-in cost to 1.462× frontier.
17. **Judge input footprint and capability boundary**
    (`results/distillation_fair_baseline.json`, `results/judge_leakage_audit.json`):
    cost dominance fails at *every* tested price ratio when judge input reaches
    560 tokens (i.e. when the judge must read full candidate reasoning traces),
    and collapses when short-judge capability drops below ~0.4–0.6.  The
    feasible region is a joint constraint on $r$, judge input length, and
    judge capability — not a property of distillation alone.
18. **Offline bank is a template model, not learned distillation**
    (`results/distillation_construct_validity.json`): `CARD_SPECS` boosts are
    hand-authored world-model parameters and the 4 stored cards are fixed
    templates; teacher calls in `DistillateBank.build` are charged but their
    generated text is discarded.  `per_prompt` vs `per_card` build conventions
    change hybrid cost from 0.728× to 0.401× with identical accuracy.
    This repository models distillation *cost structure*, not a trained
    teacher-to-student artefact pipeline.
19. **Weak-confidence calibration** (`results/deployable_ceiling.json`):
    `tool_oracle_distill` reaches 0.983 @ 0.167× only because simulated weak
    confidence is nearly calibrated.  With overconfidence bias 0.20 and noise
    0.25 it drops to 8/15 feasible seeds, while `blind_short` holds 15/15.
    Real small-model confidence is typically poorly calibrated, so confidence
    routing alone is not a deployable substitute for a short judge.  Gating
    the short judge on weak confidence is worse still (6/15 feasible seeds),
    because overconfidence suppresses the judge calls that would have caught
    the error.
20. **Real short-judge protocol compliance** (`results/real_judge_probe.json`):
    a 4-call probe on the anonymous endpoint produced **0/4** ACCEPT/REJECT
    compliance — the model answered the question instead of judging, so
    sensitivity/specificity were undefined.  Combined with L-12
    (Humains-Junior's non-significant prompt-only compliance), this means
    `blind_short`'s cheap discriminative verdict presupposes a
    **verifier-adapted** frontier model, not an arbitrary off-the-shelf one.
    The probe is too small to quantify real judge accuracy.
21. **Latent-oracle gate in `blind_short` (corrected, third-order)**
    (`results/judge_compute_audit.json`): even after removing literal
    `task.answer` access, `blind_short`'s verdict probability was conditioned
    on `is_correct`. Its sensitivity is invariant to the judge's compute
    exponent (0.6667 at α=0 and α=1), while the honest `blind_coupled` judge
    drops 0.750 → 0.100. A genuinely gold-free short judge is feasible over 15
    seeds only for α≤0.25 (0.990 @ 0.742×); α=0.5 gives 2/15 and α≥0.75 gives
    0/15. Under 11 simultaneous world perturbations, honest judging survives
    **4/32** worlds (latent-oracle gate: 11/32).
22. **Sample-count theorem corrected**
    (`results/literature_anchored_audit.json`, L1): our first draft of Theorem
    10.2 claimed increasing weak samples $n$ can never help under honest
    judging. Falsified: at α=0.25, $n=1\to4$ improves cost from 0.815× to
    0.611× before rising to 0.680× at $n=10$; the corrected condition is
    $q(1-q)^n > C_J/C_F$ (marginal fallback saving vs marginal judge spend).
23. **Price-weighted verification ratio** (`results/literature_anchored_audit.json`,
    L1): at $r=0.04$, one frontier judge call costs **31.38×** one cheap weak
    sample (but only 0.203× a full frontier solve). Verification is *not*
    cheaper than weak generation; results depend on cross-tier price arbitrage,
    reconciling with Singhi et al. (COLM 2025), whose same-tier GenRM loses to
    self-consistency at low budgets.
24. **Certificate false acceptance is distractor-dependent**
    (`results/adversarial_certificate_attack.json`): the 0% false-accept rate
    in `certificate_coverage.json` used non-adversarial hash/numeric
    distractors. With corpus-grounded wrong answers, grounding false-accept
    rises to 7.0%; a type certificate has 0.778 false-accept on its 27 active
    items. Grounding certificates are sound only on extractive, low-collision
    answer spaces.
25. **Student verifier is a cost/reliability model, not trained weights**
    (`results/literature_anchored_audit.json`, L2): `VerifierBank` charges
    offline teacher labels and `DistilledVerifierDistill` uses a world-model
    correctness parameter $\kappa_s$, not a trained 400M cross-encoder. Its
    advantage appears only after traffic amortisation ($N\gtrsim300$); at
    $N=60$ the frontier judge is cheaper (0.438× vs 0.623×).
26. **Process-error blindness is unmeasured** (`results/literature_anchored_audit.json`,
    L3/L4): ProcessBench reports correct final answers hiding process errors at
    rates up to 51.8% on Omni-MATH. Our benchmark grades final answers only;
    a conservative capability discount fails cost dominance at $p_{proc}=0.518$
    (1.272×). Our distractor model also cannot reproduce Zhou et al.'s
    "weak-generator errors are easier to detect" finding (0.000 false accept
    for both weak- and strong-style distractors).
27. **Wall-clock time is a distinct axis** (`results/latency_accounting.json`):
    under an explicit throughput/overhead model, serialised multi-sample
    verification is 3.5–8.4× slower than a single frontier call even when it
    is cheaper. Parallel batching reduces this to 1.9–3.3× at ~0.06× extra
    cheap-tier cost; real HTTP/queueing latency is not measured.
28. **Real short-judge compliance is prompt-design sensitive**
    (`results/real_judge_probe_v2.json`): the earlier 0/4 compliance failure
    became 4/4 compliance and 4/4 correct verdicts under strict JSON schema at
    62.8 in + 11.0 out tokens. This reverses the earlier qualitative pessimism
    about short verdicts, but on only 2 paired tasks from one anonymous
    endpoint; α remains the binding constraint (`results/real_probe_calibration.json`).

---

## 3. Anti-patterns (observed directly in our ablations)

| Anti-pattern | Observed consequence |
|---|---|
| Escalate to strong whenever weak confidence is low | `cascade` uses 1.53× the frontier token budget |
| Stack all skills + retrieval + CoT + Best-of-N | Overhead tax violates the token constraint |
| Treat retrieved passage tokens as free | Understates cost; or double-counts and overstates cost |
| Exclude router / verifier calls from accounting | Overstates savings by 20–60% |
| Tune on test | Optimistic bias; dev-selected `top_k=1` lost ~5pp on test |
| Hard per-query token cap | Blocks the single expensive call that rescues a hard query |
| Assume "more documents" means duplicating or splitting text | Can reduce multi-hop coverage (`results/corpus_scaling.json`) |
| Give "prompt protocol" extra latent capabilities | Capability inflation; invalid baseline (fixed in `strong_baseline_audit.py`) |

---

## 4. What the simulator does *not* establish

The mechanistic simulator is a **hypothesis and accounting laboratory**. Its
capability vectors, token multipliers, and IRT parameters are calibrated to
published qualitative regularities, not fitted to a specific pair of real
models. Therefore:

* It does **not** prove that Qwen2.5-3B + EXO beats Qwen2.5-72B on MMLU.
* It does **not** prove that gpt-4o-mini + EXO matches gpt-4o on production
  traffic.
* It **does** prove that the controller logic, information boundary, and
  once-only accounting are internally consistent, deterministic, and capable
  of expressing both parity and failure regimes.

The anonymous Pollinations smoke endpoint validated real HTTP usage accounting
and citation normalisation (`results/real_smoke/`), but a 20-task pilot failed
with HTTP 402 `FREE_LIMIT`. The completed 10-task single-model certificate-first
pilot (`results/real_cert_first_pilot.json`) validated parsers, strict JSON
verdicts (2/2) and once-only real usage accounting, but achieved **0.80 vs 0.80
accuracy at 2.25× tokens** (2/2 correct rejections, 0/2 recoveries). No real
weak-vs-strong empirical claim was made in this repository without user-supplied
API credentials; `/models` currently exposes only one anonymous model.

That blocker was resolved in the thirteenth order with a real DeepSeek pair
(`deepseek-flash` vs `deepseek-v4-pro`, `docs/DEEPSEEK_REAL_AUDIT.md`):
`cost_router` achieves cost-dominated parity at 0.648× on 60 TEST tasks with a
soundness-constrained cheap-error budget. Its limits are specific: one 60-task
split, one provider pair, one effort configuration, non-deterministic API
sampling (McNemar exact p=0.375), and no open-ended/GPQA-level tasks. The
measured real wrong-answer collision rate `q=0.7333` confirms Theorem 15's
warning, while the simulated anchoring attack did not replicate on this real
judge — so neither result should be universalised across model families.

Sixth-order stress (`results/detectability_stress.json`) adds another boundary:
`Task.detectability` is an **exogenous latent** modelling Zhou et al.'s
weak-error detectability effect, not a measured property of named models. Under
the stacked hostile regime (zero compliance + miscalibration + `det=0.00`),
every architecture except `cost_router` loses cost dominance (0/15) and
`cost_router` sits at 0.974× (10/15). Cost dominance is therefore conditional
on at least one of exact-certificate coverage, calibrated weak confidence, or
detectable errors — never unconditional.

Seventh-order stratification (`results/certificate_mix_phase.json`) adds a
pre-deployment observable boundary: define $\pi_0$ as the share of traffic
with **no applicable public-prompt predicate** (exact or attribution). On the
benchmark mix ($\pi_0=7/60$), `cost_router` reaches 0.9800 @ 0.195× (15/15),
but on 20 fresh independent certificate-free OOD tasks it collapses to
0.8233 @ 1.516× (0/15) while every other architecture is 0/15. A recycled
7-task `none_only` cohort had falsely suggested 15/15 @ 0.736×; both results
are retained. Exact-certificate share alone is **not** predictive: `exact_only`
and `attribution_only` both succeed at ≈0.13× under mid detectability.

Eighth- and ninth-order stress (`results/correlation_phase.json`,
`results/coverage_gated_defence.json`) add a soundness boundary on
$k$-sample agreement: unguarded consensus is sound only if the wrong-answer
collision rate $q$ satisfies $(1-p_L)q^{k-1}<\epsilon$ (Theorem 15). With a
stable misconception on certificate-free traffic, `type` predicates initially
accepted `gold ± Δ` as sole proof and produced **0.3433 @ 0.284× (0/15)**
vs frontier 0.8067; after demoting `type` to a consistency filter, accuracy
recovers to 0.8133 but cost rises to **1.595× (0/15)** — there is no cheap
signal on $\mathcal{X}_0$. On `benchmark_systematic_hostile` even the repaired
router falls to 0.7245 @ 0.705× (0/15).

Tenth-order stress (`results/judge_anchoring_attack.json`) adds a **soundness
boundary on the short judge itself**: presentation cues (verbosity / confident
framing) can anchor a biased judge (Zheng 2023, Saito 2023, Kapetanovic CIKM
2026, Tapwal 2026). At `judge_anchor_bias=0.30` the judge's false-accept rate
rises from 0.00 to 0.12 while true accepts stay 0.96, and `hybrid_distill` on
the benchmark mix flips from 0/15 @ 1.260× (0.9600 accuracy) to **13/15 @
0.896× (0.8867 accuracy)** — a cheapness illusion in which lower accuracy and
lower cost arise together from accepting wrong answers (Theorem 16). The
accuracy-plus-cost feasibility predicate is therefore insufficient without a
false-accept budget; `judge_bare_answer=True` (canonical short answer only)
restores invariance at zero token cost, but open-ended judging needs evidence-
lock / independent-comparison protocols not evaluated here. The eleventh-order
joint synthesis (`results/soundness_constrained_feasibility.json`) shows that
adding the ledger-observable budget `cheap_false_accept_rate <=
frontier_error_rate + 0.05` overturns 61/624 (9.8%) naive feasibility verdicts,
and that **no architecture** achieves sound cost dominance on fresh
certificate-free OOD traffic under any combined regime. Twelfth-order
defences (`results/open_ended_judge_defence.json`) restore anchoring
invariance for open-ended tasks via evidence-lock at extra verdict tokens,
or partial 2-vote averaging, but stacking both defences can itself breach the
cost budget, and none relaxes the $\mathcal{X}_0$ coverage condition.

To turn this into empirical evidence for a specific deployment, run
`experiments/run_real_models.py` with your own model pair and report:
(1) accuracy with 95% CI, (2) strict mean tokens, (3) escalation rate,
(4) per-domain breakdown, (5) cost in USD, and (6) at least 3 seeds / runs.

---

## 5. Production checklist

- [ ] Define the task distribution $\mathcal{D}$ and the acceptance metric BEFORE tuning.
- [ ] Fix the frontier baseline at its **best cheap configuration** on the same held-out split.
- [ ] Adopt once-only accounting (count every model call; attribute injected text without double-counting).
- [ ] Enforce the information boundary: no orchestrator reads ground truth or latent task labels.
- [ ] Measure pre-flight headroom, recoverable gap, and externalisability on dev; calculate the oracle ceiling before declaring impossibility.
- [ ] Calibrate confidence / routing on dev with a dev-only budget-risk margin; freeze on test.
- [ ] Prefer compressed, compact evidence; quantify gold-sentence recall on your own corpus.
- [ ] Implement `SkillSelector` masking and budgeted context trimming.
- [ ] Use a deterministic tool (AST-safe calculator, unit tests, solver) whenever the task has a machine-checkable component.
- [ ] Monitor false-positive escalation rate and per-domain accuracy drift.
- [ ] Re-measure with a semantic grader on real model outputs.

---

## 6. Suggested next research steps

1. **Real weak/strong pair ablation** with `run_real_models.py` (e.g.
   `Qwen2.5-3B-Instruct` vs `Qwen2.5-72B-Instruct` via vLLM + OpenAI-compatible
   server). This is the single highest-value missing experiment.
2. **Online learned density router** with per-task cost prediction calibrated on
   real API usage, replacing dev-only ridge weights.
3. **Causal skill masking** automated via randomized masking on dev, following
   ASSAY, to prune negative-transfer skills.
4. **Verifier-first generation**: obtain a machine-checkable certificate before
   generation, then constrain the weak model to satisfy it.
