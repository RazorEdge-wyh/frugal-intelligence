# Research Log — Chronological Record of Actions, Hypotheses, Falsifications

> Required by the task owner: "你的研究必须持续到早上五点，你的行为必须被记录，
> 你的想法必须落实，你的猜想必须有据可以，你的证据必须反复复核，你的结果要被
> 反复质疑，哪怕你的质疑也要反复质疑。"
>
> All timestamps are GMT+8, 2026-12-25. This is an append-only log.

---

## 00:29 – 00:34 | Problem decomposition & environment reconnaissance
- **Action**: Inspected empty workspace, Python 3.13 / Node 22 / Git 2.55, no third-party packages, no LLM API keys, outbound internet OK, GitHub API unauthenticated.
- **Principle identified**: The question is not "which prompt is best" but a **constrained capability-substitution problem**: $Q(\Pi\circ M_L)\ge Q(M_H)-\varepsilon$ subject to $T(\Pi\circ M_L)<T(M_H)$, where $T$ counts every token of every component.
- **Concepts identified**: sparsity of difficulty / critical tokens, capability–knowledge decomposition, verification asymmetry, heterogeneous demand, adaptive allocation, information-density substitution, overhead tax.
- **Constraints identified**: strict token budget; no weight updates; method-agnostic ("any format, appeared or not"); reproducible; honest accounting; no oracle leakage.
- **Literature verification**: Queried arXiv API for 30+ candidate IDs; rejected 3 misremembered IDs (2305.08303, 2312.03794, 2409.03242) and corrected them (2505.08303, 2211.12588, 2506.02153 etc.). All references in `docs/REFERENCES.md` are API-verified.

## 00:34 – 00:42 | Implementation of core framework
- **Action**: Built `types.py`, `accounting.py`, `providers/{base,simulated,openai_compatible}.py`, `resources.py`, `methods/*` (10 methods), `eval/{runner,metrics}.py`, `cli.py`.
- **Key design decisions**:
  - `PublicTask(id, prompt)` enforces a strict information boundary; latent task fields are visible only to the environment, never to solving methods.
  - `TokenLedger` separates counted model-token events from attribution-only injected text.
  - `SimulatedProvider` uses an IRT weakest-link model with six capability axes and explicit boosts; providers inject latent task only into the simulator.

## 00:42 – 00:50 | First ablation & four bugs found and fixed
- **Hypothesis H0**: individual scaffolds improve weak accuracy; naive stacking may violate the token budget.
- **Evidence & challenges**:
  1. `external_cot` scored 0.000 → `Method.final_line` did not strip `[reasoning steps: N]` prefix. **Fixed.**
  2. Per-method RNG used a global call counter → method comparisons were unpaired and noisy. **Fixed** via common random numbers keyed by task id + attempt.
  3. `TokenUsage.total` double-counted retrieval tokens (654 vs ledger 486). **Fixed** by introducing once-only accounting: retrieval/skill/tool/cache are attribution-only, counted once inside `model_input`.
  4. `run_all` shared `PlanCache` across methods → EXO consumed `SkillRouted`'s cached plan and dropped from 0.800 to 0.463. **Fixed** by per-method cache isolation.
- **Lesson**: every anomaly was traced to a concrete mechanism, never "tuned away".

## 00:50 – 01:00 | Controller design, dev/test discipline, first stable results
- **Action**: Implemented `EXO` (lexical capability triage, budgeted bundle, frontier routing, mean-budget governor), `tune_exo.py` (dev-only parity-constrained selection), `run_budget_sweep.py`, `run_multiseed.py`.
- **Hypothesis H1**: capability-aware routing (not confidence-only cascading) can achieve near-frontier accuracy under a lower token budget.
- **Evidence**: Dev-frozen config achieved 0.867 @ 285.6t vs frontier 0.883 @ 323.7t on held-out test; stratified high-externalisability parity 0.891 @ 268t vs 0.891 @ 322t.
- **Challenge to own tuning**: `top_k=1` won on dev but lost 5pp on test → fixed `top_k=2` a priori from multi-hop structural requirement; enlarged dev/test split from 40/80 to 60/60 to reduce tuning noise.
- **Challenge to accounting**: `TokenUsage.total` included `router_tokens` on top of `input_tokens` → fixed so `usage.total == ledger.strict_tokens` exactly. Re-ran all experiments.

## 00:46 – 01:02 | Live-API smoke test (parallel thread)
- **Action**: Discovered a public anonymous OpenAI-compatible endpoint; fixed provider `chat_path` and added shared rate-limiter throttling; ran 3-call smoke test (`results/real_smoke/`).
- **Real-world finding**: EXO's evidence-grounding skill caused the real model to append `(from space_missions)` to a semantically correct answer; exact-match scoring marked it wrong. **Fixed** `normalize_answer` with citation stripping.
- **Explicit caveat**: single-model smoke test validates the harness only; it is NOT a weak-vs-strong empirical comparison.

## 00:51 – 01:00 | Documentation, tests, Git repository
- **Action**: Wrote `README.md`, `docs/{THEORY,TAXONOMY,EXPERIMENTS,LIMITS,REFERENCES}.md`, 18 unit tests, CI workflow, CITATION.cff, LICENSE, Makefile, SVG figure generator.
- **Validation**: `frugal doctor` OK, 18/18 pytest passed, full pipeline reproduced, 68 files committed to local Git repo (`main`, tag `v1.0.0`). GitHub remote push requires user credentials (unauthenticated session).

## 00:55 – 00:57 | Theorem 8 & oracle ceiling → **CRITICAL CALIBRATION BUG FOUND**
- **Action**: Derived the optimal budget-allocation theorem (fractional-knapsack greedy by $\rho=(p_H-p_L)/(t_H-t_L)$), implemented exact 0/1 knapsack oracle (`experiments/oracle_ceiling.py`).
- **Self-challenge**: Oracle's *expected* accuracy 0.769 disagreed wildly with realized weak+scaffold accuracy 0.883. Root cause: `u = 0.55*u_common + 0.45*u_model` is NOT Uniform(0,1), so $P(u<p)\ne p$ — the simulator's stated probabilities were miscalibrated by ~12pp.
- **Fix**: Replaced with a Gaussian copula $u=\Phi(\sqrt{\rho}z_c+\sqrt{1-\rho}z_m)$, giving exactly Uniform(0,1) marginals with correlated errors. Re-ran every experiment and revised all numbers in docs.
- **Post-fix calibration check**: oracle expected accuracy 0.769 vs realized 0.767; 0.811 vs 0.800 — now consistent within sampling noise.

## 00:57 – 01:00 | Adversarial audit A1–A8 → **A5 falsification & meta-challenge**
- **Action**: Built `experiments/adversarial_audit.py` (8 attacks, each with a meta-critique of the attack itself) and `experiments/strong_baseline_audit.py`.
- **A1 DAMAGED the naive claim**: across 15 seeds only 7/15 satisfy gap ≤5pp AND under budget (mean gap +4.3pp ± 8.2pp); token saving is robust (16.9% mean, all under budget).
- **A3 DAMAGED**: punitive double-counting accounting breaks the token constraint (−11.8% saving) — the claim depends on correct once-only accounting.
- **A5 first version appeared to destroy the claim** (strong+protocol+concision 0.883 @ 248.7t vs EXO 0.817 @ 274.7t). **Meta-challenge of A5**: the variant changed `model_id`, which changes the CRN seed key → unpaired draws! Fixed `model_id` and re-ran.
- **Post-fix A5 decomposition (`strong_baseline_audit.json`)**:
  - weak + EXO: 0.817 @ 274.7t
  - strong direct: 0.767 @ 323.7t
  - strong + concision only: 0.767 @ 275.9t
  - strong + protocol + concision: 0.767 @ 248.7t (wins tokens, loses accuracy)
  - strong + full EXO bundle: 0.817 @ 412.6t (equal accuracy, +50% tokens)
  - **Revised thesis**: on externalizable tasks the external bundle dominates the parametric gap at *equal* accuracy, but the weak model pays fewer tokens because the frontier's simulated verbosity is higher. Against a concision-optimised frontier, weak+EXO wins accuracy but not the strict token cap. This is a conditional, falsifiable result — not a universal "small beats big".
- **A7**: EXO captures 71.7% of the exact-knapsack oracle gain above the weak+scaffold baseline at matched budget; 28.3% remains for a learned router.
- **Audit summary**: 6/8 attacks survived, 2 damaged (A1 seed robustness, A3 accounting dependence). Meta-meta-critique recorded: all 8 attacks share the simulator's assumptions and cannot detect a common misspecification.

## 01:00 – 01:08 | Revision after falsification; documentation reconciliation
- **Action**: Fixed `EXO` to support `use_strong_primary` (equal-scaffolding control); added `experiments/strong_baseline_audit.py`, `experiments/oracle_ceiling.py`, `experiments/adversarial_audit.py`; wrote `docs/ADVERSARIAL_AUDIT.md` and this log.
- **Revised claim (narrower, defensible)**:
  1. On the high-externalisability stratum (n=55): EXO `0.800@271t` vs frontier `0.746@322t`.
  2. At equal external equipment (`strong + full EXO bundle` vs `weak + EXO`): identical accuracy `0.817`, weak pays `274.7t` vs `412.6t` (−33%).
  3. Token saving is robust (16.9% mean over 15 seeds, 15/15 under budget); accuracy parity is seed-sensitive (7/15 within 5pp).
  4. EXO captures 71.7% of the exact-knapsack oracle gain at matched budget.
- **Reconciliation**: Updated `README.md`, `docs/THEORY.md`, `docs/EXPERIMENTS.md`, `docs/LIMITS.md` to the Gaussian-copula-calibrated numbers; regenerated all 3 SVG figures; re-ran 18 unit tests + `frugal doctor` (all pass); Makefile targets `oracle`, `strong-audit`, `audit` added.
- **Open threat not yet resolved**: all 8 attacks share the simulator's assumptions. Next planned attack: a *structural* falsification that varies the simulator's own generative assumptions (boost saturation, verbosity gap, correlation rho) to see whether the conclusion survives a different world model.

## 01:08 – 01:15 | World-model stress test (questioning the simulator itself)
- **Action**: Parameterised `SimulatedProvider` (`weakest_weight`, `eta_base`, `eta_scale`, `copula_rho`), wrote `experiments/world_model_stress.py` and `docs/WORLD_MODEL_STRESS.md`.
- **Evidence**: 21 perturbed world models; 20/21 under budget, 19/21 near parity AND under budget.
- **Two failures identify load-bearing assumptions**:
  - `copula_rho=0.0` (independent weak/strong errors) → +6.7pp gap; prompt-only triage escalates too rarely.
  - `strong_verbosity=1.0` (frontier not verbose) → −5.1% token saving; budget constraint fails.
- **Actionable output**: a 3-step pre-flight feasibility test for any real weak/strong pair (verbosity ratio, error correlation ρ, task externalisability).
- **Meta-critique**: one-at-a-time perturbation misses interactions; combined `rho=0` + `verbosity=1.0` would be worse. Still, it converts an opaque simulation result into two measurable real-world quantities.

---

## 01:15 – 01:16 | Learned router, overhead tax, Makefile completion
- **Action**: Completed Makefile `router`/`abundance` targets; ran `frugal doctor` + 18 unit tests (all pass) after adding `features.py` and `learned_router.py`.
- **Evidence**: `results/learned_router.json` (main seed 0.833@279.5t, but 5-seed unstable) and `results/scaffold_abundance.json` (retrieval/skill saturation; Best-of-N n=2 breaks budget; 16 external-CoT steps add 0pp for +195t).
- **Behavior recorded**: no test-set tuning; dev-only threshold selection; negative multi-seed result reported honestly.

## 01:16 – 01:17 | Evidence compression (answering "tokens are the binding constraint")
- **Action**: Implemented `EvidenceCompressor` (sentence-level BM25 over public data), `EXOCompressed`, `src/frugal/formats.py`, and `experiments/evidence_compression.py`.
- **Evidence**: gold-sentence recall 1.00 at 85t vs full-doc top-2 recall 1.00; injected tokens 99.1→63.4 (0.64×); identical accuracy 0.850 across 5 seeds, saving 35.8t.
- **Meta-critique**: simulator grants knowledge boost from doc-level `last_retrieved`, so a gold-sentence recall audit was added to verify compression actually delivers the answer-bearing sentence. Corpus atomicity (`anaphoric_sentence_fraction=0.0`) recorded as construct validity limit.
- **Bug caught**: `near_parity` sign convention was inverted in the new scripts (`acc - s_acc <= 0.05` instead of `s_acc - acc <= 0.05`), which would have marked arbitrarily bad accuracy as "parity". Fixed in both `evidence_compression.py` and `format_ablation.py`; both re-run.

## 01:17 – 01:18 | External representation format ablation ("任意格式的区别")
- **Action**: Built 6 semantically identical encodings (`compact`, `prose`, `markdown`, `yaml`, `json`, `xml`) of a fixed contract + evidence payload; hooked `format` into EXO.
- **Evidence**: identical payload costs 66t / 79t / 86t / 93t / 102t / 119t — XML is 1.80× compact. In EXO: compact 223.8t vs XML 270.8t at identical accuracy.
- **Meta-critique**: simulator is cost-only for format; added `boost_scale` sensitivity sweep as a *break-even retention* analysis, explicitly **not** claiming real parsing fidelity. Real-model `--format` flag added to `run_real_models.py`.

## 01:18 – 01:20 | Meta-audit of our own pre-flight criteria → **CRITICAL SHARED-NOISE BUG**
- **Action**: Wrote `experiments/preflight_validation.py` to test whether the 3 pre-flight checks from `WORLD_MODEL_STRESS.md` actually predict outcomes across 21 worlds (dev → test).
- **Discovery**: measured binary error correlation ρ was ≈0 or negative in every world and did not track `copula_rho` at all. Diagnosis: `_rng()` hashed `model_id` into the `common` stream AND `ExperimentRunner` used `seed+1` for the strong tier → **weak and strong never shared the latent noise; `copula_rho` was a no-op**.
- **Fix**: `_rng(..., shared=True)` strips `model_id` from the `common` stream; both tiers share `cfg.seed`; all experiment scripts updated; added `tests/test_calibration_and_correlation.py` locking both marginal calibration and real correlation.
- **Impact**: full re-run of every experiment. Main seed `direct_strong` jumped 0.767→0.917 and the headline `EXO` parity claim collapsed. This is the second load-bearing simulator bug (after weighted-uniform calibration) and the most consequential one.

## 01:20 – 01:21 | Questioning the new negative result: A5, A7, oracle, mean-budget governor
- **A7 meta-fix**: earlier version divided EXO's single-seed *realized* accuracy by the oracle's *expected* accuracy → impossible 146% capture. Fixed to expected-to-expected: **41.5%** of oracle gain.
- **A5 meta-audit #1**: strong+concision beat EXO on main seed; 15-seed replication showed `strong + protocol + concision` 0.8822@248.7t vs EXO 0.8133@269.7t (**0/15** EXO wins).
- **A5 meta-audit #2**: discovered the "protocol" variant was inflating latent capabilities (+0.22 format, +0.14 planning, +0.05 reasoning) — capability cheating, not a prompt intervention. Removed. Also removed a double-counting of concision. Final fair baseline over 15 seeds: **0.8800 @ 248.7t** vs EXO **0.8089 @ 267.6t** (0/15 wins). The naive headline claim is **structurally falsified** against an equally optimised frontier.
- **Third load-bearing bug**: `ExperimentRunner` created a fresh `Environment` per task, so `within_mean_budget()` never accumulated `spent_tokens`/`solved_tasks` and degenerated into a per-task cap. Fixed to a persistent per-method environment; full re-run again.
- **Oracle ceiling vs feasibility**: `experiments/feasibility_phase.py` maps 42 cells over (frontier capability gap, frontier verbosity): prompt-only EXO feasible **20/42**, exact knapsack oracle feasible **38/42**. Conclusion: **controller-limited, not scaffolding-limited**.

## 01:21 – 01:22 | Theorem-8 density router & budget-risk calibration
- **Action**: Extended `LearnedRouter` with per-task cost prediction (`cost_weights`), concise escalation (`strong_concision`), and an optional mean-governor flag; added `BudgetedRouter`; wrote `experiments/train_budgeted_router.py` (dev-only dual ridge, threshold under dev-only SEM budget-risk margin).
- **Meta-audit chain (4 bugs/assumptions caught in this single line)**:
  1. First evaluation passed router weights to `exo_compressed` (wrong class) → 0% escalation; fixed by registering `budgeted_router`.
  2. Sequential mean-budget governor made escalation order-dependent and blocked 35% of desired escalations; disabled for the dev-calibrated threshold.
  3. Escalated calls used default frontier verbosity while dev budget assumed concision; added `strong_concision` meta knob.
  4. Interleaved 3-fold margin (42.8t) was too conservative due to small-fold noise; replaced with 1.5×SEM of dev weak-path tokens (13.9t).
- **Result (`results/budgeted_router.json`)**: dev-only selected router achieves on held-out test expected accuracy **0.8374** vs frontier **0.8512** (gap +1.38pp ≤ 5pp) at **266.4t** vs concise frontier **276.0t** (−3.5%). Main-seed realized 0.9167@266.4t; 15-seed mean 0.8478 (still below protocol-optimised frontier 0.8800 — reported honestly). Post-hoc threshold sensitivity reported as diagnostic only.

## 01:22 – 01:23 | Real API pilot failure, backoff fix, docs reconciliation
- **Action**: Background 20-task real pilot (`esyJpx`) failed with HTTP 402 `FREE_LIMIT` after 13 min (no usable partial results). Added `Retry-after` backoff on HTTP 402/429 in `OpenAICompatibleProvider`; launched a controlled 4-task prose vs compact+compressed real-API pilot (`rBagEQ`).
- **Documentation**: Rewrote `README.md`, `docs/THEORY.md`, `docs/EXPERIMENTS.md`, `docs/LIMITS.md`, `docs/ADVERSARIAL_AUDIT.md`, `docs/WORLD_MODEL_STRESS.md` to the corrected science (5/8 attacks survive, 3 damage; 20/21 budget + 9/21 parity; headroom pre-flight 95.2% vs rho 42.9%; 20/42 EXO vs 38/42 oracle feasibility). Updated `tests/test_experiments.py` to lock the surviving weaker invariant instead of the falsified 5pp parity claim. Regenerated all figures and all JSON results.
- **Verification**: 20/20 unit tests pass; `frugal doctor` OK (13 methods, accounting and information boundary clean).

## 01:23 – 01:26 | Second-order falsification & router-rank diagnostics
- **Action**: Wrote `experiments/deep_falsification.py` (D1 7-domain cluster bootstrap; D2 16 joint multi-parameter worlds; D3 probit / clipped-linear IRT links) and `experiments/router_rank_diagnostics.py` (Spearman, precision@10 and budget-limited expected accuracy of public-prompt ρ estimators vs true ρ).
- **Evidence**: `results/deep_falsification.json` — cluster gap CI `[-0.050, +0.217]`, `P(≤5pp parity)=0.492`; 8/16 joint worlds under budget, 6/16 near parity + under budget; link change shifts accuracy up to +8.3pp. `results/router_rank_diagnostics.json` — test `dual_rho` Spearman +0.749 / P@10 0.70, but *true-ρ oracle* escalation yields only 0.8128 vs frontier 0.8512 under the token ceiling.
- **Conclusion**: the strict token budget, not only estimator quality, binds on this distribution.

## 01:23 – 01:26 | Real-API format control pilot
- **Action**: `results/real_pilot_prose/` produced 4-task single-model evidence (`direct_weak` 4/4 @ 83.0t; `exo` 3/4 @ 205.0t), corroborating real HTTP usage accounting and citation normalisation. The companion compact+compressed run failed under the anonymous 402 `FREE_LIMIT` cap. No weak-vs-strong real claim is made.

---

## 01:26 – 00:29 (+1 day) | Involuntary rate-limit gap — NO work performed
- **Recorded honestly**: API rate limit (HTTP 429, reset 2026-12-26 00:29:18 UTC+8) blocked further execution for ~9 hours. No experiments, edits, or claims occurred in this interval. Multiple continuation attempts returned 429.

## 13:58 – 14:00 (2026-12-26) | Retrospective literature & open-source audit
- **Trigger**: user asked whether the route was correct, whether we stood on the shoulders of giants, whether behaviour was fully recorded, whether records are evidence-based, whether literature and the open-source community were broadly read, and whether all requirements were met.
- **Action**: verified primary sources via web search (arXiv abstract/PDF pages, official LiteLLM release notes, LLMLingua README, gateway comparisons) and wrote `docs/LITERATURE_AND_COMMUNITY_AUDIT.md`; added 9 verified prior-art entries + 6 open-source projects to `docs/REFERENCES.md`; added L-12..L-14 to `docs/LIMITS.md`; added §8.8–8.10 to `docs/EXPERIMENTS.md`; added `router-rank` Makefile target; updated `README.md`.
- **Key self-critique found**: Humains-Junior (our primary inspiration) reports prompt-only scaffolding on small models was **not significant (p=0.08, +3.5pp)** without protocol-compliance fine-tuning; our simulator grants prompt-only boosts freely. Recorded as construct-validity limit L-12; all `EXO` accuracy results are conditional on a protocol-compliant weak executor.
- **Prior art initially missed**: Dekoninck et al. ICML 2025 (optimal routing/cascading), RouterArena, LLMLingua series, Reasoning Scaffolding, and the production open-source ecosystem (`lm-sys/RouteLLM`, `BerriAI/liteLLM`, `eth-sri/cascade-routing`, `microsoft/LLMLingua`, `Portkey-AI/gateway`, `vLLM Semantic Router`). Documented rather than hidden.
- **Termination condition**: start 00:29 (2026-12-25) → 05:00 (2026-12-26) has passed; research may now be concluded with the honest negative result and feasibility map.

## 14:08 – 14:16 (2026-12-26) | Objective revision: cost-dominated external distillation
- **Trigger**: user clarified the intended constraint — the weak model MAY consume more tokens and time because its unit price is lower, with the frontier's intelligence transferred "like external distillation". This changes the dominant variable from token count to total USD cost.
- **Action**: added `src/frugal/distillation.py` (`DistillateBank`, public-prompt-only build, build-cost ledger, amortisation), `src/frugal/methods/distillation.py` (`offline_distill`, `online_teacher_verify`, `hybrid_distill`), teacher-judge channel in `SimulatedProvider.verify`, `distillate_bank` / `amortized_usd` / `cost_usd_allin` in runner and metrics (USD amortisation never pollutes the token invariant), Theorem 9 in `docs/THEORY.md`, `docs/EXTERNAL_DISTILLATION.md`, `experiments/external_distillation.py`, 4 new regression tests, `make distill`, and 6 verified distillation/verification references.
- **Self-critique before accepting the favourable result**: (1) initial teacher judge charged only 40 tokens (~12% of a frontier generation) — raised to a conservative 140 in + 24 out (~50%); (2) initial EXO baseline used default params rather than the frozen dev config — fixed to `benchmarks/exo_config.json`; (3) amortisation was initially charged to all methods — fixed to "who uses, who pays" via `used_distillate`.
- **Evidence**: `results/external_distillation.json` — main seed `hybrid_distill` 0.983 @ 573.4t (1.77× frontier tokens) at 0.644× frontier cost vs `direct_strong` 0.917 @ 323.7t; 15 seeds 0.961 vs 0.880, 0.652× cost, **15/15 cost-dominant feasible, 0/15 token-feasible**. Seven meta-audits M1–M7: survives brevity-optimised frontier, partial card coverage, weak distillation quality, weak compliance, judge reliability ≥ 0.2, judge cost ≤ 2×; collapses at price ratio 1.0, judge reliability 0.0, judge cost 4× (1.462×).
- **Construct validity**: judge consults latent gold answer with noisy sens/spec; valid only on verifiable task distributions. Recorded as L-15/L-16 in `docs/LIMITS.md`. No real weak/strong pair evidence yet.
- **Validation**: 24/24 pytest, `frugal doctor` OK, 21/21 result JSONs referenced in docs.

## 14:49 – 14:56 (2026-12-26) | Second-order audit: ground-truth leak in our own judge
- **Trigger**: user instructed not to stop and to continue questioning, verifying and iterating.
- **Discovery**: `SimulatedProvider.verify()` computed `is_correct = extracted == task.answer` even in `teacher=True` mode, then added sens/spec noise. The "short frontier judge" was reading the ground truth — a **deployability-invalidating leak** that the earlier 7 meta-audits (which only perturbed reliability and token cost) failed to catch.
- **Action**: implemented `judge_mode` ∈ {`oracle_leaky` (upper bound, undeployable), `blind_short`, `blind_compare`}, `judge_capability`, `judge_difficulty_decay`, `sample_rho` (correlated weak sampling), and `build_mode` ∈ {`per_prompt`, `per_card`} in `DistillateBank.build`. Added 4 regression tests incl. a behavioural proof that `judge_capability=0` forces blind modes to reject everything while `oracle_leaky` still accepts ~50%. Fixed a `judge_capability=0` calibration defect caught by that test.
- **Evidence**: `results/judge_leakage_audit.json` — honest `blind_compare` costs **2.107×** (fails cost dominance); `blind_short` 0.728× (15/15 seeds, 0.960 vs 0.880); short-judge capability < 0.4 collapses cost; correlated sampling `sample_rho=1` drops accuracy 0.983→0.900 but does not collapse. `results/distillation_construct_validity.json` — offline cards are hand-authored templates contributing +5.0pp; `per_prompt` vs `per_card` build changes hybrid cost 0.728×→0.401×; Theorem-9 floor verified as r→0 (0.3748). `results/distillation_fair_baseline.json` — frontier with equal external bundle 0.917 @ 0.857×; low-externalisability stratum gets equal accuracy at 0.449× cost; **15-cell r×judge-input map fails every cell at t_in=560**; 15-seed `per_card` + `blind_short` = 0.960 vs 0.880 at **0.384×** cost, 15/15 feasible.
- **Revision**: corrected Theorem 9 to use expected frontier-priced judgement spend $\bar T_J$, not a single verdict's token count; rewrote `docs/EXTERNAL_DISTILLATION.md`, `docs/EXPERIMENTS.md` §11, `docs/LIMITS.md` L-15..L-18, `README.md`, and wrote `docs/JUDGE_AND_CONSTRUCT_AUDIT.md`. Added `make judge-audit`, `make construct-audit`, `make fair-baseline` and CI steps.
- **Validation**: 28/28 pytest, `frugal doctor` OK, 16 methods, information boundary clean. No real weak/strong pair evidence yet.

## 14:56 – 15:00 (2026-12-26) | Zero-judge deployable ceiling and confidence miscalibration
- **Trigger**: further questioning of what remains optimistic after removing the judge's ground-truth leak.
- **Action**: added `ToolOracleDistill` (deterministic calculator on public-prompt expressions + weak confidence routing + frontier fallback; no frontier judge at all), `confidence_bias` in `SimulatedProvider` and `weak_confidence_bias` in `ExperimentConfig`, and `experiments/deployable_ceiling.py` (`make deployable`, CI step). Fixed a measurement bug in the audit script: `tool` is an attribution category and does not emit `TraceEvent`, so tool coverage must be read from `meta["breakdown"]["by_category"]`, not `events`.
- **Evidence**: `results/deployable_ceiling.json` — with calibrated confidence, `tool_oracle_distill` 0.983 @ 984.1t, 0.167× cost, 28% calculator coverage, 8% strong calls, beating `hybrid_distill` 0.983 @ 0.401×. Under realistic overconfidence (`bias=0.20`, `noise=0.25`), 15 seeds: `tool_oracle_distill` 0.8456 vs 0.8800, **8/15 feasible**; `hybrid_distill` **0.9600 vs 0.8800 at 0.384×, 15/15 feasible**. Design conclusion: confidence routing is cheap but fragile to miscalibration; the short frontier judge buys robustness by not relying on weak self-scores.
- **Validation**: 30/30 pytest, `frugal doctor` OK, 17 methods, information boundary clean.
- **Real-API probe (completed 15:01)**: `experiments/real_judge_probe.py` (`make judge-probe`) ran 4 calls to the anonymous Pollinations endpoint. **Protocol compliance 0/4**: the model answered the question directly instead of emitting ACCEPT/REJECT, so judge sensitivity/specificity is undefined (not 0/1). Mean real input 62.8t / output 19.2t. Recorded as L-20: short verdicts presuppose a verifier-adapted frontier model, echoing L-12; too small a sample to quantify real judge accuracy.

## 15:01 – 15:04 (2026-12-26) | Confidence-gated judge: structural falsification
- **Question**: can weak confidence cheaply gate the short frontier judge and keep both low cost and miscalibration robustness?
- **Action**: added `AdaptiveJudgeDistill` (accept best sample above `confidence_threshold`, call `blind_short` below, fallback if rejected) and D6 threshold/multiseed sweep in `experiments/deployable_ceiling.py`; added 1 regression test verifying the gate controls `teacher_verify` events (31/31 passing, 18 methods).
- **Evidence**: `results/deployable_ceiling.json` D6 — under `bias=0.20`, `noise=0.25`, 15 seeds, threshold 0.80: `adaptive_judge_distill` **0.8011, 0.096×, 6/15 feasible** vs `tool_oracle_distill` 8/15 and unconditional `hybrid_distill` **0.9600, 0.384×, 15/15**. Overconfidence suppresses judge calls (5%), reproducing the very failure the judge was meant to fix. Only threshold 1.01 (always judge) recovers 0.983 at 0.450×, worse than `hybrid_distill` 0.401×.
- **Conclusion**: structural (not tuning) failure — an unreliable cheap-tier self-score cannot be trusted to decide when to purchase a reliable signal. Recorded in `docs/JUDGE_AND_CONSTRUCT_AUDIT.md` §6, `docs/LIMITS.md` L-19, `README.md`, `docs/EXPERIMENTS.md`.

---

## Log continuation rule
Append a new timestamped entry for every substantive experiment, falsification,
revision, or verification until the 05:00 termination condition.
