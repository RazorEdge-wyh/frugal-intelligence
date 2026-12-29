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

## 15:04 – 15:11 (2026-12-26) | Third-order audit: latent oracle inside `blind_short`
- **Trigger**: user required at least 3 more hours of work; review of `SimulatedProvider.verify()` found that `blind_short` computed `verdict = rng.random() < sens if is_correct else rng.random() > spec` — a latent-oracle gate conditioned on `task.answer`, even though `task.answer` was not passed as an argument.
- **Action**: added `judge_mode="blind_coupled"` with compute law `p_J = judge_capability · (t_out/t_out_full)^alpha · p_H` and gold-free agreement verdict; propagated `judge_compute_alpha` through `OnlineTeacherVerify` and `AdaptiveJudgeDistill`; added 2 regression tests (33/33, `frugal doctor` OK); wrote `experiments/judge_compute_audit.py` (`make judge-compute`).
- **Evidence** (`results/judge_compute_audit.json`): `blind_short` sensitivity is α-invariant (0.6667 at both α=0 and α=1), `blind_coupled` drops 0.750 → 0.100; over 15 seeds honest judging is 15/15 feasible at α=0 (0.9978 @ 0.443×) and α=0.25 (0.9900 @ 0.742×), 2/15 at α=0.5 (1.159×), 0/15 at α≥0.75; 8/25 α×t_out cells feasible; 1/25 honest price×input cells feasible; at α=0.5 increasing n=1→10 raises cost 1.058→1.231× (falsifying our first draft of Theorem 10.2).
- **Falsification of our own theorem**: L1 later showed at α=0.25 increasing n=1→4 improves cost 0.815→0.611× then worsens to 0.680× at n=10; corrected Theorem 10.2 to `q(1-q)^n > C_J/C_F`.

## 15:11 – 15:13 (2026-12-26) | Joint world stress and cluster bootstrap
- **Action**: added `copula_rho` to `ExperimentConfig`; wrote `experiments/cost_world_stress.py` (`make cost-stress`, CI step) sampling 32 deterministic Latin-hypercube worlds over 11 parameters + 7-domain cluster bootstrap.
- **Evidence** (`results/cost_world_stress.json`): honest `blind_coupled` feasible in **4/32** worlds vs latent-oracle `blind_short` 11/32; feasibility correlations α −0.404, judge capability +0.358, judge output tokens −0.322, price ratio −0.267; cluster bootstrap at α=0.25 P(feasible)=1.0, at α=0.50 P=0.0457. Meta-critique: 32 LHS worlds cannot establish causal parameter effects (e.g. spurious positive conf_bias correlation).

## 15:13 – 15:16 (2026-12-26) | Deterministic public-prompt certificates
- **Action**: added `src/frugal/certificates.py` (arithmetic, format, grounding, optional type), `CertFirstDistill` in `src/frugal/methods/distillation.py` (20 methods total), `experiments/certificate_coverage.py` (`make certs`, CI step), 2 regression tests (35/35).
- **Evidence** (`results/certificate_coverage.json`): coverage 60/60, single-sample conjunction recall 0.367, 0% false accept on non-adversarial distractors (grounding 0.456 recall, arithmetic 0.941, format 0.263). `cert_fallback=confidence` 0.933 @ 0.064× (zero frontier calls, 13/15 seeds feasible under both calibrated and miscalibrated confidence vs `tool_oracle_distill` 11/15 and 8/15); `cert_fallback=judge` (honest α=0.25) 0.983 @ 0.288×; feasible up to r=0.50.

## 15:16 – 15:20 (2026-12-26) | Literature anchoring, price-weighted κ, and Weaver-style student verifier
- **Action**: verified primary sources via arXiv abstract pages (Singhi COLM 2025 arXiv:2504.01005; Zhou ICLR 2026 arXiv:2509.17995; Zheng ACL 2025 arXiv:2412.06559; Saad-Falcon NeurIPS 2025 arXiv:2506.18203); added `VerifierBank`, `DistilledVerifierDistill`, `verifier_teacher_profile` in `SimulatedProvider`, `verifier_bank` in `ExperimentConfig` and once-only amortisation in `runner.py` ("who uses, who pays"); 8 new references in `docs/REFERENCES.md`; `experiments/literature_anchored_audit.py` (`make lit-anchor`, CI step), 1 regression test (36/36).
- **Evidence** (`results/literature_anchored_audit.json`): κ = 31.38 (one frontier judge ≈ 31 weak samples, but 0.203 of a full frontier solve) — reconciles with Singhi's same-tier GenRM result. Student verifier at κ_s=0.987, N=600: 15-seed 0.9855 @ 0.215× vs frontier judge 0.9833 @ 0.418×; at N=60 frontier judge wins 0.438× vs 0.623× (crossover N≈200–300). ProcessBench capability-discount proxy fails at p_proc=0.518 (1.272×). L4 confirmed our distractors cannot express Zhou et al.'s weak-error detectability effect.

## 15:20 – 15:23 (2026-12-26) | Constrained-output real-API probe reverses 0/4 compliance
- **Action**: added `response_format`, `logit_bias`, `assistant_prefill` support to `OpenAICompatibleProvider`; wrote `experiments/real_judge_probe_v2.py` (`make real-judge-probe`) with 4 strategies × 2 paired tasks (16 calls, rate-limited).
- **Evidence** (`results/real_judge_probe_v2.json`): `json_schema` 4/4 compliance, 4/4 correct verdicts, 62.8 in + 11.0 out tokens; `fewshot` and `json_object` 4/4 compliance but 0.50 sensitivity; `prefill` 3/4 compliance. The earlier 0/4 was a prompt-design failure, not proof short verdicts are impossible. Back-calibration (`results/real_probe_calibration.json`): 63+11 footprint yields α=0.25 → 15/15 @ 0.570×, α=0.5 → 11/15, α=0.75 → 0/15.

## 15:23 – 15:28 (2026-12-26) | Zero-compliance attack, adversarial certificates, distribution shift, latency
- **Action**: `experiments/compliance_falsification.py` (`make compliance`), `adversarial_distractor`/`adversarial_pool` in `SimulatedProvider` + `check_type_consistency` + `experiments/adversarial_certificate_attack.py` (`make cert-attack`), `experiments/distribution_shift_audit.py` (`make shift`), `experiments/latency_accounting.py` (`make latency`). Refactored `OnlineTeacherVerify` and `DistilledVerifierDistill` to batch weak samples before judging — discovered a real batching-vs-early-exit tradeoff (~+0.06× cheap-tier cost for >2× lower parallel latency).
- **Evidence**: `results/compliance_falsification.json` — at `boost_scale=0` + `bias=0.20`/`noise=0.25`, 15 seeds: frontier short judge **0/15** (1.302×), `cert_first_distill` **15/15** (0.939 @ 0.721×), `distilled_verifier_distill` **15/15** (0.931 @ 0.517×), offline cards 0/15, confidence routing 0/15. `results/adversarial_certificate_attack.json` — corpus-grounded distractors raise grounding false-accept 0.000 → 0.070; type certificate 0.778 false-accept. `results/distribution_shift_audit.json` — frozen configs feasible across difficulty, externalisability, 7 domains, retrieval degradation; price-ratio breaks frontier judge at r≥0.30 and student verifier at r=0.50 while certificate-first survives to r=0.50. `results/latency_accounting.json` — sequential 3.5–8.4× slower than frontier; parallel all 1.9–3.3×.

## 15:28 – 15:35 (2026-12-26) | Full regeneration, theory Theorems 10–12, docs, CI
- **Action**: regenerated all 36 deterministic result JSONs on the final code (fixing a Windows GBK console print bug in `distribution_shift_audit.py`); added `scripts/check_results.py` (36/36 referenced, 0 invalid); wrote Theorems 10, 10.2 (corrected), 11, 12 in `docs/THEORY.md` and `docs/THIRD_ORDER_AUDIT.md`; added limits L-21..L-28 in `docs/LIMITS.md`; updated `README.md`, `docs/EXPERIMENTS.md`, `docs/EXTERNAL_DISTILLATION.md`, `docs/JUDGE_AND_CONSTRUCT_AUDIT.md`, `docs/REFERENCES.md` (58 entries), `Makefile`, and CI (9 new audit steps). 37/37 pytest, `frugal doctor` OK, 20 methods, information boundary clean.
- **Canonical regenerated second-order values**: `judge_leakage_audit` J0 oracle_leaky 0.719× / blind_short 0.798× / blind_compare 2.177×; `distillation_fair_baseline` F4 0.960 vs 0.880 @ 0.4543×, 15/15; `deployable_ceiling` D5 tool_oracle 8/15 @ 0.0788×, hybrid 15/15 @ 0.4543×.
- **Ongoing**: `experiments/real_cert_first_pilot.py` launched in background (single-model real-API architecture pilot, 10 tasks) to validate the certificate-first control loop with real usage accounting.

## 20:47 – 21:10 (2026-12-27) | Fourth-order audit: construct repair, white-box adversaries, Theorem 13, OOD and real pricing
- **F1 construct repair**: found two bugs in `src/frugal/certificates.py` — `<answer>`/`<number>` placeholders treated as literal targets (14/60 gold rejected) and grounding applied to non-extractive arithmetic/format tasks (193 failed grounding). Fixed via label-vs-literal distinction, `is_extractive_prompt`, `response`-level contract separation and `vacuous` certificate filtering. Added 1 regression test. Gold conjunction recall **0.367 → 0.887**, false accept still 0.000; `cert_only` **0.950 @ 0.052×**, `cert_first` + honest judge **0.983 @ 0.183×**, 15/15 feasible under both calibrated and miscalibrated confidence. Regenerated all certificate-dependent results (`make certs lit-anchor compliance cert-attack shift latency real-calibration figures`).
- **F2 white-box certificates** (`experiments/whitebox_certificate_attack.py`, `whitebox_endtoend.py`): attacker knows `certificates.py` and searches every public corpus distractor. Existential attack breaks **0/23** exact-certificate tasks but **30/30** extractive grounding tasks → taxonomy split (exact certificates vs attribution predicates). Added `cert_min_agree`, `grounding_top_sentences`, `check_grounding_strict`, `adversarial_by_task`; layered `agree3 + strict + type` survives 15/15 at **0.980 @ 0.328×** under worst-case injected wrong answers.
- **F3 selective judge** (`experiments/judge_whitebox_audit.py`): discovered `blind_coupled`'s 0 false accept is selective abstention by design; added `blind_coupled_guess` and `judge_distractor_pool` so forced-choice collision risk is measurable (`blind_compare` 0.033 on shared corpus pool). End-to-end 15/15 for all three architectures under injected wrong answers.
- **F4 Theorem 13 & `frugal plan`** (`src/frugal/planner.py`, `cli.py`, `experiments/planner_calibration.py`): closed-form layered-verifier cost dominance + certificate taxonomy + necessary budget condition. Honest calibration failure on 16 held-out worlds: cost-ratio MAE 0.287–0.587, 0–7 false recommendations; planner now discloses held-out error in every output.
- **F5 statistics & OOD** (`experiments/bootstrap_cis.py`, `ood_generalization.py`): 7-domain cluster bootstrap (B=2000) gives `cert_first` gap +0.1025 [0.0677, 0.1399], cost 0.311 [0.1758, 0.4866], P(feasible)=1.000. Independent 100-task OOD generator (seed 987654): `cert_first` **0.9440 @ 0.601× (15/15)** vs frontier 0.8040.
- **F6 real pricing anchoring** (`experiments/real_pricing_case_study.py`): verified 2026-12-27 prices/GPQA; Astra/Luna r=0.0100, 5.0pp gap, Theorem 13 headroom 0.923, max cheap 22,280t/task, max judge input 1,171t. Explicitly no GPQA parity claim.
- **External blocker**: Pollinations `/models` returns exactly one anonymous model (`openai-fast` = Nemotron 3.5 Lightning), so a real weak/strong two-model experiment is not possible without user credentials. Re-ran `real_cert_first_pilot.py` with repaired certificates in background.
- **Docs/CI**: added `docs/FOURTH_ORDER_AUDIT.md`, Theorem 13 in `docs/THEORY.md`, updated README/EXPERIMENTS/RESEARCH_LOG, 9 new Makefile targets, 9 new CI steps, 43/43 pytest, `frugal doctor` OK, `scripts/check_results.py` 44/44 referenced, 0 invalid.

## 21:10 – 21:14 (2026-12-27) | Fifth-order audit: cost-aware adaptive router and its falsification
- **Action**: added `src/frugal/methods/cost_router.py` (`CostAwareRouter`, `RobustCostRouter`), registered 22 methods; `experiments/cost_router.py` (DEV-only 64-config grid search, frozen TEST + independent OOD evaluation, 15 seeds), `experiments/cost_router_falsification.py` (zero compliance + miscalibration + white-box attack + price sweep). Added `docs/FIFTH_ORDER_AUDIT.md`, 2 Makefile targets, 2 CI steps, 1 regression test (44/44).
- **Evidence** (`results/cost_router.json`): frozen DEV winner (`confidence_threshold=0.65`, `agree_min=2`, student+judge+fallback) reaches TEST **0.9789 @ 0.202× (15/15)** with student 8.8% / judge 6.7% / frontier fallback 5.8% call rates, and OOD **0.9393 @ 0.481× (15/15)**. `results/cost_router_falsification.json`: combined worst case collapses `cost_router` to 1/15 (0.756 @ 0.706×); `robust_no_consensus` (rung 3 disabled) recovers 10/15 at 0.387× clean cost; `cert_first_distill` and `distilled_verifier_distill` hold 14/15. Conclusion: weak self-confidence is an efficient cost lever only when calibrated.

## 21:14 – 21:20 (2026-12-27) | Sixth-order audit: weak-error detectability and real-API pilot closeout
- **Question**: Zhou et al. (arXiv:2509.17995) show weak-model errors differ in detectability; does our cost dominance survive when short judges cannot cheaply refute them?
- **Action**: added `Task.detectability` in `src/frugal/types.py`, `detectability_weight` modulation in `SimulatedProvider.verify()` and propagation through 6 judge-using methods; wrote `experiments/detectability_stress.py` (`make detectability-stress`, CI step), `docs/SIXTH_ORDER_AUDIT.md`; updated README/EXPERIMENTS/LIMITS/Makefile/CI.
- **Evidence** (`results/detectability_stress.json`, 7 levels × 15 seeds): at `det=0.00`, `distilled_verifier_distill` (0/15) and `hybrid_distill` (0/15) lose cost dominance while `cost_router` (0.9767 @ 0.235×), `robust_no_consensus` and `cert_first_distill` hold 15/15. Under `0.00_hostile` (zero compliance + miscalibration + undetectable errors) **every method except `cost_router` is 0/15**, and `cost_router` drops to 0.8844 @ 0.974× (10/15) — right at the cost-parity line. Meta-critique: `detectability` is exogenous, not measured on named models.
- **Real-API pilot closeout** (`results/real_cert_first_pilot.json`, `make real-cert-pilot`, 10 tasks, one anonymous model in both arms): `direct_accuracy = cert_first_accuracy = 0.80`, `mean_direct_tokens 153.7` vs `mean_cert_first_tokens 345.4` (2.25×), `certificate_accept_rate 0.80`, `judge_call_rate 0.20`, `judge_compliance_rate 1.00`. Both direct failures were correctly rejected by certificates and JSON judge (2/2) but recovery failed (0/2). Validates control loop / parsers / once-only accounting; **provides zero weak-vs-frontier advantage evidence**. Pollinations `/models` re-checked: still one anonymous model only.
- **Validation**: 44/44 pytest, `frugal doctor` OK, `scripts/check_results.py` clean.

## 21:17 – 21:24 (2026-12-27) | Seventh-order audit: observable certificate coverage & self-falsification
- **Question**: is there a *pre-deployment observable* property of the task mix that predicts cost dominance, rather than latent simulator parameters?
- **Action**: classified TEST tasks by `applicable_kinds` along the exact `CertFirstDistill` retrieval path into `exact` (23), `attribution` (30), `none` (7); wrote `experiments/certificate_mix_phase.py` (`make certificate-mix`, CI step), `docs/SEVENTH_ORDER_AUDIT.md`, Theorem 14 in `docs/THEORY.md`, 2 regression tests (46/46).
- **Evidence** (`results/certificate_mix_phase.json`, 15 seeds × 8 mixes + price sweep, regenerated after ninth-order `type` repair): `exact_only` 0.9833 @ 0.122× (15/15) and `attribution_only` 0.9844 @ 0.137× (15/15) for `cost_router` — **exact-certificate share alone is not predictive** in the mid-detectability regime. `none_only` (recycled 7 tasks) gave 0.9300 @ 0.736× (15/15), but the independent 20-task OOD certificate-free cohort reversed it: `cost_router` **0.8233 @ 1.516× (0/15)**, all other methods 0/15. Price sweep: `cert_first_distill` survives r=0.30 on `exact_only` (0.831×, 15/15) but fails on `attribution_only` (1.083×, 2/15).
- **Self-falsification**: the earlier-looking 15/15 robustness on certificate-free tasks was an artifact of recycling 7 benchmark tasks; we kept both numbers in the record and added an independent OOD cohort to settle it. Theorem 14 identifies total predicate coverage $\pi_E+\pi_A$ (not $\pi_E$) as the observable boundary and certificate engineering as the lever.
- **Validation**: 46/46 pytest, `frugal doctor` OK, `scripts/check_results.py` clean.

## 21:25 – 21:36 (2026-12-27) | Eighth & ninth-order audit: stable misconceptions, `type` repair, full regeneration
- **Question**: all earlier orders assumed `sample_rho=0` and attempt-distinct wrong answers. What if a weak model reproduces the *same* misconception across samples — does the cheap consensus/certificate gate survive?
- **Action**: added `systematic_error` / `_stable_distractor` in `src/frugal/providers/simulated.py` and `ExperimentConfig`, `experiments/correlation_phase.py` (`make correlation-phase`, CI step), `docs/EIGHTH_ORDER_AUDIT.md`, Theorem 15; added `CoverageGatedRouter` (23 methods) and `experiments/coverage_gated_defence.py` (`make coverage-gated-defence`, CI step), `docs/NINTH_ORDER_AUDIT.md`, 2 regression tests.
- **Eighth-order evidence** (`results/correlation_phase.json`): pure `sample_rho` 0→1 alone does not collapse `cost_router` (benchmark 0.9767 @ 0.218× → 0.9744 @ 0.256×, 15/15). With `systematic_error=0.8`, **before repair**, OOD certificate-free `cost_router` collapsed to **0.3433 @ 0.284× (0/15)** vs frontier 0.8067 — a confident false-accept engine.
- **Root cause & ninth-order repair**: `type` predicate (numeric/year/person) was treated as sole accept evidence (`use_type_cert=True`), so a numeric misconception `gold ± Δ` passed `cert_min_agree`. Added `ACCEPT_PREDICATE_KINDS` and `clears_sound_certificates` in `src/frugal/certificates.py`, used by `CertFirstDistill` and `CostAwareRouter`; `type` is now a consistency filter only, correcting the fourth-order taxonomy statement in Theorem 13. Regenerated all 44 deterministic result JSONs and figures on the repaired code.
- **Post-repair evidence** (`results/coverage_gated_defence.json`, `results/correlation_phase.json`): OOD cert-free systematic `cost_router` **0.8133 @ 1.595× (0/15)** (accuracy restored to frontier, cost above frontier); `CoverageGatedRouter` 0.9733 @ 0.295× on benchmark clean (15/15) and modest gain on `benchmark_systematic_hostile` (0.7555 @ 0.822×, 1/15). OOD 15-seed `cost_router` 0.9433 @ 0.562×, `cert_first_distill` 0.9493 @ 0.681×; fifth-order TEST, sixth-order detectability, white-box defence, bootstrap and pricing unchanged.
- **Validation**: 48/48 pytest, `frugal doctor` OK, `scripts/check_results.py` 50/50 referenced, 0 invalid.

---

## 15:19 – 15:27 (2026-12-29) | Tenth-order audit: presentation anchoring & cheapness illusion
- **Location note**: the repository was moved by the user from `Desktop/aiBoost` to `Desktop/02_科研/aiBoost` on 2026-12-28; HEAD `13990e5` intact, 48/48 pytest passed on relocation.
- **Question**: `blind_coupled` was presentation-invariant by construction. Does the LLM-as-a-judge literature (verbosity / anchoring / rationalization bias) invalidate that construct, and can an anchored judge manufacture a false cost-dominance verdict?
- **Action**: added `polish` (`weak_polish` in `ExperimentConfig`) and `judge_anchor_bias` / `judge_bare_answer` in `src/frugal/providers/simulated.py`; methods now pass the full response text to the judge unless `judge_bare_answer=True` strips it to `normalize_answer(ans)`. Wrote `experiments/judge_anchoring_attack.py` (`make judge-anchoring`, CI step), `docs/TENTH_ORDER_AUDIT.md`, Theorem 16 in `docs/THEORY.md`, 1 regression test, and synced README/EXPERIMENTS/LIMITS.
- **Evidence** (`results/judge_anchoring_attack.json`, 15 seeds × 2 cohorts × 2 defences × 3 anchor levels + 100 paired ROC probes): FAR 0.00 → 0.06 → 0.12 for β=0/0.10/0.30 with TPR 0.96–0.97；`bare_answer` keeps FAR=0.00 at all β. On the benchmark mix `hybrid_distill` flips from 0/15 @ 1.260× (0.9600) to **13/15 @ 0.896× (0.8867)** at β=0.30 — a spurious feasibility verdict. On 20 fresh OOD certificate-free tasks `cert_first_distill` 0.8433 → 0.5867 and `hybrid_distill` 0.8600 → 0.5233. `bare_answer` makes every architecture exactly invariant to β on both cohorts.
- **Self-critique**: the cue is a pure length proxy (lower bound on real presentation susceptibility) and β is capped at 0.30 to match published ~10–15% categorical flip rates; value-anchoring from prior scores and self-preference are not modelled.
- **Validation**: 49/49 pytest, `frugal doctor` OK, `scripts/check_results.py` 51/51 referenced, 0 invalid.

---

## 15:28 – 15:32 (2026-12-29) | Eleventh-order synthesis: soundness-constrained feasibility
- **Question**: orders 6–10 each found a separate confound in the accuracy+cost predicate. How many feasibility verdicts survive when all failure modes are combined and an explicit cheap-error budget is enforced?
- **Action**: wrote `experiments/soundness_constrained_feasibility.py` (`make soundness-constrained`, CI step), `docs/ELEVENTH_ORDER_AUDIT.md`, §18 of `docs/THEORY.md`; synced README/EXPERIMENTS/LIMITS.
- **Evidence** (`results/soundness_constrained_feasibility.json`, 14 regimes × 7 methods × 15 seeds): ledger-observable budget `cheap_false_accept_rate <= frontier_error_rate + 0.05` overturns **61 of 624 (9.8%)** seed-level naive verdicts (43→40 at regime×method level). `hybrid_distill` anchor_0.30 13→4; `cost_router` systematic 15→10; `cert_first_distill` anchor_0.30 15→12, restored to 15/15 by `bare_answer`. On certificate-free OOD (`π_0=1`), **0 sound feasible verdicts** in all 5 regimes.
- **Deployment rule**: measure $\pi_E,\pi_A,\pi_0$ pre-deployment; normalise judge inputs; measure wrong-answer collision $q$; track CFA vs FE on held-out split; freeze thresholds on DEV and validate on TEST + fresh OOD with cluster bootstrap.
- **Validation**: 49/49 pytest, `frugal doctor` OK, `scripts/check_results.py` 52/52 referenced, 0 invalid.

---

## 15:33 – 15:36 (2026-12-29) | Twelfth-order audit: open-ended judge defences
- **Question**: bare-answer normalisation is impossible without a canonical short answer. Do evidence-lock (PROOF-BEFORE-PREFERENCE) and 2-vote judging restore anchoring invariance, and at what cost?
- **Action**: added `judge_evidence_lock` / `evidence_lock_tokens` in `SimulatedProvider.verify`, `_DistillBase.judge_accepts` + `judge_votes` in `distillation.py` and `cost_router.py`; wrote `experiments/open_ended_judge_defence.py` (`make open-ended-defence`, CI step), `docs/TWELFTH_ORDER_AUDIT.md`, §19 of `docs/THEORY.md`; synced README/EXPERIMENTS/LIMITS.
- **Evidence** (`results/open_ended_judge_defence.json`, 15 seeds, β=0.30): `cert_first_distill` benchmark raw 0.9233 @ 0.430× (12/15 sound) → bare 0.9500 @ 0.622× (15/15) → evidence-lock 0.9589 @ 0.658× (15/15) → votes2 0.9400 @ 0.727× (15/15) → lock+votes2 0.9467 @ 0.923× (12/15, cost regression). On OOD $\mathcal{X}_0$ every defence stays >1.0×. `votes2` is wired only into `CertFirstDistill` and `CostAwareRouter` (recorded, not hidden).
- **Validation**: 49/49 pytest, `frugal doctor` OK, `scripts/check_results.py` 53/53 referenced, 0 invalid.

---

## 15:42 – 17:30 (2026-12-29) | Thirteenth-order audit: real DeepSeek weak/strong API validation
- **Question**: do the cost-dominated external-distillation conclusions survive on real weak/strong models with true usage billing, or were they artefacts of the mechanistic simulator?
- **Action**: user supplied a DeepSeek API key (never written to repo/logs); probed `/models` → `deepseek-flash` (V4.1-Flash) and `deepseek-v4-pro` (V4-Pro), both with `low/high/max` effort; verified official CNY peak pricing; implemented `src/frugal/providers/deepseek.py` with SSE streaming, true `usage` (reasoning + cache hits), `thinking`/`reasoning_effort`, selective short judge, response cache; added `experiments/deepseek_real_distillation.py` (`make deepseek-real`), `docs/DEEPSEEK_REAL_AUDIT.md`, and a provider regression test.
- **Construct defects found and repaired during the audit**: (1) non-streaming stalled behind the local HTTPS proxy → SSE streaming; (2) `<answer>` tags broke `Method.final_line`/`normalize_answer` (spurious 0.00 strict accuracy) → tag stripping; (3) response cache key omitted `temperature`/`attempt`, so `n_samples=3` reused one response and fabricated `q≈1` → propagate temperature, key on attempt, migrate legacy entries, add unit test. All final numbers come from the corrected independent-sample run.
- **Evidence** (`results/deepseek_real_baseline.json`, `deepseek_real_distillation.json`, `deepseek_real_diagnostics.json`, 60 TEST tasks, CNY peak): `flash_none` 0.8167 @ ¥0.00019 vs `pro_low` 0.8333 @ ¥0.00370 vs `pro_high` 0.8000 @ ¥0.00536 (3 truncations; 28× cost of flash for lower accuracy). With weak=`flash_none`, strong=`pro_low`: `cost_router` **0.8667 strict / 0.9000 canonical @ 0.648×** (strong calls 28%), `cert_first_distill` 0.8667 @ 0.715×, `distilled_verifier_distill` 0.8667 @ 0.871×, `hybrid_distill` 0.8667 @ 1.366× (over budget). Paired McNemar exact p=0.375 (4 rescued / 1 lost), `CFA=0.0167 ≤ FE+0.05` → **cost-dominated parity, not proven superiority**. Real `q=0.7333` across 4 temperatures (validates Theorem 15's warning about unguarded consensus); real short judge FAR=0.00, TPR=0.85 under synthetic anchoring (tenth-order attack did not replicate).
- **Validation**: 52/52 pytest, `frugal doctor` OK, `scripts/check_results.py` clean; cached responses reproduce all three real-API JSONs without additional spend.

---

## Log continuation rule
Append a new timestamped entry for every substantive experiment, falsification,
revision, or verification until the 05:00 termination condition.
