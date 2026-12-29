# Experimental Protocol & Reproducibility

## 0. Honest framing

This repository contains **two kinds of evaluation**, kept strictly separate:

| Kind | Script | Status |
|---|---|---|
| Mechanistic simulation | `experiments/run_ablation.py`, `run_budget_sweep.py`, `run_multiseed.py`, ... | Fully reproducible offline, deterministic; models the *accounting and control logic* of scaffolding, calibrated to published literature. **Not** empirical evidence about named LLMs. |
| Real-model evaluation | `experiments/run_real_models.py` | Calls any OpenAI-compatible weak/strong model pair with real API usage accounting. Requires user-supplied credentials. A single-model smoke test (`results/real_smoke/`) validates the harness; a 20-task anonymous pilot failed with HTTP 402 `FREE_LIMIT`. |

---

## 1. Benchmark

`scripts/generate_benchmark.py` deterministically produces:
* `benchmarks/tasks.jsonl`: **120 tasks**, split **60 dev / 60 test** (i.i.d. shuffled),
  spanning 7 domains: `computation`, `factual`, `multi_hop`, `procedural`,
  `pure_reasoning`, `mixed_compute`, `mixed_factual`.
* `benchmarks/corpus.jsonl`: 20 evidence documents (15 fact-bearing + 5 distractors).
* `benchmarks/skills.json`: 6 skills with triggers, capability targets, and token costs.
* `benchmarks/concepts.json`: 3 distilled protocol rules (dev-derived).

Each task carries latent metadata (`requires`, `difficulty`, `externalizable`,
`support_docs`, `gold_expr`) used **only by the environment**, never by solving
methods. `tests/test_no_oracle_leakage.py` statically enforces this boundary.

---

## 2. Information boundary

A solving method receives `MethodContext.task: PublicTask(id, prompt)` — nothing
else. It cannot inspect ground truth, capability requirements, difficulty, or
supporting document ids. This prevents the most common form of cheating in
scaffolded-small-model demos: giving the orchestrator privileged access to
task structure a real deployment would not have.

---

## 3. Strict token accounting and calibration

`TokenLedger` enforces **once-only, full-system** accounting:
* counted: `model_input`, `model_output`, `router`, `verification`;
* attribution-only (already inside prompt): `retrieval`, `skill`, `tool`,
  `cache`, `scratchpad`.

`TokenUsage.total == TokenLedger.strict_tokens` is checked by `frugal doctor`
and unit tests. The budget constraint is `mean(direct_strong.total_tokens)` on
the same tasks.

All methods use common random numbers (CRN) keyed by task id + attempt. Weak
and strong tiers share the same `seed`, and the `common` noise stream strips
`model_id`, so Gaussian copula noise is **genuinely shared**:
$u=\Phi(\sqrt{\rho}z_c+\sqrt{1-\rho}z_m)$, $\rho=0.55$. Marginal is exactly
Uniform(0,1), so $P(\text{correct})=p$ and weak/strong errors are correlated.
`tests/test_calibration_and_correlation.py` locks both invariants.

**Two calibration bugs were found and fixed by repeated auditing** (see
`docs/RESEARCH_LOG.md`):
1. A weighted-uniform construction (`0.55u_c+0.45u_m`) was not Uniform(0,1)
   and inflated realized accuracy by ~12pp.
2. The `common` stream hashed `model_id` and the strong tier used `seed+1`, so
   `copula_rho` was a no-op. This made the strong baseline look artificially
   weak on the main seed and produced a false positive headline result.

---

## 4. Model calibration (simulator)

| Profile | knowledge | reasoning | computation | planning | format | multi_hop | output tokens | verbosity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `weak-slm-3b` | 0.44 | 0.46 | 0.38 | 0.48 | 0.60 | 0.38 | 85 | 1.00 |
| `frontier-llm` | 0.94 | 0.93 | 0.88 | 0.94 | 0.96 | 0.91 | 170 | 1.35 |

Expected accuracy on held-out test: weak **0.3655**, frontier **0.8512**.
Main-seed realized: `direct_weak` 0.317 @ 136.5t, `direct_strong` 0.917 @ 323.7t.

---

## 5. Tuning protocol (no test leakage)

Full dev sweep and parity-constrained selection log: `results/exo_dev_tuning.json`.

1. `experiments/tune_exo.py` sweeps EXO on **dev only** (60 tasks).
2. Selection rule: **minimum mean tokens subject to accuracy ≥ frontier_dev − 0.02
   and mean tokens < frontier_dev**.
3. `top_k=2` is fixed a priori from the structural requirement that multi-hop
   QA needs at least two evidence passages.
4. Winning config frozen to `benchmarks/exo_config.json`:
   `escalate_threshold=0.25`, `verify_threshold=0.45`, `verification=False`,
   `target_mean_budget=280`, `top_k=2`, `frontier_threshold=0.5`, `bundle_budget=200`.
5. `experiments/run_ablation.py --split test` evaluates all 10 methods once.

`within_mean_budget()` now uses a **persistent environment per method run**, so
`spent_tokens` and `solved_tasks` accumulate across tasks. An earlier version
recreated the environment per task, degenerating the mean-budget governor into
a per-task cap.

---

## 6. Main results (main seed 20261225, held-out test, mechanistic simulation)

From `results/ablation_summary.json`:

| Method | Accuracy | 95% CI | Mean tokens | Ratio vs frontier | Strong calls |
|---|---:|---:|---:|---:|---:|
| `direct_strong` | 0.917 | [0.833, 0.983] | 323.7 | 1.00× | 1.00 |
| `cascade` | 0.917 | [0.833, 0.983] | 496.2 | 1.53× | 0.98 |
| **`exo`** | **0.850** | [0.750, 0.933] | **267.6** | **0.83×** | 0.07 |
| `verification` | 0.567 | [0.433, 0.683] | 421.9 | 1.30× | 0.00 |
| `rag` | 0.550 | [0.433, 0.683] | 310.3 | 0.96× | 0.00 |
| `skills` | 0.500 | [0.383, 0.633] | 188.2 | 0.58× | 0.00 |
| `tools` | 0.467 | [0.350, 0.600] | 139.2 | 0.43× | 0.00 |
| `prompt_program` | 0.383 | [0.267, 0.500] | 180.1 | 0.56× | 0.00 |
| `external_cot` | 0.383 | [0.267, 0.517] | 211.4 | 0.65× | 0.00 |
| `direct_weak` | 0.317 | [0.200, 0.433] | 136.5 | 0.42× | 0.00 |

**Pareto frontier:** `direct_strong`, `direct_weak`, `exo`, `skills`, `tools`.

`EXO` saves **17.3%** tokens but falls **6.7pp** below the frontier, failing
the ≤5pp parity bar on this seed.

### Budget, corpus, cache and stratified sweeps (`results/budget_sweep.json`,
`results/corpus_scaling.json`, `results/cache_amortization.json`,
`results/stratified.json`)

Generated by `experiments/run_budget_sweep.py`: mean-budget curve, naive
sentence-split corpus scaling, plan-cache amortisation, and high- vs
low-externalisability strata.

### Multi-seed robustness (`results/multiseed.json`)
Across 5 seeds `{20261225, 1, 42, 1337, 9999}`: mean gap **+0.063 ± 0.063**,
token saving **+17.3%**, **5/5 under budget**; high-externalisability
stratum (n=55): gap +0.066 ± 0.071, saving +18.3%.

### Oracle ceiling & adversarial audit
* `experiments/oracle_ceiling.py`: exact 0/1 knapsack over escalation using
  latent probabilities. At matched budget (270t), oracle expected accuracy
  **0.8107** vs EXO expected **0.7862** vs weak+scaffold **0.7688** → EXO
  captures **41.5%** of attainable oracle gain (`results/oracle_ceiling.json`).
* `experiments/adversarial_audit.py`: 8 attacks, each with a meta-critique.
  **5 survive, 3 damage** (A1 seed sensitivity, A3 punitive accounting, A5
  optimised frontier). A7 was also fixed to compare expected-to-expected
  accuracy after an earlier single-seed artefact gave >100% captured gain.
* `experiments/strong_baseline_audit.py`: over 15 seeds, `strong + protocol +
  concision` **0.8800 @ 248.7t** beats `weak + EXO` **0.8089 @ 267.6t** on
  both axes (EXO 0/15 accuracy wins). This falsifies the naive headline claim.
  A capability-inflation bug in an earlier "protocol" variant was found and
  removed during meta-audit of A5.

### Negative results (reproducible)
* **Unselective cascade**: 1.53× frontier tokens (98% escalation).
* **Naive corpus scaling** (`results/corpus_scaling.json`): sentence-split
  passages reduce tokens but also reduce accuracy (0.850→0.833 for EXO) because
  top-k slots are consumed by fragments from fewer distinct documents.
* **Plan caching** (`results/cache_amortization.json`): mean tokens decay
  281.8→280.4 as repeat traffic grows (hit rate 0.00→0.86); amortisation is
  modest because cached input is still counted in strict tokens.
* **World-model stress** (`results/world_model_stress.json`): 20/21 under
  budget, **9/21** near parity.

---

## 7. Running real-model experiments

```bash
export FRUGAL_BASE_URL="https://api.openai.com/v1"
export FRUGAL_API_KEY="sk-..."
python experiments/run_real_models.py \
  --weak-model gpt-4o-mini --strong-model gpt-4o \
  --weak-price-in 0.15 --weak-price-out 0.60 \
  --strong-price-in 2.50 --strong-price-out 10.00 \
  --limit 60 --out results/real_ablation

# Format / compression controls
python experiments/run_real_models.py --smoke --limit 4 --methods direct_weak exo \
  --no-escalation --format compact --evidence-budget 80 --out results/real_pilot_compact
```

Harness validation without credentials (single anonymous model, 1 task, 3 calls;
**not** a weak-vs-strong comparison):
```bash
python experiments/run_real_models.py --smoke --limit 1 \
  --methods direct_weak exo direct_strong --out results/real_smoke
```

**Live-API lessons:** (1) the evidence-grounding skill caused the model to
append `(from space_missions)`, breaking exact-match scoring — fixed by citation
stripping in `normalize_answer()`; (2) the anonymous Pollinations endpoint
enforces 1 reply / 45 s per network and returns HTTP 402 `FREE_LIMIT` — the
provider now retries 402/429 with `Retry-after` backoff, but a 20-task pilot
still failed before completion. No real weak-vs-strong claim is made without
user-supplied credentials.

---

## 8. Learned routers, compression, formats & feasibility

### 8.1 Learned capability router (`experiments/train_router.py`, `eval_learned_router.py`)
Ridge regression on 19 public prompt features predicts $p_H-p_L$ using dev
labels only (dev MSE 0.00360). `LearnedRouter` selects $\rho$ on dev and
evaluates on test; across seeds it does **not** robustly beat EXO, so it is
reported as unproven.

### 8.2 Theorem-8 budgeted density router (`experiments/train_budgeted_router.py`)
Fits **two** dev-only ridge models: gain $p_H-p_L$ and per-task extra cost
$t_H^{\text{concise}}-t_L^{\text{scaffold}}$. Ranks by
$\rho(x)=\widehat{\Delta p}(x)/\widehat{\Delta t}(x)$ and selects the threshold
under a strict budget with a **dev-only SEM risk margin** (1.5 × SEM of dev
weak-path tokens = 13.9t). Uses sentence-compressed evidence, compact format
and concise escalation. Held-out test (`results/budgeted_router.json`):

* expected accuracy **0.8374** vs frontier **0.8512** (**gap +1.38pp ≤ 5pp**);
* mean tokens **266.4** vs concise frontier **276.0** (**−3.5%**);
* main-seed realized **0.9167 @ 266.4t**; 15-seed realized mean **0.8478**
  (still below the protocol-optimised frontier's 0.8800).

A post-hoc threshold sensitivity table is reported explicitly as a diagnostic,
**not** a selected configuration.

### 8.3 Evidence compression (`experiments/evidence_compression.py`)
Sentence-level BM25 extraction driven only by the public prompt:
* gold-sentence recall **1.00** at 85t budget (full-doc top-2 recall 1.00);
* injected tokens **99.1 → 63.4** (0.64×);
* accuracy **0.850** identical to full-doc EXO across all 5 tested seeds,
  saving **35.8 tokens**.
Construct validity: corpus is atomic-fact prose (anaphoric fraction 0.0).

### 8.4 Representation formats (`experiments/format_ablation.py`)
Six semantically identical encodings of the same contract + evidence:

| Format | Contract | Evidence | Total | Overhead vs compact |
|---|---:|---:|---:|---:|
| `compact` | 17t | 49t | 66t | 1.00× |
| `prose` | 28t | 51t | 79t | 1.20× |
| `markdown` | 33t | 53t | 86t | 1.30× |
| `yaml` | 31t | 62t | 93t | 1.41× |
| `json` | 34t | 68t | 102t | 1.55× |
| `xml` | 40t | 79t | 119t | 1.80× |

In EXO: compact 223.8t vs XML 270.8t at identical accuracy. The simulator
treats format as cost-only; a `boost_scale` sensitivity sweep reports the
break-even parsing retention without claiming real-model parsing fidelity.

### 8.5 Pre-flight validation (`experiments/preflight_validation.py`)
Dev-measured pre-flight signals scored against test outcomes across 21 worlds:
token headroom predicts budget with **95.2%** accuracy (20 TP, 1 FP); binary
error correlation `rho >= 0.25` predicts parity at only **42.9%** (8 TP, 11 FP).

### 8.6 Feasibility phase diagram (`experiments/feasibility_phase.py`)
42-cell grid over (frontier capability gap $\Delta_H$, frontier verbosity $v_H$)
using expected accuracy on both sides:
* prompt-only `EXO` feasible in **20/42** cells;
* exact knapsack oracle feasible in **38/42** cells.

**Conclusion: the strict inequality is controller-limited, not
scaffolding-limited.**

### 8.7 Overhead tax (`experiments/scaffold_abundance.py`)
| Axis swept | Accuracy | Tokens | Finding |
|---|---:|---:|---|
| `top_k = 0 → 2` | 0.783 → 0.850 | 232 → 268 | +6.7pp for +36t |
| `top_k = 2 → 6` | 0.850 → 0.800 | 268 → 282 | saturation + noise |
| `skill_budget = 0 → 120` | 0.750 → 0.850 | 225 → 262 | +10pp for +37t |
| `verification n_max = 1 → 8` | 0.317 → 0.733 | 163 → 1300 | linear cost, breaks budget at n=2 |
| `external_cot steps = 0 → 16` | 0.383 → 0.383 | 163 → 357 | **0pp gain**, 1.10× budget at 16 steps |

Design rule: **selective information injection (retrieval, skills, compression)
has a steep early return and saturates; blind sampling (Best-of-N, verbose CoT)
has linear token cost with poor return for weak models.**

### 8.8 Second-order falsification (`experiments/deep_falsification.py`)
Questioning our own audit instruments (`results/deep_falsification.json`):
* **D1 domain-cluster bootstrap** (resample 7 domains instead of 60 i.i.d.
  tasks): gap 95% CI `[-0.050, +0.217]`, `P(gap <= 5pp) = 0.492`, saving CI
  `[+0.046, +0.331]`. Token saving is robust; parity is not.
* **D2 16 joint world corners** over `(copula_rho, strong_verbosity, eta_base,
  weakest_weight)`: only **8/16** under budget and **6/16** meet both parity
  and budget. The worst combination is `rho=0`, `verbosity=1.0` (−4.3% saving).
* **D3 IRT link sensitivity** (logistic → probit / clipped-linear): accuracy
  shifts by up to +8.3pp, confirming the world model's link choice is not
  innocuous.

### 8.9 Router ranking vs threshold (`experiments/router_rank_diagnostics.py`)
Compares public-prompt estimators (`gain_only`, `dual_rho`, `confidence_only`)
against true $\rho=(p_H-p_L)/(t_H-t_L)$ on dev and test
(`results/router_rank_diagnostics.json`). On test, `dual_rho` achieves
Spearman `+0.749` and precision@10 `0.70` vs oracle `true_rho`, but escalating
in *true* $\rho$ order up to the concise frontier ceiling yields expected
accuracy **0.8128** vs frontier **0.8512** (gap 3.84pp). This separates the
two bottlenecks: estimator quality is improvable; **the token ceiling itself
binds on this task distribution**.

### 8.10 Real-model pilots (`experiments/run_real_models.py`)
* `results/real_smoke/`: 1-task, 3-method smoke on an anonymous
  OpenAI-compatible endpoint; validated real `usage` accounting and citation
  normalisation. Single model (`openai-fast`), **not** weak-vs-strong evidence.
* `results/real_pilot_prose/`: 4-task format control (`direct_weak` 4/4 @ 83.0t
  vs `exo` 3/4 @ 205.0t, single model). Illustrates that EXO's overhead can
  dominate on short real tasks.
* 20-task pilot aborted with HTTP 402 `FREE_LIMIT` (anonymous rate limit);
  provider now retries 402/429 with `Retry-after` backoff. No real
  weak-vs-strong empirical claim is made without user-supplied credentials.

## 9. Cost-dominated external distillation (`results/external_distillation.json`)

After the user clarified that the economic constraint is **total USD cost**
(weak model may spend more tokens and wall-clock time because its unit price
is lower), `experiments/external_distillation.py` implements and audits
Theorem 9 (`docs/THEORY.md` §7):

* `offline_distill`: teacher protocol cards built once on dev prompts
  (`DistillateBank.build`, $B=\$0.06920$) and amortised over $N$ uses;
  dollar amortisation lives in `meta["cost_usd_allin"]`, never in the token
  ledger.
* `online_teacher_verify`: 6 cheap weak samples + a conservative 164-token
  frontier judge (140 in / 24 out).
* `hybrid_distill`: both plus an optional frontier fallback.

> **Regeneration notice (2026-12-26).** After the batched-sampling refactor
> (`OnlineTeacherVerify` now generates all weak samples before judging, which
> forfeits first-sample early-exit), all cost-dominated JSON results were
> regenerated. The canonical values below supersede earlier rounded numbers in
> §9–§11; every number is reproduced by `make` on the current commit.

Main seed (test $n=60$, legacy `oracle_leaky` judge): `hybrid_distill`
**0.983 @ 1884.5t (5.82× frontier tokens)** at **0.719× frontier cost** vs
`direct_strong` 0.917 @ 323.7t.  15 seeds: **0.961 vs 0.880 accuracy,
0.727× cost, 15/15 cost-dominant feasible, 0/15 token-feasible**.  Seven
meta-audits (M1–M7) locate collapse at judge reliability 0.0 and judge cost ×4.

**Second- and third-order audits (§11–§12) supersede the headline
interpretation:** the legacy judge read `task.answer`, and its `blind_short`
successor still conditioned its verdict on `is_correct`.  The deployable
boundary and corrected accounting are in §11–§12 and
`docs/THIRD_ORDER_AUDIT.md`.

---

## 11. Second-order audit of the judge and the teacher bank

Three audits attack the mechanisms that §9 took on faith:

* `experiments/judge_leakage_audit.py` (`make judge-audit`,
  `results/judge_leakage_audit.json`): introduces `blind_short` and
  `blind_compare`, `judge_capability`, `judge_difficulty_decay`, and
  `sample_rho`.  Honest solve-and-compare costs **2.177×** and fails;
  `blind_short` survives at **0.798×** (0.454× under `per_card`) but
  collapses once capability < 0.4 or weak samples are perfectly correlated.
* `experiments/distillation_construct_validity.py` (`make construct-audit`,
  `results/distillation_construct_validity.json`): shows the four offline
  cards are hand-authored templates (+5.0pp over no-bank), exposes the
  `per_prompt` vs `per_card` build convention, and numerically verifies the
  corrected Theorem-9 floor as $r\to0$.
* `experiments/distillation_fair_baseline.py` (`make fair-baseline`,
  `results/distillation_fair_baseline.json`): gives the frontier the same
  external bundle (0.917 @ 0.857×), stratifies by externalisability (low
  stratum: equal accuracy at 0.449× cost), and produces the 15-cell
  $r\times t_{in}$ feasibility map — **every cell fails at $t_{in}=560$**.

* `experiments/deployable_ceiling.py` (`make deployable`,
  `results/deployable_ceiling.json`): `ToolOracleDistill` removes the frontier
  judge completely (deterministic calculator on 28% of items + weak confidence
  routing + fallback), reaching 0.983 @ 0.167× with calibrated confidence.
  Under realistic overconfidence (`bias=0.20`, `noise=0.25`) over 15 seeds it
  falls to **8/15** feasible (0.0788×), whereas `blind_short` holds **15/15**
  at 0.960 vs 0.880 and 0.454× cost.  Confidence-gating the judge
  (`adaptive_judge_distill`) is worse still at **6/15**: overconfidence
  suppresses the judge calls that would catch the error.

Backed by 7 new regression tests (31/31 passing at the time), including a behavioural
proof that `judge_capability=0` forces blind modes to reject all candidates
while `oracle_leaky` still accepts ~50%, and that zero-judge routing never
emits a `teacher_verify` ledger event.

---

## 12. Third-order audit (2026-12-26, 37 unit tests)

`docs/THIRD_ORDER_AUDIT.md` is the canonical summary of this round. Key commands
and results:

| Make target | Result file | Canonical finding |
|---|---|---|
| `judge-compute` | `judge_compute_audit.json` | `blind_short` is a latent-oracle gate (α-invariant sensitivity 0.6667); honest `blind_coupled` is 15/15 at α≤0.25, 2/15 at α=0.5, 0/15 at α≥0.75 |
| `cost-stress` | `cost_world_stress.json` | 11-parameter joint worlds: honest 4/32 vs latent-oracle 11/32; 7-domain cluster-bootstrap P(feasible)=1.0 at α=0.25, 0.046 at α=0.5 |
| `certs` | `certificate_coverage.json` | after F1 construct repair: gold conjunction recall 0.887, 0% false accept on clean distractors; `cert_first_distill` 0.983 @ 0.183× with judge fallback, 0.950 @ 0.052× with zero judge; 15/15 feasible calibrated + miscalibrated |
| `lit-anchor` | `literature_anchored_audit.json` | κ = 31.38 (one judge ≈ 31 weak samples, 0.203 of a frontier solve); Weaver-style student verifier 0.215× at N=600 vs frontier judge 0.418× (crossover N≈200–300); Theorem 10.2 corrected |
| `compliance` | `compliance_falsification.json` | `boost_scale=0` + miscalibration: frontier judge 0/15 @ 1.302×, `cert_first_distill` 15/15 @ 0.553×, `distilled_verifier_distill` 15/15 @ 0.517× |
| `cert-attack` | `adversarial_certificate_attack.json` | corpus-grounded wrong answers raise conjunction false-accept 0.000 → 0.0755; `cert_first_distill` with judge fallback still 15/15 @ 0.194× |
| `whitebox` | `whitebox_certificate_attack.json` | existential attacker breaks 0/23 exact-certificate tasks but 30/30 extractive grounding tasks; agreement ≥2 lowers analytic false accept to 0.0016 |
| `whitebox-e2e` | `whitebox_endtoend.json` | worst-case injected wrong answers on 30/60 tasks: `agree3 + strict + type` 0.980 @ 0.328×, 15/15; zero-judge `agree2` 0.903 @ 0.087×, 13/15 |
| `judge-whitebox` | `judge_whitebox_audit.json` | `blind_coupled` 0 false accept by selective abstention; forced-choice `blind_compare` over shared corpus pool 0.033 collisions; end-to-end 15/15 for all three surviving architectures |
| `planner` | `planner_calibration.json` | Theorem 13 `frugal plan` held-out (16 worlds): MAE 0.287–0.587, 0–7 false recommendations; screening tool only |
| `bootstrap` | `bootstrap_cis.json` | 7-domain cluster bootstrap (B=2000): `cert_first_distill` gap +0.1025 [0.0677, 0.1399], cost 0.311 [0.176, 0.487], P(feasible)=1.000 |
| `ood` | `ood_generalization.json` | 100 fresh OOD tasks: `cert_first_distill` 0.9493 @ 0.681× (15/15) vs frontier 0.8040; `hybrid_distill` 0.9633 @ 0.991× (9/15) |
| `pricing` | `real_pricing_case_study.json` | 2026-12-27 prices/GPQA: Astra/Luna r=0.0100, gap 5.0pp, Theorem 13 headroom 0.923, max cheap 22,280t/task, max judge input 1,171t |
| `real-cert-pilot` | `real_cert_first_pilot.json` | single-model real-API control loop: cert parsers + strict JSON verdicts (2/2) validated, 0.80 vs 0.80 accuracy at 2.25× tokens, no weak/frontier advantage |
| `real-judge-probe` | `real_judge_probe_v2.json` | real API: 4/4 compliance + 4/4 correct verdicts under strict JSON schema at 62.8 in + 11.0 out tokens (2 paired tasks) |
| `real-calibration` | `real_probe_calibration.json` | real 63+11 footprint: α=0.25 → 15/15 @ 0.570×, α=0.5 → 11/15, α=0.75 → 0/15 |
| `shift` | `distribution_shift_audit.json` | frozen parameters feasible across difficulty, externalisability, 7 domains, retrieval degradation; price ratio r≤0.15 for frontier judge alone, up to 0.50 with certificate pre-filtering |
| `latency` | `latency_accounting.json` | sequential verification 3.5–8.4× slower than frontier; batching cuts to 1.9–3.3× at ~0.06× cheap-tier cost |

| `cost-router` | `cost_router.json` | DEV-tuned 6-rung cascade: TEST 0.9789 @ 0.202× (15/15), OOD 0.9433 @ 0.562× (15/15); 6.7% judge / 5.8% frontier fallback |
| `cost-router-falsify` | `cost_router_falsification.json` | combined worst case collapses consensus rung to 1/15; `robust_no_consensus` 10/15, `cert_first_distill` 14/15, `distilled_verifier_distill` 14/15 |
| `detectability-stress` | `detectability_stress.json` | Zhou-style weak-error detectability sweep (7 levels × 15 seeds): judge-dependent methods fail at det=0.00; stacked hostile regime leaves only `cost_router` 10/15 @ 0.974× |
| `certificate-mix` | `certificate_mix_phase.json` | Theorem 14 observable strata (exact 23 / attribution 30 / none 7): exact vs attribution indistinguishable; 20 fresh OOD certificate-free tasks collapse router to 0/15 @ 1.516× |
| `correlation-phase` | `correlation_phase.json` | Theorem 15: `sample_rho` 0→1 alone does not collapse consensus; `systematic_error=0.8` before `type` repair caused 0.3433 @ 0.284× false accepts, repaired to 0.8133 @ 1.595× |
| `coverage-gated-defence` | `coverage_gated_defence.json` | ninth-order `CoverageGatedRouter` + `type` repair: benchmark clean 15/15 @ 0.295×; OOD cert-free systematic accuracy restored to 0.8133 at 1.595× (0/15) |
| `judge-anchoring` | `judge_anchoring_attack.json` | tenth-order verbosity/anchoring attack: FAR 0.00→0.12 at β=0.30; `hybrid_distill` flips 0/15 @ 1.260× → 13/15 @ 0.896× (cheapness illusion); `judge_bare_answer` fully invariant |
| `soundness-constrained` | `soundness_constrained_feasibility.json` | eleventh-order synthesis (14 regimes × 7 methods × 15 seeds): cheap-error budget overturns 61/624 (9.8%) naive feasibility verdicts; zero sound feasibility on certificate-free OOD |
| `open-ended-defence` | `open_ended_judge_defence.json` | twelfth-order open-ended judge defences: evidence-lock restores β=0 exactly (+24 tokens), bare answer cheapest, 2-vote partial, stacking both loses 3 seeds to cost |
| `deepseek-real` | `deepseek_real_baseline.json`, `deepseek_real_distillation.json`, `deepseek_real_diagnostics.json` | thirteenth-order real DeepSeek API: `cost_router` 0.8667 @ 0.648× vs `pro_low` 0.8167 @ ¥0.003488 (McNemar p=0.375, CFA=0.0167), real `q=0.7333`, judge anchoring not replicated |
| `deepseek-probe` | `deepseek_probe.json` | 8-task initial tier calibration exposing format-contract drift and 512-token reasoning truncation |
---

## 13. Reproducing everything

```bash
make data             # regenerate benchmark
make doctor           # accounting + information-boundary checks
make test             # 52 unit tests (incl. calibration, correlation, honest-judge, certificate, student-verifier, white-box, OOD, pricing, detectability, coverage, anchoring, soundness & real-provider regressions)
make tune             # dev-only EXO tuning
make ablation         # 10-method ablation
make sweep            # budget / corpus / cache / stratified analyses
make multiseed        # 5-seed robustness
make oracle           # exact knapsack oracle ceiling
make strong-audit     # frontier baseline decomposition + 15-seed replication
make audit            # 8 adversarial falsification attacks
make world-stress     # 21 world-model perturbations
make deep-falsify     # cluster bootstrap, joint worlds, link functions
make router-rank      # estimator ranking vs oracle ceiling
make router           # train + evaluate ridge capability router
make budgeted-router  # train + evaluate Theorem-8 density router
make abundance        # overhead-tax curves
make compress         # evidence compression + gold-sentence recall audit
make formats          # representation format ablation
make preflight        # empirical validation of pre-flight criteria
make phase            # feasibility phase diagram
make distill          # cost-dominated external distillation + 7 meta-audits
make judge-audit      # ground-truth leakage & blind-judge audit
make construct-audit  # teacher-bank attribution, build cost, Theorem-9 floor
make fair-baseline    # fair frontier baseline + r x judge-input feasibility map
make deployable       # zero-judge deployable ceiling + confidence miscalibration
make judge-compute    # J4 latent-oracle isolation + honest compute-coupled judge
make cost-stress      # 11-parameter joint world stress + domain cluster bootstrap
make certs            # deterministic certificate coverage and cost economics
make lit-anchor       # literature anchors + Weaver-style student verifier
make compliance       # zero prompt-only compliance + confidence miscalibration
make cert-attack      # corpus-grounded adversarial distractor attack
make shift            # distribution / retrieval / price-ratio shift maps
make latency          # wall-clock latency schedules
make real-judge-probe # real-API constrained verdict probe (rate-limited)
make real-calibration # back-calibrate boundary with measured judge footprint
make whitebox         # F2 white-box adaptive adversary against certificates
make whitebox-e2e     # F2 end-to-end layered defence under injected wrong answers
make judge-whitebox   # F3 selective vs forced-choice judge audit
make planner          # F4 Theorem 13 planner fit + held-out validation
make bootstrap        # F5 domain-cluster bootstrap CIs
make ood              # F5 independent OOD task generator
make pricing          # F6 real 2026 pricing/capability case study
make cost-router      # F5/fifth-order DEV-tuned adaptive router
make cost-router-falsify # fifth-order falsification of the adaptive router
make detectability-stress # sixth-order weak-error detectability sweep (Zhou-style)
make certificate-mix    # seventh-order observable certificate-coverage phase boundary
make correlation-phase  # eighth-order sample correlation + stable misconception attack
make coverage-gated-defence # ninth-order coverage-gated consensus + type repair
make judge-anchoring   # tenth-order short-judge presentation-anchoring attack + bare-answer defence
make soundness-constrained # eleventh-order joint synthesis with cheap-error budget
make open-ended-defence # twelfth-order open-ended judge defences (evidence-lock, votes)
make deepseek-real    # thirteenth-order real DeepSeek API (requires DEEPSEEK_API_KEY)
make figures          # SVG figures
python scripts/check_results.py  # verify all result JSONs are referenced and finite
```
