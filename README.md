# Frugal Intelligence

**Can a weak AI model match a frontier model by changing everything *around* the model — under strict full-system accounting, and with two different economic constraints?**

This repository implements 23 external-scaffolding / external-distillation methods and **tries hard to falsify its own claims** across thirteen successive audit orders, including a **real DeepSeek weak/strong API validation**. The answer depends decisively on which constraint is imposed:

| Objective | Constraint | Verdict (mechanistic simulation) |
|---|---|---|
| **Token-dominated** | $T(\Pi\circ M_L) < T(M_H)$ | **Falsified** for the naive claim: a brevity-optimised frontier wins 15/15 seeds over prompt-only `EXO`. |
| **Cost-dominated** | $\mathrm{Cost}(\Pi\circ M_L) < \mathrm{Cost}(M_H)$, tokens/time unrestricted | **Conditionally feasible**: with repaired public-prompt certificates + $k$-sample agreement + a selective frontier judge (or a cheap distilled student verifier), **0.983 / 0.986 vs 0.917** accuracy at **0.183× / 0.215× cost**; **0.950 @ 0.052× with zero frontier calls**, **15/15 seeds even with zero prompt-only compliance and miscalibrated confidence** (`results/certificate_coverage.json`, `results/compliance_falsification.json`). A frontier short judge alone fails that attack (0/15). |

The two results are not contradictory: the first asks the weak system to be more *token-efficient*, the second only asks it to be *cheaper*, which is achievable when $c_L \ll c_H$ and the frontier's intelligence is transferred as reusable artefacts / short judgements / deterministic certificates rather than paid for on every full generation. **Four rounds of self-audit:** (1) the original short judge read `task.answer` (ground-truth leak); (2) `blind_short` still conditioned its verdict on `is_correct` (latent-oracle gate); (3) a genuinely gold-free, compute-coupled judge (`blind_coupled`) survives only within a short output budget; (4) our own certificate parser had two construct bugs (placeholder-as-literal format targets and grounding applied to arithmetic tasks), and its surviving grounding check is an *attribution predicate*, not a soundness certificate under a white-box adversary. The most robust surviving systems therefore use **sound exact certificates + $k$-sample agreement + a selective judge or distilled cheap verifier**, not prompt-only scaffolding. **Twelve further falsification orders** then showed that this verdict is *conditional*, not universal: it requires non-zero public-prompt certificate coverage (Theorem 14, `docs/SEVENTH_ORDER_AUDIT.md`), a low wrong-answer collision rate $q$ for consensus (Theorem 15, `docs/EIGHTH_ORDER_AUDIT.md`–`docs/NINTH_ORDER_AUDIT.md`), presentation-normalised or evidence-locked judging to prevent anchoring from manufacturing a cheapness illusion (Theorems 16 & 19, `docs/TENTH_ORDER_AUDIT.md`–`docs/TWELFTH_ORDER_AUDIT.md`), and a ledger-observable cheap-error budget `cheap_false_accept_rate <= frontier_error_rate + 0.05` (§18, `docs/ELEVENTH_ORDER_AUDIT.md`). On fresh certificate-free OOD traffic no architecture in this framework achieves sound cost dominance. See [`docs/FOURTH_ORDER_AUDIT.md`](docs/FOURTH_ORDER_AUDIT.md), [`docs/THIRD_ORDER_AUDIT.md`](docs/THIRD_ORDER_AUDIT.md) and Theorems 9–19 in [`docs/THEORY.md`](docs/THEORY.md).

### Real DeepSeek weak/strong validation (thirteenth order)

With an actual API pair — `deepseek-flash` (V4.1-Flash, thinking off) as weak tier and
`deepseek-v4-pro` (V4-Pro, `reasoning_effort=low`) as strong tier, billed from true
streaming usage at official CNY peak prices — **cost-dominated external distillation
replicates on real models** (`results/deepseek_real_baseline.json`,
`results/deepseek_real_distillation.json`, `results/deepseek_real_diagnostics.json`,
[`docs/DEEPSEEK_REAL_AUDIT.md`](docs/DEEPSEEK_REAL_AUDIT.md)):

* `cost_router` reaches **0.8667 strict / 0.9000 canonical** at **¥0.002259/task = 0.648×**
  the `pro_low` strong baseline (¥0.003488, 0.8167 strict / 0.8667 canonical), calling the
  strong tier on only 28% of tasks; `cert_first_distill` matches at 0.715×.
  Paired McNemar exact **p = 0.375** (4 rescued / 1 lost, n=60): we claim **cost-dominated
  parity**, not statistically proven superiority.
* `pro_high` (`reasoning_effort=high`) is **28× more expensive** than `flash_none` yet
  *less* accurate (0.8000 vs 0.8167) because heavy reasoning breaks format contracts and
  truncates; `pro_low` is therefore the honest strong baseline.
* Real diagnostics confirm the simulator's sharpest warning: wrong-answer collision rate
  **`q = 0.7333`** across 4 temperatures, so unguarded consensus would be a
  false-accept engine (Theorem 15). The predicate-gated router avoids it and passes the
  cheap-error budget (`CFA = 0.0167 ≤ FE + 0.05`). Conversely, the tenth-order anchoring
  attack did **not** replicate on this real judge (FAR = 0.00, TPR = 0.85).

---

## Formal target

Let $Q(S)$ be accuracy and $T(S)$ be **total tokens processed by the entire system** (router, retrieval, skills, tools, verification retries, escalation, cached prefixes). For a weak model $M_L$ and frontier model $M_H$:

$$Q(\Pi\circ M_L)\ge Q(M_H)-\varepsilon \quad\text{and}\quad T(\Pi\circ M_L)<T(M_H)$$

Two necessary conditions:
* external structure must close more than the parametric gap: $\Delta Q_{\text{ext}} > Q(M_H)-Q(M_L)$;
* scaffold overhead must fit inside the token savings: $T_{\text{scaffold}} < T(M_H)-T(M_L)$.

Theorem 8 (`docs/THEORY.md`) turns the escalation decision into a 0/1 knapsack ranked by **accuracy gain per extra token** $\rho(x)=(p_H(x)-p_L(x))/(t_H(x)-t_L(x))$. Pure confidence cascades waste budget because they ignore $\rho$.

---

## Main results (mechanistic simulation; held-out test, seed 20261225)

> **Scientific status:** these are results of a **calibrated mechanistic simulator** for testing accounting, control logic and failure modes — **not** empirical claims about named commercial LLMs. Every number below is regenerated by `make`-target commands in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

![Accuracy vs total tokens](results/figures/accuracy_vs_tokens.svg)

| Method | Accuracy | 95% CI | Mean tokens | vs frontier | Frontier calls |
|---|---:|---:|---:|---:|---:|
| `direct_strong` (frontier baseline) | 0.917 | [0.833, 0.983] | 323.7 | 1.00× | 100% |
| `cascade` (confidence-gated) | 0.917 | [0.833, 0.983] | 496.2 | 1.53× | 98% |
| **`exo`** (weak + selective scaffold) | **0.850** | [0.750, 0.933] | **267.6** | **0.83×** | 7% |
| `verification` | 0.567 | [0.433, 0.683] | 421.9 | 1.30× | 0% |
| `rag` | 0.550 | [0.433, 0.683] | 310.3 | 0.96× | 0% |
| `skills` | 0.500 | [0.383, 0.633] | 188.2 | 0.58× | 0% |
| `tools` | 0.467 | [0.350, 0.600] | 139.2 | 0.43× | 0% |
| `prompt_program` | 0.383 | [0.267, 0.500] | 180.1 | 0.56× | 0% |
| `external_cot` | 0.383 | [0.267, 0.517] | 211.4 | 0.65× | 0% |
| `direct_weak` (unaided weak baseline) | 0.317 | [0.200, 0.433] | 136.5 | 0.42× | 0% |

**`exo` saves 17.3% of total tokens but falls 6.7pp below the frontier — it fails the ≤5pp parity bar on this seed.** Across 15 seeds the mean gap is **+5.78pp ± 5.27pp**, with only **10/15** seeds meeting both parity and budget (`results/adversarial_audit.json`).

![Budget frontier](results/figures/budget_frontier.svg)

![Per-domain breakdown](results/figures/domain_breakdown.svg)

### The decisive falsification: strengthen the frontier baseline

Giving the frontier the **same** cheap prompt protocol and concision (no capability inflation) yields, over 15 seeds (`results/strong_baseline_audit.json`):

| System | Mean accuracy | Mean tokens |
|---|---:|---:|
| `weak + EXO` | 0.8089 ± 0.0542 | 267.6 |
| `strong direct` | 0.8667 ± 0.0439 | 323.7 |
| **`strong + protocol + concision`** | **0.8800 ± 0.0418** | **248.7** |
| `strong + full EXO bundle` | 0.8822 ± 0.0415 | 321.3 |

`EXO` wins **0/15** on accuracy against the optimised frontier and also costs more tokens. In expectation (latent success probabilities), `EXO` reaches **0.7862** vs frontier **0.8512**; an exact 0/1 knapsack oracle reaches **0.8107** at matched budget, so prompt-only `EXO` captures **41.5%** of attainable oracle gain.

### When *is* the inequality feasible?

`experiments/feasibility_phase.py` maps a 42-cell phase diagram over (frontier capability gap $\Delta_H$, frontier verbosity $v_H$) using **expected** accuracy on both sides (`results/feasibility_phase.json`):

* `EXO` feasible in **20/42** cells — requires $\Delta_H\le-0.05$ and $v_H\ge1.35$.
* **Oracle feasible in 38/42** cells — even against a stronger frontier, provided it is verbose.

**The bottleneck is controller quality, not external scaffolding.** A dev-trained Theorem-8 density router (`budgeted_router`, with per-task gain/cost ridge models, sentence-compressed evidence, compact encoding and concise escalation) selected under a **dev-only SEM budget-risk margin** achieves on held-out test (`results/budgeted_router.json`):

* expected accuracy **0.8374** vs frontier **0.8512** (gap **+1.38pp ≤ 5pp**);
* mean tokens **266.4** vs concise frontier **276.0** (**−3.5%**);
* main-seed realized **0.9167 @ 266.4t**; 15-seed realized mean **0.8478** (still below the protocol-optimised frontier's 0.8800, honestly reported).

### Cost-dominated external distillation (`make distill`)

With the revised constraint — **more tokens and time are allowed, total USD cost must be lower** — the frontier teacher is used as (a) a one-off producer of reusable protocol cards (`DistillateBank`, amortised $B/N$) and (b) a short accept/reject judge over many cheap weak samples.

**Second- and third-order corrections (canonical regenerated values).** The first judge read `task.answer` directly; its replacement `blind_short` still conditioned its verdict on `is_correct` (latent oracle). Under three judge protocols (`make judge-audit`):

| Judge | Accuracy | Tokens | All-in cost × frontier | Cost-dominant |
|---|---:|---:|---:|---|
| `oracle_leaky` (undeployable upper bound) | 0.983 | 1884.5 | 0.719 | upper bound only |
| `blind_short` (latent-oracle gate) | 0.983 | 1944.7 | 0.798 (0.454 under `per_card`) | optimistic only |
| `blind_compare` (honest solve-and-compare) | 0.983 | 2316.7 | **2.177** | **no** |

The fully gold-free `blind_coupled` judge (`make judge-compute`, 15 seeds) is 15/15 feasible at compute exponent $\alpha\le0.25$ (0.990 @ 0.742×) but collapses to 2/15 at α=0.5 and 0/15 at α≥0.75; under 11 joint world perturbations it survives only **4/32** worlds (`make cost-stress`). **Certificate-first + honest judge** (`cert_first_distill`, `make certs`) reaches **0.983 @ 0.183×** after the fourth-order construct repair (zero-judge variant **0.950 @ 0.052×**, 15/15 feasible under both calibrated and miscalibrated confidence), and a **Weaver-style cheap student verifier** (`distilled_verifier_distill`, `make lit-anchor`) reaches 0.986 @ 0.215× at N=600 (frontier judge wins at N=60: 0.438× vs 0.623×). Under zero prompt-only compliance + confidence miscalibration (`make compliance`), only the certificate-based systems survive (15/15) while frontier short judging alone fails (0/15). A real constrained JSON-schema judge probe (`make real-judge-probe`) achieved **4/4 protocol compliance and 4/4 correct verdicts at 62.8 in + 11.0 out tokens**, overturning an earlier 0/4 compliance failure. See [`docs/THIRD_ORDER_AUDIT.md`](docs/THIRD_ORDER_AUDIT.md) for the boundary map and [`docs/FOURTH_ORDER_AUDIT.md`](docs/FOURTH_ORDER_AUDIT.md) for white-box attacks, OOD validation, statistical CIs and real 2026 pricing anchoring.

### Fourth-order audit (white-box adversaries, statistics, real-world anchoring)

* **Construct repair** (`make certs`): format placeholder and misapplied-grounding bugs had rejected 63% of gold answers. After repair, gold conjunction recall rose **0.367 → 0.887** with **0.000** false accept on clean distractors.
* **White-box certificate attack** (`make whitebox`, `whitebox-e2e`): an adversary with full knowledge of `certificates.py` breaks **0/23** exact-certificate tasks but **30/30** extractive grounding tasks. Exact certificates (arithmetic/literal format/type) are sound gates; attribution predicates need $k\ge2$ agreeing samples. Layered `agree3 + strict + type` survives 15/15 seeds at **0.980 @ 0.328×** under injected worst-case wrong answers.
* **Selective judge** (`make judge-whitebox`): `blind_coupled`'s zero false accept is by design (abstain when unsolved), not a simulator accident; forced choice over a shared corpus pool shows 0.033 collisions.
* **Theorem 13 / `frugal plan`** (`make planner`): closed-form layered-verifier economics with an explicit held-out calibration failure (cost-ratio MAE 0.287–0.587, 0–7 false recommendations on 16 held-out worlds) — a triage aid, not a guarantee.
* **Statistical strength** (`make bootstrap`): 7-domain cluster bootstrap (B=2000) gives `cert_first_distill` accuracy 0.9818 [0.9624, 0.9971], gap +0.1025 [0.0677, 0.1399], cost ratio 0.311 [0.1758, 0.4866], **P(parity ∧ cost dominance)=1.000**.
* **Independent OOD generator** (`make ood`, 100 fresh tasks/100 passages): `cert_first_distill` **0.9493 @ 0.681× (15/15)** vs frontier 0.8040; `hybrid_distill` 0.9633 @ 0.991× (9/15).
* **Real 2026-12-27 pricing anchoring** (`make pricing`): GPT-6 Astra ($10/$50, GPQA 96.1%) vs GPT-6 Luna ($0.10/$0.50, GPQA 91.1%) gives **r=0.0100** and a 5 pp gap; under explicit assumptions Theorem 13 headroom is **0.923** (up to 22,280 cheap tokens or 1,171 judge input tokens per 1,200 frontier tokens). The binding constraint is verification reliability on hard questions, not price — **no GPQA parity is claimed**.

### Fifth-order audit: cost-aware adaptive routing (`make cost-router`, `cost-router-falsify`)

`CostAwareRouter` chains all zero-leakage signals into a six-rung per-task
cascade (certificates → weak consensus → cheap student verifier → selective
judge → frontier fallback), with thresholds frozen after DEV-only tuning.
Over 15 seeds: **0.9789 @ 0.202× on TEST** and **0.9433 @ 0.562× on independent
OOD**, 15/15 both; only 6.7% of TEST tasks buy a short frontier judge and 5.8%
fall back to a full frontier solve.  Falsifying it with zero prompt compliance
+ confidence miscalibration + white-box certificate attack *simultaneously*
collapses the cheap consensus rung to **1/15**; disabling that rung
(`robust_no_consensus`) recovers **10/15** at 0.387× clean cost, while
`cert_first_distill` and `distilled_verifier_distill` hold **14/15**.  Weak
self-confidence is an efficient cost lever only when calibrated — see
[`docs/FIFTH_ORDER_AUDIT.md`](docs/FIFTH_ORDER_AUDIT.md).

### Sixth-order audit: weak-error detectability & real-API control loop (`make detectability-stress`, `make real-cert-pilot`)

Following Zhou et al. (ICLR 2026), we added `Task.detectability` and swept it
from 0.00 to 1.00 over 15 seeds (`results/detectability_stress.json`).
Judge-dependent architectures (`distilled_verifier_distill`, `hybrid_distill`)
lose cost dominance first at `det=0.00` (0/15), while certificate-first and
`cost_router` hold 15/15. Under the **stacked hostile regime** (zero compliance
+ miscalibration + `det=0.00`), every method except `cost_router` falls to 0/15
and `cost_router` degrades to 0.8844 @ **0.974× (10/15)** — right at the cost
parity line. The completed real-API single-model pilot
(`results/real_cert_first_pilot.json`, n=10) validates certificate parsers,
strict JSON verdicts (2/2) and once-only usage accounting, but gives
**0.80 vs 0.80 accuracy at 2.25× tokens** (2/2 correct rejections, 0/2
recoveries) and **no weak/frontier advantage claim**. See
[`docs/SIXTH_ORDER_AUDIT.md`](docs/SIXTH_ORDER_AUDIT.md).

### Seventh-order audit: observable certificate coverage (`make certificate-mix`)

Pre-deployment strata from public prompt applicability: `exact` (23 tasks),
`attribution` (30), `none` (7). Surprisingly, `exact_only` (0.122×) and
`attribution_only` (0.137×) are indistinguishable for `cost_router` (15/15
both) — **exact-certificate share alone is not predictive** (`results/certificate_mix_phase.json`).
The sharp boundary is $\pi_0$, the share with *no* applicable predicate: on
20 fresh independent OOD certificate-free tasks `cost_router` collapses to
**0.8233 @ 1.516× (0/15)** and every other architecture is 0/15; this
falsifies the 15/15 @ 0.736× figure obtained by recycling 7 benchmark tasks.
Theorem 14 formalises the coverage condition and makes certificate engineering
(pre-deployment public-prompt redesign) the concrete lever — see
[`docs/SEVENTH_ORDER_AUDIT.md`](docs/SEVENTH_ORDER_AUDIT.md).

### Eighth & ninth-order audit: stable misconceptions and the `type` repair

Introducing `systematic_error` (identical wrong answer across attempts, i.e.
a stable misconception) exposed the deepest construct flaw in our own work:
`sample_rho` alone does not collapse consensus, but a high wrong-answer
collision rate $q$ does. Before repair, `cost_router` fell to **0.3433 @
0.284× (0/15)** on certificate-free OOD tasks (frontier 0.8067) because the
`type` predicate (numeric answer type) accepted `gold ± Δ` as sole accept
evidence. Restricting accept gates to `ACCEPT_PREDICATE_KINDS` and regenerating
all 44 deterministic results restored accuracy to **0.8133 @ 1.595× (0/15)**
and added `CoverageGatedRouter` (23 methods total). Theorem 15 gives the
necessary bound $(1-p_L)q^{k-1}<\epsilon$; see
[`docs/EIGHTH_ORDER_AUDIT.md`](docs/EIGHTH_ORDER_AUDIT.md) and
[`docs/NINTH_ORDER_AUDIT.md`](docs/NINTH_ORDER_AUDIT.md).

### Tenth-order audit: presentation anchoring and the cheapness illusion

Our `blind_coupled` judge was presentation-invariant by construction — a
construct-validity assumption contradicted by the LLM-as-a-judge literature
(verbosity / anchoring bias: Zheng 2023, Saito 2023, Kapetanovic CIKM 2026,
Tapwal 2026). Giving the weak tier a 1.6× verbose confident wrapper around the
*same* answer and biasing the short judge ($\beta=0.30$) raises its false-accept
rate from 0.00 to 0.12 while true accepts stay 0.96. On the benchmark mix
`hybrid_distill` goes from **0/15 @ 1.260×** (0.9600 accuracy) to **13/15 @
0.896×** (0.8867 accuracy): a *spurious* cost-dominance verdict manufactured
by accepting wrong answers and skipping frontier fallback. Theorem 16 shows
that accuracy and cost fall together under anchoring, so the naive
accuracy+-cost predicate is not a sound deployment test without a false-accept
budget. Passing only the normalised bare answer (`judge_bare_answer=True`)
makes every architecture exactly invariant to $\beta$ at zero token cost and
restores `FAR=0.00`; see
[`docs/TENTH_ORDER_AUDIT.md`](docs/TENTH_ORDER_AUDIT.md).

### Eleventh-order synthesis: soundness-constrained feasibility

Combining all failure modes from orders 6–10 across 14 regimes × 7 methods ×
15 seeds (`make soundness-constrained`, `results/soundness_constrained_feasibility.json`)
and adding a ledger-observable cheap-error budget
`cheap_false_accept_rate <= frontier_error_rate + 0.05` overturns **61 of 624
(9.8%)** seed-level naive feasibility verdicts: `hybrid_distill` under
anchoring falls 13→4 seeds, `cost_router` under stable misconceptions 15→10,
and `cert_first_distill` under anchoring 15→12 (restored to 15/15 by
`judge_bare_answer`). On fresh certificate-free OOD traffic **no** architecture
achieves sound cost dominance in any regime. The resulting deployment
checklist is in [`docs/ELEVENTH_ORDER_AUDIT.md`](docs/ELEVENTH_ORDER_AUDIT.md)
and §18 of [`docs/THEORY.md`](docs/THEORY.md).

### Twelfth-order audit: open-ended judge defences

For tasks with no canonical short answer, `judge_bare_answer` is unavailable.
`make open-ended-defence` (`results/open_ended_judge_defence.json`) compares
**evidence-lock** (PROOF-BEFORE-PREFERENCE, +24 verdict tokens) against
**two-vote judging** (2× judge spend) under $\beta=0.30$: evidence-lock exactly
restores the $\beta=0$ operating point (`cert_first_distill` 0.9589 @ 0.658×,
15/15 sound), bare answer remains cheapest (0.9500 @ 0.622×), and stacking both
defences loses three seeds to cost (0.9467 @ 0.923×, 12/15). No defence creates
cost dominance on certificate-free OOD traffic (Theorem 14); see
[`docs/TWELFTH_ORDER_AUDIT.md`](docs/TWELFTH_ORDER_AUDIT.md).

### Other findings

* **Evidence compression** (`results/evidence_compression.json`): sentence-level extraction driven only by the public prompt preserves answer-bearing facts (gold-sentence recall **1.00** at 85t budget), cuts injected tokens **99.1 → 63.4** (0.64×), and keeps identical accuracy **0.850** across all 5 tested seeds while saving **35.8 tokens**.
* **Format is a pure price tax at fixed semantics** (`results/format_ablation.json`): identical contract + evidence payload costs **66t (compact) / 79t (prose) / 102t (JSON) / 119t (XML)** — XML is **1.80×** compact. The simulator cannot measure real parsing fidelity; a sensitivity sweep reports the break-even boost retention.
* **Adversarial audit A1–A8**: 5 survive, **3 damage** (A1 seed sensitivity, A3 punitive accounting, A5 optimised frontier). Each attack carries a meta-critique, and A5 was itself re-audited over 15 seeds.
* **World-model stress (21 perturbed worlds)**: 20/21 under budget, **9/21** near parity (`results/world_model_stress.json`).
* **Pre-flight test validation** (`results/preflight_validation.json`): the token-headroom check predicts budget success with **95.2%** accuracy (20 TP, 1 FP), but the binary error-correlation criterion predicts parity at only **42.9%** — our own diagnostic was falsified and is marked unreliable in `docs/WORLD_MODEL_STRESS.md`.
* **Overhead tax** (`results/scaffold_abundance.json`): retrieval `top_k` 2→6 adds 0pp accuracy for +15t; Best-of-N verification `n=2` already breaks the budget; 16 external-CoT steps add 0pp for +195t.
* **Second-order falsification** (`results/deep_falsification.json`): domain-cluster bootstrap gap CI `[-0.050, +0.217]` with `P(≤5pp parity)=0.492`; only 6/16 joint world perturbations satisfy both parity and budget; link-function choice shifts accuracy up to +8.3pp.
* **Router estimator ceiling** (`results/router_rank_diagnostics.json`): even *oracle-ranked* escalation under the concise frontier token ceiling reaches expected 0.8128 vs frontier 0.8512 — the token budget itself binds on this task distribution.

---

## Quickstart

Zero mandatory third-party dependencies (Python ≥ 3.10, stdlib only).

```bash
pip install -e .                 # or just set PYTHONPATH=src
frugal doctor                    # verify accounting + information boundary
frugal benchmark --split test    # run full ablation

# Reproduce all published numbers and figures
make data && make doctor && make test && make ablation && make sweep && make multiseed \
  && make oracle && make strong-audit && make audit && make world-stress \
  && make budgeted-router && make compress && make formats && make preflight \
  && make phase && make distill && make judge-audit && make construct-audit \
  && make fair-baseline && make deployable && make judge-compute \
  && make cost-stress && make certs && make lit-anchor && make compliance \
  && make cert-attack && make shift && make latency \
  && make whitebox && make whitebox-e2e && make judge-whitebox && make planner \
  && make bootstrap && make ood && make pricing && make cost-router \
  && make cost-router-falsify && make detectability-stress \
  && make certificate-mix && make correlation-phase \
  && make coverage-gated-defence && make judge-anchoring \
  && make soundness-constrained && make open-ended-defence && make figures \
  && python scripts/check_results.py
```

### Validate on real models

```bash
export DEEPSEEK_API_KEY=<your-key>
make deepseek-real   # real weak/strong audit; cached responses make re-runs free
```

```bash
export FRUGAL_BASE_URL="https://api.openai.com/v1"
export FRUGAL_API_KEY="sk-..."
python experiments/run_real_models.py \
  --weak-model gpt-4o-mini --strong-model gpt-4o \
  --weak-price-in 0.15 --weak-price-out 0.60 \
  --strong-price-in 2.50 --strong-price-out 10.00 \
  --limit 60 --out results/real_ablation

# Format / compression controls on real models
python experiments/run_real_models.py --smoke --limit 4 --methods direct_weak exo \
  --no-escalation --format compact --evidence-budget 80 --out results/real_pilot_compact
```

The anonymous Pollinations smoke endpoint is rate-limited (1 reply / 45 s per network); the provider now retries HTTP 402 `FREE_LIMIT` / 429 with `Retry-after` backoff. An initial 4-call unconstrained short-judge probe (`make judge-probe`) found **0/4 ACCEPT/REJECT protocol compliance**; a follow-up 16-call constrained-output probe (`make real-judge-probe`) found **4/4 compliance and 4/4 correct verdicts with strict JSON schema** at 62.8 in + 11.0 out tokens (2 paired tasks — a protocol calibration, not an accuracy claim). The earlier real weak-vs-strong blocker was resolved with a DeepSeek API key: `src/frugal/providers/deepseek.py` streams true usage from `deepseek-flash` / `deepseek-v4-pro` and `make deepseek-real` reproduces the thirteenth-order real-API results without embedding credentials.

---

## Repository structure

```text
src/frugal/
  accounting.py          TokenLedger: once-only, full-system token accounting
  certificates.py        deterministic public-prompt certificates (arithmetic/format/grounding/type)
  types.py               Task, TokenUsage, Price, EvalResult
  features.py            19 public-prompt features for learned routing
  formats.py             6 semantically equivalent encoding formats
  distillation.py        DistillateBank + VerifierBank: amortised teacher artefacts and student-verifier labels
  resources.py           BM25 + EvidenceCompressor, SkillSelector, AST-safe tools, PlanCache
  providers/
    base.py              ModelProvider ABC + ModelProfile
    simulated.py         Deterministic mechanistic environment (CRN + Gaussian copula)
    openai_compatible.py Real provider (stdlib HTTP, real usage accounting, rate-limit backoff)
  methods/
    base.py              Method ABC + strict information boundary
    direct.py            direct_weak / direct_strong baselines
    prompt_program.py    compact directed protocol / concept distillation
    cot_external.py      external scratchpad
    tools.py             deterministic calculator augmentation
    skills.py            budgeted skill routing + causal masking
    rag.py               BM25 retrieval + dynamic context trimming
    verification.py      adaptive-stopping self-consistency
    routing.py           confidence-gated weak→strong cascade
    exo.py               EXO + EXOCompressed integrated controllers
    learned_router.py    LearnedRouter + BudgetedRouter (Theorem 8 density rule)
    distillation.py      OfflineDistill, OnlineTeacherVerify, HybridDistill, ToolOracleDistill,
                         AdaptiveJudgeDistill, CertFirstDistill, DistilledVerifierDistill
  eval/
    runner.py            ExperimentRunner, true batch mean-budget governor, loaders
    metrics.py           bootstrap CI, Pareto frontier, summaries
  certificates.py        exact certificates + attribution predicates + layered checks
  planner.py             Theorem 13 architecture screening + held-out calibration disclosure
  cli.py                 `frugal doctor` / `frugal benchmark` / `frugal plan`
benchmarks/              tasks.jsonl (60 dev / 60 test), corpus, skills, frozen configs
experiments/             ablation, tuning, sweeps, oracle, audits, phase diagram, real models
results/                 all generated JSON, markdown tables, traces, SVG figures
tests/                   52 unit tests incl. boundary, calibration, correlation, honest-judge,
                         certificate, student-verifier, white-box, OOD, router & pricing regressions
docs/                    THEORY, TAXONOMY, EXPERIMENTS, LIMITS, REFERENCES,
                         RESEARCH_LOG, ADVERSARIAL_AUDIT, WORLD_MODEL_STRESS,
                         EXTERNAL_DISTILLATION, JUDGE_AND_CONSTRUCT_AUDIT,
                         THIRD_ORDER_AUDIT, FOURTH_ORDER_AUDIT, FIFTH_ORDER_AUDIT,
                         LITERATURE_AND_COMMUNITY_AUDIT
```

---

## Design guarantees

* **Once-only accounting.** `TokenUsage.total == TokenLedger.strict_tokens`. Injected text is attributed, not double-billed; router and verification calls are always counted.
* **No oracle leakage.** Methods receive `PublicTask(id, prompt)` only. `frugal doctor` and `tests/test_no_oracle_leakage.py` statically verify this.
* **No test-set tuning.** EXO and router hyperparameters are selected on `dev` only and frozen before touching `test`.
* **Calibration regressions in CI.** `tests/test_calibration_and_correlation.py` locks both the Uniform(0,1) calibration and the genuine weak↔strong copula correlation.
* **Deterministic.** Common random numbers + fixed seeds make every run bit-reproducible.

---

## Literature & open-source grounding

58 verified references / projects — including Humains-Junior / Exoskeleton Reasoning (arXiv:2510.25933), SMART (arXiv:2504.09923), HPR (arXiv:2511.10038), Dekoninck et al. on optimal routing/cascading (arXiv:2410.10347), RouteLLM (arXiv:2406.18665), FrugalGPT (arXiv:2305.05176), Singhi et al. on compute-optimal verification (arXiv:2504.01005), Zhou et al. on verification dynamics (arXiv:2509.17995), ProcessBench (arXiv:2412.06559), Weaver (arXiv:2506.18203), Distilling Step-by-Step (arXiv:2305.02301), STaR (arXiv:2203.14465), ReST-EM (arXiv:2312.06585), GSM8K verifiers (arXiv:2110.14168), LLM-as-a-Judge (arXiv:2306.05685), LLMLingua (arXiv:2310.06830), and Reasoning Scaffolding (arXiv:2509.23619) — are listed in [`docs/REFERENCES.md`](docs/REFERENCES.md).

**Important caveat surfaced by our retrospective audit:** Humains-Junior found that *prompt-only* scaffolding on small models was not significant (p = 0.08) without protocol-compliance fine-tuning, whereas our simulator grants prompt-only boosts. All `EXO` accuracy numbers therefore presuppose a protocol-compliant weak executor. Prior art we initially missed, the open-source ecosystem (`lm-sys/RouteLLM`, `BerriAI/liteLLM`, `eth-sri/cascade-routing`, `microsoft/LLMLingua`, `Portkey-AI/gateway`, `vLLM Semantic Router`), and what is genuinely ours are documented honestly in [`docs/LITERATURE_AND_COMMUNITY_AUDIT.md`](docs/LITERATURE_AND_COMMUNITY_AUDIT.md).

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT — see [`LICENSE`](LICENSE).
