# Experimental Protocol & Reproducibility

## 0. Honest framing

This repository contains **two kinds of evaluation**, kept strictly separate:

| Kind | Script | Status |
|---|---|---|
| Mechanistic simulation | `experiments/run_ablation.py`, `run_budget_sweep.py`, `run_multiseed.py` | Fully reproducible offline, deterministic; models the *accounting and control logic* of scaffolding, calibrated to published literature. **Not** empirical evidence about named LLMs. |
| Real-model evaluation | `experiments/run_real_models.py` | Calls any OpenAI-compatible weak/strong model pair with real API usage accounting. Requires user-supplied credentials. A single-model smoke test (`results/real_smoke/`) validates the harness. |

---

## 1. Benchmark

`scripts/generate_benchmark.py` deterministically produces:
* `benchmarks/tasks.jsonl`: **120 tasks**, split **60 dev / 60 test** (i.i.d. shuffled),
  spanning 7 domains:
  `computation` (24), `factual` (20), `multi_hop` (16), `procedural` (20),
  `pure_reasoning` (20), `mixed_compute` (10), `mixed_factual` (10).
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
task structure that a real deployment would not have.

The mechanistic environment (`SimulatedProvider`) uses latent task properties
only to simulate the generative process, exactly as the real world does.

---

## 3. Strict token accounting

`TokenLedger` enforces **once-only, full-system** accounting:
* counted: `model_input`, `model_output`, `router`, `verification`;
* attribution-only (already inside prompt): `retrieval`, `skill`, `tool`,
  `cache`, `scratchpad`.

The budget constraint is defined from the frontier baseline on the **same
tasks**: `budget = mean(direct_strong.total_tokens)`. This directly encodes the
user's requirement ("tokens consumed lower than the advanced AI").

All methods use common random numbers (CRN) keyed by task id + attempt, with
partially correlated model-specific noise, so paired method comparisons have
low variance without nesting weak errors inside strong errors.

---

## 4. Model calibration (simulator)

| Profile | knowledge | reasoning | computation | planning | format | multi_hop | output tokens | verbosity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `weak-slm-3b` | 0.44 | 0.46 | 0.38 | 0.48 | 0.60 | 0.38 | 85 | 1.00 |
| `frontier-llm` | 0.94 | 0.93 | 0.88 | 0.94 | 0.96 | 0.91 | 170 | 1.35 |

Calibrated so that on the held-out test split the frontier model achieves
~0.88 accuracy at ~324 tokens and the unaided weak model ~0.40 at ~137 tokens
— a realistic capability gap with a ~2.4× token price ratio.

---

## 5. Tuning protocol (no test leakage)

1. `experiments/tune_exo.py` sweeps the EXO controller on **dev only** (60 tasks).
2. Selection rule: **minimum mean tokens subject to accuracy ≥ frontier_dev − 0.02
   and mean tokens < frontier_dev**.
3. `top_k=2` is fixed a priori from the structural requirement that multi-hop
   QA needs at least two evidence passages (dev tuning confirmed no loss).
4. The winning config is frozen to `benchmarks/exo_config.json`.
5. `experiments/run_ablation.py --split test` evaluates all 10 methods once.

---

## 6. Main results (main seed 20261225, held-out test, mechanistic simulation)

Reproduced from `results/ablation_summary.json`:

| Method | Accuracy | 95% CI | Mean tokens | Ratio vs frontier | Strong calls |
|---|---:|---:|---:|---:|---:|
| `direct_strong` | 0.883 | [0.800, 0.950] | 323.7 | 1.00× | 1.00 |
| `exo` | **0.867** | [0.783, 0.950] | **271.6** | **0.84×** | 0.07 |
| `cascade` | 0.867 | [0.783, 0.950] | 496.2 | 1.53× | 0.98 |
| `rag` | 0.667 | [0.550, 0.783] | 310.3 | 0.96× | 0.00 |
| `verification` | 0.583 | [0.450, 0.717] | 444.6 | 1.37× | 0.00 |
| `tools` | 0.517 | [0.383, 0.650] | 139.2 | 0.43× | 0.00 |
| `skills` | 0.517 | [0.383, 0.650] | 188.2 | 0.58× | 0.00 |
| `prompt_program` | 0.483 | [0.350, 0.617] | 180.1 | 0.56× | 0.00 |
| `external_cot` | 0.433 | [0.317, 0.567] | 211.4 | 0.65× | 0.00 |
| `direct_weak` | 0.400 | [0.283, 0.533] | 136.5 | 0.42× | 0.00 |

**Pareto frontier:** `direct_strong`, `exo`, `tools`, `direct_weak`.

### Exact-parity regimes (`results/budget_sweep.json`, `results/stratified.json`)
* Mean token cap 180–300: EXO `0.883 @ 254.9t` vs frontier `0.883 @ 323.7t`
  (**exact parity, −21.3% tokens**).
* High-externalisability stratum (n=55, `externalizable >= 0.65`):
  EXO `0.891 @ 268t` vs frontier `0.891 @ 322t` (**exact parity, −16.8% tokens**).

### Multi-seed robustness (`results/multiseed.json`)
Across 5 seeds `{20261225, 1, 42, 1337, 9999}`:
* overall quality gap `+0.053 ± 0.036`, token saving `+16.6%`,
  **5/5 seeds under the frontier token budget**;
* high-externalisability gap `+0.047 ± 0.042`, saving `+17.5%`.

### Negative results (reproducible)
* **Unselective cascade** (`cascade`): −1.7pp accuracy vs frontier but
  **+53% tokens**, because confidence-gated escalation fires on ~98% of tasks.
* **Naive corpus scaling** (`results/corpus_scaling.json`): splitting documents
  into sentences reduces tokens (310→263 for RAG) but *reduces* accuracy
  (0.667→0.517): more passages ≠ more multi-hop coverage.
* **Plan caching** (`results/cache_amortization.json`): with an LLM planner,
  mean tokens decay 316.4→303.3 as repeat traffic grows (cache hit rate
  0.00→0.82); amortisation is real but modest because cached input is still
  counted in strict tokens.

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
```

Harness validation without credentials (single anonymous model, 1 task, 3 calls;
**not** a weak-vs-strong comparison):
```bash
python experiments/run_real_models.py --smoke --limit 1 \
  --methods direct_weak exo direct_strong --out results/real_smoke
```

**Lesson learned from the live-API smoke test:** the evidence-grounding skill
caused the real model to append `(from space_missions)` to its answer, which
broke exact-match scoring despite being semantically correct. We added
citation stripping to `normalize_answer()` in `src/frugal/eval/runner.py`.
This is the kind of protocol bug that offline simulation alone cannot reveal —
which is why the real-provider harness is part of the repository.

---

## 8. Reproducing everything

```bash
make data        # regenerate benchmark
make doctor      # accounting + information-boundary checks
make test        # 18 unit tests
make ablation    # full 10-method ablation
make sweep       # budget / corpus / cache / stratified analyses
make multiseed   # 5-seed robustness
make figures     # SVG figures
```
