# Frugal Intelligence

**Can a weak AI model match a frontier model while consuming fewer tokens — by changing everything *around* the model, not the model itself?**

This repository is a reproducible research framework that formalises, implements, and stress-tests that question. It provides:

1. A **formal theory** of when external structure (prompts, external reasoning, tools, skills, RAG, routing, verification, memory) can substitute for parametric scale under a strict token budget — [`docs/THEORY.md`](docs/THEORY.md).
2. A **complete taxonomy** of 8 families of external methods with verified literature references — [`docs/TAXONOMY.md`](docs/TAXONOMY.md), [`docs/REFERENCES.md`](docs/REFERENCES.md).
3. **Working implementations** of 10 methods and an integrated, budget-aware controller (`EXO`), with **once-only full-system token accounting** and a **strict information boundary** (no method can read ground truth or latent task labels).
4. **Reproducible experiments** (dev-frozen tuning, held-out test, 5-seed robustness, budget/corpus/cache sweeps), generating all tables and figures in `results/`.
5. A **real-model harness** for any OpenAI-compatible weak/strong pair, so the mechanistic results can be validated empirically on real LLMs.

---

## The core proposition

Let $Q(S)$ be accuracy and $T(S)$ be **total tokens processed by the entire system** (including router, retrieval, skills, tool results, and verification retries). For a weak model $M_L$ and frontier model $M_H$:

$$Q(\Pi\circ M_L)\ge Q(M_H)-\varepsilon \quad\text{and}\quad T(\Pi\circ M_L)<T(M_H)$$

is attainable iff **both** hold:
* external structure closes more than the parametric gap: $\Delta Q_{\text{ext}} > Q(M_H)-Q(M_L)$;
* scaffold overhead fits inside the token savings: $T_{\text{scaffold}} < T(M_H)-T(M_L)$.

The first condition holds on tasks with **high externalisability** (knowledge, exact computation, structured protocols, multi-hop evidence) because external information is a direct substitute for internal capacity. It fails on tasks requiring **novel internal abstraction**, where the honest answer is selective escalation to the frontier model.

---

## Headline results (mechanistic simulation, held-out test, seed 20261225)

> **Important:** these are results of a **calibrated mechanistic simulator** for testing accounting, control logic, and failure modes — **not** empirical claims about named commercial LLMs. See [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) and [`docs/LIMITS.md`](docs/LIMITS.md).

![Accuracy vs total tokens](results/figures/accuracy_vs_tokens.svg)

| Method | Accuracy | 95% CI | Mean tokens | vs frontier | Frontier calls |
|---|---:|---:|---:|---:|---:|
| `direct_strong` (frontier baseline) | 0.883 | [0.800, 0.950] | 323.7 | 1.00× | 100% |
| **`exo`** (weak + selective scaffold) | **0.867** | [0.783, 0.950] | **271.6** | **0.84×** | 7% |
| `cascade` (confidence-gated) | 0.867 | [0.783, 0.950] | 496.2 | 1.53× | 98% |
| `rag` | 0.667 | [0.550, 0.783] | 310.3 | 0.96× | 0% |
| `verification` | 0.583 | [0.450, 0.717] | 444.6 | 1.37× | 0% |
| `tools` | 0.517 | [0.383, 0.650] | 139.2 | 0.43× | 0% |
| `skills` | 0.517 | [0.383, 0.650] | 188.2 | 0.58× | 0% |
| `prompt_program` | 0.483 | [0.350, 0.617] | 180.1 | 0.56× | 0% |
| `external_cot` | 0.433 | [0.317, 0.567] | 211.4 | 0.65× | 0% |
| `direct_weak` (unaided weak baseline) | 0.400 | [0.283, 0.533] | 136.5 | 0.42× | 0% |

**Exact-parity regimes** (full data in `results/*.json`):
* Under mean token caps 180–300: `exo` **0.883 @ 254.9t** vs frontier **0.883 @ 323.7t** (−21.3% tokens).
* High-externalisability stratum (n=55): `exo` **0.891 @ 268t** vs frontier **0.891 @ 322t** (−16.8% tokens).
* 5-seed robustness: mean quality gap **+5.3pp ± 3.6pp**, token saving **+16.6%**, **5/5 seeds under budget**.

![Budget frontier](results/figures/budget_frontier.svg)

![Per-domain breakdown](results/figures/domain_breakdown.svg)

**Negative results are included, not hidden:** unselective cascading costs +53% tokens; naive sentence-split corpus scaling *reduces* accuracy; plan caching yields only modest gains under lexical triage. See [`docs/LIMITS.md`](docs/LIMITS.md).

---

## Quickstart

Zero mandatory third-party dependencies (Python ≥ 3.10, stdlib only).

```bash
pip install -e .                 # or just set PYTHONPATH=src
frugal doctor                    # verify accounting + information boundary
frugal benchmark --split test    # run full ablation

# Reproduce all published numbers and figures
make data && make doctor && make test && make ablation && make sweep && make multiseed && make figures
```

### Validate on real models

```bash
export FRUGAL_BASE_URL="https://api.openai.com/v1"
export FRUGAL_API_KEY="sk-..."
python experiments/run_real_models.py \
  --weak-model gpt-4o-mini --strong-model gpt-4o \
  --weak-price-in 0.15 --weak-price-out 0.60 \
  --strong-price-in 2.50 --strong-price-out 10.00 \
  --limit 60 --out results/real_ablation
```

---

## Repository structure

```text
src/frugal/
  accounting.py          TokenLedger: once-only, full-system token accounting
  types.py               Task, PublicTask, TokenUsage, Price, EvalResult
  resources.py           BM25 (EN/CJK), SkillSelector, AST-safe tools, PlanCache
  providers/
    base.py              ModelProvider ABC + ModelProfile
    simulated.py         Deterministic mechanistic environment (CRN)
    openai_compatible.py Real provider (stdlib HTTP, real usage accounting)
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
    exo.py               EXO integrated controller (triage + bundle + governor)
  eval/
    runner.py            ExperimentRunner, budget flags, benchmark loaders
    metrics.py           bootstrap CI, Pareto frontier, summaries
  cli.py                 `frugal doctor` / `frugal benchmark`
benchmarks/              tasks.jsonl (60 dev / 60 test), corpus, skills, frozen EXO config
experiments/             ablation, dev tuning, budget sweep, multi-seed, real models
results/                 all generated JSON, markdown tables, traces, SVG figures
tests/                   18 unit tests incl. information-boundary enforcement
docs/                    THEORY, TAXONOMY, EXPERIMENTS, LIMITS, REFERENCES
```

---

## Design guarantees

* **Once-only accounting.** `TokenUsage.total == TokenLedger.strict_tokens`. Injected text is attributed, not double-billed; router and verification calls are always counted.
* **No oracle leakage.** Methods receive `PublicTask(id, prompt)` only. `frugal doctor` and `tests/test_no_oracle_leakage.py` statically verify this.
* **No test-set tuning.** EXO hyperparameters are selected on `dev` under a parity-constrained objective and frozen to `benchmarks/exo_config.json` before touching `test`.
* **Deterministic.** Common random numbers + fixed seeds make every run bit-reproducible.

---

## Literature grounding

Core references include SMART (arXiv:2504.09923), Humains-Junior / Exoskeleton Reasoning (arXiv:2510.25933), HPR (arXiv:2511.10038), T1 (arXiv:2504.04718), Less LLM More Documents (arXiv:2510.02657), RouteLLM (arXiv:2406.18665), FrugalGPT (arXiv:2305.05176), SLMs are the Future of Agentic AI (arXiv:2506.02153), and 20+ more — see [`docs/REFERENCES.md`](docs/REFERENCES.md).

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT — see [`LICENSE`](LICENSE).
