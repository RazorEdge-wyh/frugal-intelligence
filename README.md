# Frugal Intelligence

English | [中文](README_zh.md)

Code for studying whether external scaffolding and external distillation can make a weak language model competitive with a frontier model at lower total cost.

The repository contains a benchmark (60 dev / 60 test tasks), 23 methods, a calibrated mechanistic simulator for controlled stress tests, and scripts for running a real weak/strong model pair (`deepseek-flash` vs `deepseek-v4-pro`) through the DeepSeek API. Costs are computed from per-call token usage with once-only accounting: router, retrieval, retry, verification and teacher-build tokens are each billed once and never double-counted.

## Method

We compare systems under two constraints:

- Token-dominated: $Q(\Pi \circ M_L) \ge Q(M_H) - \varepsilon$ and $T(\Pi \circ M_L) < T(M_H)$. External structure must improve accuracy while spending fewer total tokens than the frontier baseline.
- Cost-dominated: $Q(\Pi \circ M_L) \ge Q(M_H) - \varepsilon$ and $\mathrm{Cost}(\Pi \circ M_L) < \mathrm{Cost}(M_H)$. The weak tier may spend more tokens and wall-clock time as long as total spend stays below the strong baseline.

Under cost-dominated constraints, the strongest methods chain four stages: (1) deterministic public-prompt certificates (safe arithmetic evaluation, literal format contracts), (2) predicate-gated $k$-sample agreement over weak outputs, (3) a selective short judge (frontier or distilled student verifier) that sees only the normalised candidate answer, and (4) a frontier fallback.

The simulator is also used to test when these systems fail: unguarded consensus under stable misconceptions, judge anchoring on verbose wrong answers, certificate-free out-of-distribution traffic, and cases where a permissive judge lowers both cost and accuracy. A deployment candidate is accepted only if its cheap false-accept rate satisfies $\mathrm{CFA} \le \mathrm{FE} + \delta$ on held-out data.

<img src="results/figures/accuracy_vs_tokens.svg" width=60%>

## Results

Simulator numbers below come from the calibrated mechanistic environment, not from commercial LLMs. They test control logic and accounting rules; the DeepSeek section tests a real model pair.

### Token-dominated (mechanistic simulator)

Giving the frontier model the same concise prompt protocol and concision constraint as the weak system yields, over 15 seeds (`results/strong_baseline_audit.json`):

| system | accuracy | mean tokens |
|---|---:|---:|
| `weak + EXO` | 0.8089 ± 0.0542 | 267.6 |
| `strong direct` | 0.8667 ± 0.0439 | 323.7 |
| `strong + protocol + concision` | 0.8800 ± 0.0418 | 248.7 |

Prompt-only scaffolding does not beat a concision-optimised frontier on total tokens. A learned density router (`budgeted_router`, ranked by expected gain per extra token) closes most of the expected gap (0.8374 vs 0.8512, −3.5% tokens on `results/budgeted_router.json`) but remains below the protocol-optimised frontier on realized 15-seed accuracy.

### Cost-dominated (mechanistic simulator)

After removing ground-truth leakage from the judge and restricting accept evidence to exact certificates plus agreement-gated attribution predicates:

- `cert_first_distill` reaches 0.983 accuracy at 0.183× frontier cost on the benchmark mix. A zero-judge variant reaches 0.950 at 0.052× cost and survives zero prompt-only compliance and miscalibrated confidence (15/15 seeds; `results/certificate_coverage.json`, `results/compliance_falsification.json`).
- `distilled_verifier_distill` (student verifier) reaches 0.986 at 0.215× cost when amortised over N=600 tasks; a frontier short judge is cheaper at N=60. Crossover is around N ≈ 200–300 (`results/literature_anchored_audit.json`).
- `cost_router` (DEV-tuned layered cascade) reaches 0.9789 at 0.202× cost on TEST (`results/cost_router.json`), but loses cost dominance under stacked compliance, calibration and certificate attacks (`results/cost_router_falsification.json`).
- On fresh certificate-free OOD traffic (share of tasks with no usable predicate $\pi_0 = 1$), no architecture in this codebase achieves sound cost dominance (`results/certificate_mix_phase.json`, `results/soundness_constrained_feasibility.json`).
- Without bare-answer normalisation, judge anchoring ($\beta = 0.30$) flips `hybrid_distill` from 0/15 to 13/15 naive feasibility verdicts while lowering accuracy. Passing only the bare normalised answer removes this effect at zero extra token cost (`results/judge_anchoring_attack.json`). Adding the cheap-error budget overturns 61 of 624 naive feasibility verdicts (`results/soundness_constrained_feasibility.json`). For open-ended answers where stripping text is not possible, evidence-lock and two-vote judging work at higher token cost; stacking them can breach the budget (`results/open_ended_judge_defence.json`).

### Real DeepSeek pair (60 held-out test tasks)

Weak tier: `deepseek-flash` with thinking disabled. Strong tier: `deepseek-v4-pro` with `reasoning_effort=low`. Billing uses streaming `usage` at official CNY peak prices. Raw responses are cached in `results/deepseek_real_cache.jsonl`, so re-running the analysis replays from cache without new API calls. Details: [`docs/DEEPSEEK_REAL_AUDIT.md`](docs/DEEPSEEK_REAL_AUDIT.md).

Tier calibration (`results/deepseek_real_baseline.json`):

| tier | strict accuracy | canonical accuracy | mean CNY / task |
|---|---:|---:|---:|
| `flash_none` | 0.8167 | 0.8167 | 0.00019 |
| `flash_low` | 0.7667 | 0.8167 | 0.00101 |
| `flash_high` | 0.7833 | 0.8333 | 0.00098 |
| `pro_low` | 0.8333 | 0.8667 | 0.00370 |
| `pro_high` | 0.8000 | 0.8500 | 0.00536 |

`pro_high` costs 28× more than `flash_none` and is slightly less accurate under strict format matching because long reasoning outputs break format contracts and hit the token cap. `pro_low` is therefore used as the strong baseline.

External distillation results (`results/deepseek_real_distillation.json`):

| method | strict accuracy | canonical accuracy | CNY / task | cost ratio | strong-call rate |
|---|---:|---:|---:|---:|---:|
| `direct_weak` | 0.8167 | 0.8333 | 0.000184 | 0.053× | 0.00 |
| `direct_strong` (`pro_low`) | 0.8167 | 0.8667 | 0.003488 | 1.000× | 1.00 |
| `cost_router` | 0.8667 | 0.9000 | 0.002259 | 0.648× | 0.28 |
| `cert_first_distill` | 0.8667 | 0.9000 | 0.002493 | 0.715× | 0.25 |
| `distilled_verifier_distill` | 0.8667 | 0.9000 | 0.003039 | 0.871× | 0.20 |
| `hybrid_distill` | 0.8667 | 0.9000 | 0.004762 | 1.366× | 1.00 |

Paired comparison against `direct_strong`: 4 tasks rescued, 1 lost, McNemar exact $p = 0.375$. This supports cost-dominated parity (same or higher point accuracy at 0.65–0.87× cost), not statistically significant superiority at $n = 60$. Cheap false-accept rate is $\mathrm{CFA} = 0.0167$, within the $\mathrm{FE} + 0.05 = 0.1667$ budget.

Two diagnostics differ from simulator defaults (`results/deepseek_real_diagnostics.json`):

1. Wrong-answer collision rate $q$ (probability that two wrong samples give the same answer string) is 0.7333 on `flash` across four temperatures, versus $q \approx 0$ in the simulator. Unguarded self-consistency is unsound here; the consensus gate must be tied to predicates.
2. The short-judge presentation-anchoring attack from simulation did not reproduce on this `pro_low` judge: with 84-word polished wrong candidates, false accept rate was 0.00 and true accept rate 0.85 for both raw and bare presentation.

## Setup

Requires Python >= 3.10. The runtime uses only the standard library; `pytest` is only needed for tests.

```bash
git clone https://github.com/RazorEdge-wyh/frugal-intelligence.git
cd frugal-intelligence
pip install -e ".[dev]"
frugal doctor
pytest -q tests
```

## Running experiments

### Simulator

Simulator experiments run offline on CPU and write JSON files to `results/`:

```bash
make ablation            # main test-split ablation
make strong-audit        # EXO vs concision-optimised frontier, 15 seeds
make budgeted-router     # density-based token-budget router
make certs               # certificate coverage and cert-first distillation
make lit-anchor          # student verifier vs frontier judge, N sweep
make cost-router         # layered cost-aware router
make judge-anchoring     # presentation-anchoring attack and bare-answer defence
make soundness-constrained
make open-ended-defence
make figures             # regenerate results/figures/*.svg
python scripts/check_results.py
```

See [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for all `make` targets and scripts.

### Real DeepSeek API

```bash
python experiments/deepseek_real_distillation.py --stage baseline
python experiments/deepseek_real_distillation.py --stage architectures
python experiments/deepseek_real_distillation.py --stage diagnostics
# or all stages:
make deepseek-real
```

For other OpenAI-compatible endpoints, `experiments/run_real_models.py` takes `FRUGAL_BASE_URL`, `FRUGAL_API_KEY` and model/price flags.

## Repository layout

```text
benchmarks/          tasks.jsonl (60 dev / 60 test), retrieval corpus, frozen configs
docs/                theory, limits, references, experiment index and audit reports
experiments/         simulator and real-API experiment scripts
results/             generated JSON results, traces and SVG figures
scripts/             benchmark generation, figure plotting, result reference check
src/frugal/          methods, providers (simulated, OpenAI-compatible, DeepSeek), certificates, ledger, CLI
tests/               unit and invariant tests
```

Key documents:

- [`docs/THEORY.md`](docs/THEORY.md) — formal setup, feasibility conditions and Theorems 8–19
- [`docs/LIMITS.md`](docs/LIMITS.md) — known limits, failed claims and what is not proven
- [`docs/EXTERNAL_DISTILLATION.md`](docs/EXTERNAL_DISTILLATION.md) — external distillation methods and judge protocols
- [`docs/TAXONOMY.md`](docs/TAXONOMY.md) — taxonomy of external scaffolding approaches
- [`docs/LITERATURE_AND_COMMUNITY_AUDIT.md`](docs/LITERATURE_AND_COMMUNITY_AUDIT.md) — prior work and overlap with open-source projects
- [`docs/REFERENCES.md`](docs/REFERENCES.md) — references
- [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md) — chronological log of experiments and corrections

## License

MIT with an Anthropic/Claude restriction (source-available). Commercial use, modification, distribution and sublicensing are permitted, excluding Anthropic PBC and any use in developing, training, evaluating or providing Claude. See [LICENSE](./LICENSE).

## Citation

```bibtex
@software{frugal_intelligence2026,
  title={Frugal Intelligence: External Scaffolding and Distillation Under Cost Constraints},
  author={RazorEdge-wyh},
  year={2026},
  url={https://github.com/RazorEdge-wyh/frugal-intelligence}
}
```
