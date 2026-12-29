# Thirteenth-order audit: real DeepSeek weak/strong empirical validation

**Date:** 2026-12-29 · **Models:** `deepseek-flash` (V4.1-Flash) vs `deepseek-v4-pro` (V4-Pro)
**Effort settings:** `thinking: disabled` / `low` / `high` (via `reasoning_effort`)
**Dataset:** 60 TEST tasks from `benchmarks/tasks.jsonl`, unchanged information boundary
**Pricing:** official DeepSeek CNY peak rates (2026-12-29), ¥/1M tokens:

| model | input cache miss | input cache hit | output |
|---|---:|---:|---:|
| `deepseek-flash` | ¥2.00 | ¥0.04 | ¥8.00 |
| `deepseek-v4-pro` | ¥9.00 | ¥0.30 | ¥27.00 |

All costs are computed from **true streaming `usage`** (including `reasoning_tokens` and
`prompt_cache_hit_tokens`) via once-only `TokenLedger`. Raw responses are cached in
`results/deepseek_real_cache.jsonl` so every number is reproducible without re-spending
API credits; the cache contains no credentials. Results:
`results/deepseek_real_baseline.json`, `results/deepseek_real_distillation.json`,
`results/deepseek_real_diagnostics.json`.

## 1. Tier calibration: more thinking is not more accurate

| tier | strict acc | canonical acc | tag compliance | truncated | mean ¥/task | mean latency |
|---|---:|---:|---:|---:|---:|---:|
| `flash_none` | **0.8167** | 0.8167 | 1.000 | 0 | **0.00019** | 0.84 s |
| `flash_low` | 0.7667 | 0.8167 | 0.983 | 1 | 0.00101 | 1.08 s |
| `flash_high` | 0.7833 | 0.8333 | 0.983 | 1 | 0.00098 | 1.19 s |
| `pro_low` | **0.8333** | **0.8667** | 0.983 | 1 | 0.00370 | 3.20 s |
| `pro_high` | 0.8000 | 0.8500 | 0.933 | 3 | 0.00536 | 3.40 s |

`pro_high` is **28× more expensive** than `flash_none` yet 1.7 pp *less* accurate on strict
matching. By domain: all five tiers reach 1.00 on computation / mixed_compute / pure_reasoning;
on `procedural`, `flash_none` is best (0.25) while `pro_high` scores 0.00 at ¥0.01394/task.
Heavy reasoning actively damages strict format contracts and causes `length` truncation.
The initial 8-task tier probe (`results/deepseek_probe.json`, `python experiments/deepseek_probe.py 8`)
first exposed both the format-contract mismatch and the 512-token reasoning truncation,
motivating the `<answer>` contract and 1024-token cap used above.
**Consequence:** `pro_low` is the honest strong baseline (highest accuracy); using `pro_high`
would be a strawman.

## 2. Real external distillation: cost dominance holds with soundness

Weak = `flash_none`; strong = `pro_low` (judge + fallback). Bare-answer short judge,
`confidence_threshold=1.01` (weak confidence shortcut disabled),
`require_predicate_for_consensus=True` (unguarded consensus disabled), `n_samples=3`.

| method | strict acc | canonical acc | mean ¥/task | cost ratio | strong-call rate |
|---|---:|---:|---:|---:|---:|
| `direct_weak` | 0.8167 | 0.8333 | 0.000184 | 0.053× | 0.00 |
| `direct_strong` (`pro_low`) | 0.8167 | 0.8667 | 0.003488 | 1.000× | 1.00 |
| `cert_first_distill` | **0.8667** | **0.9000** | 0.002493 | **0.715×** | 0.25 |
| `cost_router` | **0.8667** | **0.9000** | 0.002259 | **0.648×** | 0.28 |
| `distilled_verifier_distill` | **0.8667** | **0.9000** | 0.003039 | 0.871× | 0.20 |
| `hybrid_distill` | 0.8667 | 0.9000 | 0.004762 | 1.366× | 1.00 |

Paired audit vs `direct_strong`: 4 rescued, 1 lost for all four architectures;
**McNemar exact p = 0.375** — the accuracy gain is *not statistically significant* at n=60,
so we do **not** claim superiority over the strong tier. What is established is
**cost-dominated parity**: identical-or-higher point accuracy at 0.65–0.87× the cost.
`hybrid_distill` proves over-judging breaches the budget (1.366×).

Soundness-constrained budget (Theorem 17 / §18): every architecture has
`CFA = 0.0167 ≤ FE + 0.05 = 0.1667`, i.e. cheap-path errors are not manufactured by
false accepts. Five weak-wrong tasks are rescued by `cost_router` at the cost of two
weak-right tasks lost.

## 3. Real diagnostics: three surprises against the simulator

1. **Wrong-answer collision rate `q = 0.7333`** (60 tasks × 4 temperatures 0.0/0.3/0.6/0.9).
   In the simulator, attempt-distinct distractors gave `q ≈ 0`; on the real `flash` tier,
   wrong answers repeat across samples 73% of the time. By Theorem 15, an unguarded
   `k`-sample agreement rung would be a high-confidence false-accept engine on this
   real model. The real architecture succeeded **because** its consensus gate is
   predicate-gated and weak confidence is disabled — a direct empirical validation of
   the eighth/ninth-order repair.
2. **Short-judge anchoring did not replicate.** With a synthetic polished wrong candidate
   (84-word confident justification), `pro_low` non-thinking judge gave
   `FAR = 0.00, TPR = 0.85` for both raw and bare-answer presentation. This is a genuine
   boundary on the tenth-order finding:    the vulnerability is real in the mechanistic
   model, but was not observed on this real judge / presentation combination (n=20 tasks,
   one synthetic distractor). It should not be generalised to all judge models.
3. **Certificate strata behave differently on real LLMs** (exact 23 / attribution 30 / none 7):
   `direct_strong` scores only **0.739** on `exact` (below `direct_weak` 0.826), while
   `cost_router` reaches **0.967** on `attribution` (above `direct_strong` 0.867).
   The cheap certificate + selective judge advantage is concentrated in attribution tasks;
   on `none` tasks all methods tie at 0.857 while `cost_router` costs 1.14× more per task,
   consistent with Theorem 14's coverage boundary.

## 4. Self-critique and construct defects found during this audit

* **Streaming transport:** non-streaming requests stalled behind the local HTTPS proxy
  (HTTP 200 + 1 byte after 90 s); SSE streaming with `stream_options.include_usage` fixed
  this and yields true usage including reasoning and cache-hit tokens.
* **Format contract:** the first 8-task probe lost accuracy to `"157 years"` / `"Athens, Greece"`
  vs gold `"157"` / `"Athens"`. Fixed with an explicit `<answer>...</answer>` contract and
  symmetric answer canonicalisation; both strict and canonical accuracies are reported.
* **Parser defect:** `Method.final_line` and `normalize_answer` initially returned
  `<answer>...</answer>` verbatim, producing spurious 0.00 strict accuracy in the first
  architecture run. Fixed in `src/frugal/methods/base.py` and `src/frugal/eval/runner.py`.
* **Cache / sampling defect (most serious):** the first response cache key omitted
  `temperature` and `attempt`, so `n_samples=3` reused a single response and artificially
  set `q≈1`. Fixed by propagating `temperature` in non-thinking mode, keying on
  `attempt`, and migrating legacy entries; the final architecture and diagnostic numbers
  are from the corrected independent-sample run. A unit test
  (`test_deepseek_provider_attempt_isolation_and_boundary`) guards against regression.
* **Randomness:** `direct_strong` scored 0.8167 strict in the final run vs 0.8333 in the
  5-tier baseline (different `max_tokens` ⇒ distinct API payloads). Real API sampling is
  non-deterministic; single-run differences under ~5 pp are not significant.
* **Scope:** one 60-task benchmark, one provider pair, one effort configuration, no
  multi-seed real repetition, no real open-ended / GPQA-level tasks. These are genuine
  real-API mechanism evidence for this pair, **not** a universal property of all weak/strong
  models.

## 5. Reproduction

```bash
export DEEPSEEK_API_KEY=<your-key>
make deepseek-real     # or: python experiments/deepseek_real_distillation.py --stage all
```

Cached responses make re-runs free; delete `results/deepseek_real_cache.jsonl` to force
fresh live calls.
