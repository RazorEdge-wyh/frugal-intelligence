# Limits, Failure Modes & Deployment Checklist

> An honest research artifact must document where it fails as carefully as
> where it succeeds. This file is the anti-overclaim section.

---

## 1. Where external scaffolding cannot close the gap

1. **Low-externalisability reasoning & seed sensitivity.** Novel abstraction,
   creative synthesis, long-horizon planning with many dependent decisions,
   and unindexed world knowledge have $\eta(x)\approx 0$. In our held-out test
   the low-externalisability stratum has only 5 tasks (EXO `1.000` vs frontier
   `1.000` on the main seed thanks to frontier routing — too small a sample to
   generalise); across 15 seeds the overall accuracy gap is `+4.3pp ± 8.2pp`
   with only 7/15 within 5pp parity (adversarial attack A1). Token saving
   (16.9%) is robust, but **accuracy parity is not seed-robust**. No prompt
   wording substitutes for missing internal capacity here; the only lever is
   selective escalation, which costs frontier tokens.
2. **Exact-match fragility on real models.** Scaffolded prompts change output
   style (citations, commentary, JSON wrappers). A real deployment must
   evaluate with a task-appropriate grader (semantic / unit test / schema
   validator), not raw string equality. See `results/real_smoke/`.
3. **Error propagation in weak chains.** Adding CoT steps to a weak model
   increases the number of opportunities for an early mistake to poison the
   trajectory. SMART's finding that errors concentrate at a few critical steps
   is why selective hinting beats uniform verbose CoT.
4. **Skill negative transfer.** Skills are not uniformly beneficial
   (ASSAY, WebDev-Skills-Bench). Trigger-based routing can activate a skill
   that hurts an easy query; causal masking (`SkillRouted(masked=...)`) is
   necessary once a skill library grows beyond a handful of entries.
5. **Retrieval precision vs. coverage.** Adding more passages is not free and
   is not always beneficial. Our `scale=2/4` sentence-splitting experiment
   *reduced* accuracy while reducing tokens: top-k slots were consumed by
   fragments from fewer distinct documents.
6. **Router errors are asymmetric.** A false-positive escalation wastes
   frontier tokens; a false-negative escalation loses accuracy. Our budget
   sweep shows that a slightly looser mean cap can *lower* accuracy because
   frontier routing occasionally replaces a correct weak answer with an
   incorrect frontier answer (false-positive routing).
7. **Calibration drift.** Confidence thresholds (`escalate_threshold`,
   `frontier_threshold`) depend on the weak model's calibration. On real
   models, self-reported confidence is often uncalibrated; use a trained or
   temperature-scaled router (RouteLLM-style) before production.
8. **A concision-optimised frontier can win the token constraint.** Under
   strict CRN pairing (`results/strong_baseline_audit.json`), reducing frontier
   verbosity 1.35→1.10 cuts its tokens from 323.7→248.7 while keeping accuracy
   0.767. Against that baseline EXO wins accuracy (0.817) but *loses* the
   strict token comparison (274.7 > 248.7). The headline result therefore
   depends on the frontier baseline being verbose — a realistic assumption for
   reasoning models but not a universal one.
9. **The claim depends on once-only accounting.** Attack A3 shows that under
   punitive double-counting of injected text, EXO exceeds the token budget by
   11.8%. Correct accounting is defensible, but results must always be reported
   with the explicit counting convention.

---

## 2. Anti-patterns (observed directly in our ablations)

| Anti-pattern | Observed consequence |
|---|---|
| Escalate to strong whenever weak confidence is low | `cascade` uses 1.53× the frontier token budget |
| Stack all skills + retrieval + CoT + Best-of-N | Overhead tax violates the token constraint |
| Treat retrieved passage tokens as free | Understates cost by 30–50%; or double-counts them and overstates cost by 30–50% |
| Exclude router / verifier calls from accounting | Overstates savings by 20–60% |
| Tune on test | Optimistic bias; our `top_k=1` dev winner lost ~5pp on test |
| Hard per-query token cap | Blocks the single expensive call that rescues a hard query |
| Assume "more documents" means duplicating or splitting text | Can reduce multi-hop coverage (see `results/corpus_scaling.json`) |

---

## 3. What the simulator does *not* establish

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

To turn this into empirical evidence for a specific deployment, run
`experiments/run_real_models.py` with your own model pair and report:
(1) accuracy with 95% CI, (2) strict mean tokens, (3) escalation rate,
(4) per-domain breakdown, (5) cost in USD, and (6) at least 3 seeds / runs.

---

## 4. Production checklist

- [ ] Define the task distribution $\mathcal{D}$ and the acceptance metric
      BEFORE tuning.
- [ ] Fix the frontier baseline's mean tokens on the same held-out split as
      the strict budget.
- [ ] Adopt once-only accounting (count every model call; attribute injected
      text without double-counting).
- [ ] Enforce the information boundary: no orchestrator reads ground truth
      or latent task labels.
- [ ] Calibrate confidence / routing on dev; freeze on test.
- [ ] Implement `SkillSelector` masking and budgeted context trimming.
- [ ] Use a deterministic tool (AST-safe calculator, unit tests, solver)
      whenever the task has a machine-checkable component.
- [ ] Use a mean-budget governor rather than a rigid per-query cap.
- [ ] Monitor false-positive escalation rate and per-domain accuracy drift.
- [ ] Re-measure with a semantic grader on real model outputs.

---

## 5. Suggested next research steps

1. **Real weak/strong pair ablation** with `run_real_models.py` (e.g.
   `Qwen2.5-3B-Instruct` vs `Qwen2.5-72B-Instruct` via vLLM + OpenAI-compatible
   server). This is the single highest-value missing experiment.
2. **Learned capability router** replacing `triage()` + confidence threshold
   with a small preference-trained classifier (RouteLLM style), trained on
   dev query labels.
3. **Causal skill masking** automated via randomized masking on dev, following
   ASSAY, to prune negative-transfer skills.
4. **Verifier-first generation**: obtain a machine-checkable certificate
   before generation, then constrain the weak model to satisfy it.
