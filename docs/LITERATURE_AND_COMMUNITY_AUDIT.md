# Literature & Open-Source Community Audit (2026-12-26)

This document is a **retrospective audit of our own research route**, written in
response to the question: *did we stand on the shoulders of giants, and did we
actually read the literature and the open-source community rather than working
in a vacuum?* It records both what was genuinely aligned with prior art and what
was missed or contradicted by it. All claims here were checked against primary
sources (arXiv abstract/PDF pages, official project docs and GitHub READMEs) on
2026-12-26.

---

## 1. Did we stand on the shoulders of giants? — Partly, and mostly on the right ones

The core framing of this repository is directly derived from published work:

| Our component | Prior art it stands on | Alignment |
|---|---|---|
| `EXO` selective directed scaffold | **Humains-Junior / Exoskeleton Reasoning** (arXiv:2510.25933) | Direct: minimal validation scaffold before synthesis, ~3–5% token overhead, ±5pp TOST equivalence bar |
| Selective intervention at uncertain steps | **SMART: Small Reasons, Large Hints** (arXiv:2504.09923) | Direct: inject strong guidance only at uncertain steps |
| Critical-token / sparse difficulty view | **HPR: Efficient Thought Space Exploration** (arXiv:2511.10038) | Direct: strategic intervention instead of exhaustive sampling |
| Prompt-program compilation | **DSPy** (arXiv:2310.03714) | Conceptual: declarative prompt programs |
| Deterministic calculation offload | **PAL** (arXiv:2211.10435), **PoT** (arXiv:2211.12588), **ReAct** (arXiv:2210.03629) | Direct |
| Confidence-gated escalation | **FrugalGPT** (arXiv:2305.05176) | Direct: cascade with learned stop/escalate scoring |
| Learned router / Theorem 8 knapsack | **RouteLLM** (arXiv:2406.18665) and **Dekoninck et al., ICML 2025** (arXiv:2410.10347) | Same optimisation family (see §3) |
| Evidence compression | **LLMLingua / LongLLMLingua / LLMLingua-2** (arXiv:2310.06830, 2310.06839, 2403.12968) | Same objective; our implementation is a much simpler sentence-level BM25 baseline |

**Verdict:** the research problem and the main mechanism were NOT invented in
isolation. The single most important empirical reference — Humains-Junior — was
already cited and named in the controller (`EXO`).

---

## 2. The contradiction we failed to take seriously until this audit

Humains-Junior (arXiv:2510.25933) reports a result that **directly challenges our
world model**:

> Prompt-only scaffolding alone on the small model was **not significant (p = 0.08,
> +3.5pp)**; fine-tuning for *protocol compliance* alone added **0.0pp**; the two
> together produced **+17.7pp (p < 0.001)** and ~25% lower variance.

Our simulator grants `EXO` knowledge/planning/multi-hop capability boosts from a
prompt-only protocol and compressed evidence **without any protocol-compliance
training**. That is a stronger assumption than the cited paper's own empirical
finding supports. Consequences:

1. All `EXO` accuracy numbers are conditional on a **protocol-compliant weak
   executor** (e.g. an SLM behaviourally fine-tuned to follow the scaffold, or a
   sufficiently instruction-following small model), NOT an arbitrary off-the-shelf
   3B model with a prompt.
2. This is now recorded as a first-class construct-validity limit in
   `docs/LIMITS.md` (L-9) and is the #1 prerequisite for any real-model
   replication.
3. The honest interpretation of our negative result becomes *stronger*, not
   weaker: even granting the weak model a **more favourable** prompt-only
   scaffold than Humains-Junior observed, a concision-optimised frontier still
   dominates on this benchmark.

---

## 3. What we missed (and have now added as prior art)

These were **not** in `docs/REFERENCES.md` when the main experiments were run.
They are now added and positioned honestly:

* **Dekoninck, Baader & Vechev (ICML 2025), *A Unified Approach to Routing and
  Cascading for LLMs*** (arXiv:2410.10347, `github.com/eth-sri/cascade-routing`).
  This is the closest formal prior art to our Theorem 8: routing and cascading
  are derived as linear-optimisation problems under a budget, and a unified
  *cascade routing* policy is proved optimal. Our knapsack-density derivation is
  a special case of this family applied to **total token count** rather than
  dollar cost, with an external-scaffold bundle as an additional action. The
  paper also identifies *quality-estimator accuracy* as the critical factor —
  exactly what `results/router_rank_diagnostics.json` independently confirms.
* **Moslem & Kelleher, *Dynamic Model Routing and Cascading for Efficient LLM
  Inference: A Survey*** (arXiv:2603.04445): a taxonomy of 30+ routers across
  difficulty, preference, clustering, UQ, RL, and cascading; our 11-method
  ablation covers only a small subset of that design space.
* **RouterArena** (arXiv:2510.00202): 8,400-query open platform evaluating 9
  open-source and 3 commercial routers on accuracy, cost, routing optimality,
  robustness and latency. Directly relevant to our `learned_router` / `budgeted_router`
  instability: our result that a small dev-trained ridge router does not
  reliably beat a strong baseline is consistent with the broader finding that
  router gains are highly distribution-dependent.
* **LLMLingua / LongLLMLingua / LLMLingua-2** (arXiv:2310.06830 / 2310.06839 /
  2403.12968, `github.com/microsoft/LLMLingua`): up to 20× prompt compression
  with small-model token classification. Our `EvidenceCompressor` is a
  zero-training sentence-level BM25 baseline; a serious deployment would use a
  trained compressor, not our heuristic.
* **Reasoning Scaffolding** (arXiv:2509.23619): distils *algorithmic structure*
  of thought into the SLM (dual-branch proposer + semantic-signal predictor),
  reporting ~14pp Pass@1 gain over base and ~8pp over CoT-SFT. This is the
  training-based answer to the protocol-compliance bottleneck our prompt-only
  world model elides.

---

## 4. Open-source community check (was it actually surveyed?)

Before this audit, the repository had **zero** positioning against open-source
tooling — a real gap, given the user explicitly asked about "开源技术社区".
Verified ecosystem map as of 2026-12-26:

| Project | What it actually does | Relation to this repo |
|---|---|---|
| `lm-sys/RouteLLM` | Preference-trained MF / BERT / causal-LLM / similarity routers; OpenAI-compatible `Controller`; ~4.7k stars | Our `LearnedRouter` is a deliberately minimal stdlib ridge analogue; no preference data, no MF |
| `BerriAI/liteLLM` | MIT gateway, 100+ providers, virtual keys, budgets, semantic cache, MCP gateway, **Auto Router v2** (heuristic/classifier/keyword tiers, Thompson-sampled pools, session affinity for prompt-cache preservation) | Our `TokenLedger` is an in-process accounting primitive; LiteLLM is the production-grade gateway equivalent. Session affinity is a caching idea we did not implement |
| `eth-sri/cascade-routing` | Optimal cascade-routing policy with proofs | Closest formal prior art (§3) |
| `vLLM Semantic Router` | ModernBERT classification of reasoning-heavy requests | Production instance of our `triage()` lexicon idea, with a trained classifier |
| `Portkey-AI/gateway` | MIT TypeScript stateless routing + fallback; semantic routing/budgets in commercial tier | Gateway-layer alternative |
| `microsoft/LLMLingua` | Learned prompt compression up to 20× | Production alternative to `EvidenceCompressor` |
| `BerriAI/ai-gateway-bench`, `Envoy AI Gateway`, `AISIX` | Gateway benchmarks / Kubernetes-native and Rust data-plane gateways | Production deployment layer we do not compete with |

**Honest verdict on community coverage:** initially **insufficient** — we read
papers carefully but did not position against shipped open-source systems. This
document closes the documentation gap; it does **not** turn the repository into
a competing gateway. The right framing is: *a small, dependency-free, auditable
research harness for the **token-dominated** feasibility question, deliberately
sitting upstream of production routers/gateways.*

---

## 5. Did our route deviate? — Yes, once, productively

Chronological route check:

1. **00:29–01:15** — Formulation, taxonomy, simulator, 10 methods, accounting,
   dev-only tuning, oracle ceiling, adversarial audit A1–A8. Initially optimised
   for a positive "weak ≈ strong" headline.
2. **01:18–01:23** — Pre-flight meta-audit exposed the **shared-noise copula bug**;
   fixing it changed the world model and falsified the headline. We did **not**
   revert the fix to recover the attractive result. We re-ran everything,
   strengthened the frontier baseline (A5), caught capability Inflation in our
   own A5 script, fixed the mean-budget governor, and reported the negative
   result in README/THEORY/LIMITS.
3. **01:23–01:26** — Second-order falsification (cluster bootstrap, joint worlds,
   link functions) and router-rank diagnostics: even an oracle-ranked escalation
   policy under the frontier token ceiling reaches expected 0.8128 vs frontier
   0.8512 — showing that on this benchmark the strict token budget itself is
   binding, not only the estimator.
4. **01:23 → 00:29 (next day)** — **Involuntary 9-hour gap** caused by API rate
   limit (429 reset at 2026-12-26 00:29:18 UTC+8). No work was performed during
   that interval; the research log does not claim any.
5. **13:58–14:xx (2026-12-26)** — This literature/community audit. The 05:00
   termination condition has passed, so the task is now eligible for closure.

**Deviation assessment:** the route did not drift into random engineering. It
shifted from "prove weak can match strong" to "determine the exact conditions
under which the inequality holds, and falsify our own positive result" — which
is the scientifically correct response to the evidence. The main **blind spot**
was insufficient prior-art depth on routing theory and prompt compression, and
taking our own inspiration's prompt-only scaffold efficacy for granted. Both are
now documented rather than hidden.

---

## 6. What is genuinely ours (narrow, defensible contribution)

1. **Strict token-dominated feasibility formulation** rather than dollar-cost
   routing: $Q(\Pi\circ M_L)\ge Q(M_H)-\varepsilon$ **and** $T_{\text{system}}(\Pi\circ M_L)<T(M_H)$, with once-only full-system accounting where
   router/verification/escalation are billed and injected text is attributed
   without double-counting.
2. **A reproducible falsification harness**: 13 methods, CRN pairing, dev-only
   tuning, information boundary, calibration regressions, 8 adversarial attacks
   with meta-critiques, 21 single-parameter + 16 joint world perturbations,
   link-function sensitivity, and 15-seed replication.
3. **A precise negative result with a feasibility map** (42-cell phase diagram,
   oracle ceiling, router-rank diagnostics) showing *when* the inequality can
   hold and why controller quality + frontier concision dominate.

**Not claimed:** empirical superiority over RouteLLM/LiteLLM/LLMLingua, real-LLM
parity, or a deployable gateway.

---

## 7. Evidence index

* `docs/REFERENCES.md` — 42 verified references incl. newly added prior art.
* `results/strong_baseline_audit.json` — 15-seed falsification of the naive claim.
* `results/feasibility_phase.json` — 42-cell feasibility map and oracle boundary.
* `results/budgeted_router.json` — Theorem-8 density router and 15-seed replication.
* `results/router_rank_diagnostics.json` — ranking vs threshold diagnosis.
* `results/deep_falsification.json` — cluster bootstrap, joint worlds, link functions.
* `results/preflight_validation.json` — self-audit of our own pre-flight criteria.
* `docs/RESEARCH_LOG.md` — timestamped behaviour log including the 429 gap.
