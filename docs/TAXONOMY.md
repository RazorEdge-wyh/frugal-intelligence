# Taxonomy of External Methods

Every method that augment an AI model *without changing its weights* falls into
one or more of seven families below. The columns that matter for this research
are **mechanism** (which capability gap it closes), **token cost** (counted
once), and **failure mode** (when it wastes tokens or hurts accuracy).

All arXiv IDs below were verified against the arXiv API on 2026-12-25.

---

## Family 1 — Prompt Programs & Concept Distillation

| Item | Mechanism | Reported effect | Cost | Failure mode |
|---|---|---|---|---|
| Compact directed protocol / Exoskeleton Reasoning | Enforce epistemic discipline via a short contract | 3.8B ≈ GPT-4o on FACTS ±5pp with scaffold + behavioural FT; +17.7pp combined (arXiv:2510.25933) | +30–60 input tokens | Small models may fail to comply (GPT-4o-mini dropped −5pp prompt-only in the same paper) |
| Concept Distillation (NAACL 2025 Industry) | Induce rules from weak model errors, inject into prompt | Mistral-7B +20% Multi-Arith; Phi-3-mini +34% HumanEval | +20–80 input tokens | Rules do not transfer across task families |
| Black-box prompt optimisation inverse scaling | Iteratively rewrite prompt segments | Larger gains on smaller models; limited gains on large models (arXiv:2505.08303) | Offline compute; small inference cost | Over-fitting to the optimiser's evaluator |
| Concise reward / length regularisation | Penalise verbosity, reward correctness | Qwen2.5-7B +8.1% acc, −19.9% output tokens (arXiv:2511.09158); TLDR ~50% token efficiency (arXiv:2505.07961) | Training-side | Over-truncation on hard problems |

**Implemented as:** `methods/prompt_program.py`, `CONTRACT` in `methods/exo.py`.

---

## Family 2 — External Reasoning Scaffolds (CoT, Scratchpad, Search)

| Item | Mechanism | Reported effect | Cost | Failure mode |
|---|---|---|---|---|
| Chain-of-Thought / Self-Consistency | Externalise steps; sample & vote | Classic baseline (arXiv:2203.11171) | $k\times$ solve tokens | Error propagation; linear token cost |
| Tree of Thoughts / MCTS | Branch+search over reasoning states | Better on hard planning (arXiv:2305.10601) | High branching overhead | Most branches discarded (HPR analysis) |
| SMART (Small Reasons, Large Hints) | Score-based selective LLM hint at uncertain steps | Up to 98.9% of LLM accuracy, −90% LLM tokens (arXiv:2504.09923) | Few targeted hints | Need a reliable uncertainty estimator |
| Hint-Practice Reasoning (HPR) | Short hints at sparse critical tokens | Same as SC baseline at 1/5 tokens; +5.1% @ equal FLOPs (arXiv:2511.10038) | 16–32 hint tokens | Requires distributional-inconsistency metric |

**Implemented as:** `methods/cot_external.py`; selective control logic in `methods/exo.py`.

---

## Family 3 — Tools & Deterministic Computation

| Item | Mechanism | Reported effect | Cost | Failure mode |
|---|---|---|---|---|
| PAL / Program-of-Thought | Offload arithmetic to an interpreter | PAL (arXiv:2211.10435); PoT (arXiv:2211.12588): ~150 vs ~500 output tokens | Tool call + result tokens | Invalid or ambiguous expression extraction |
| T1: Tool-integrated self-verification | Verify with code interpreter under TTS | Llama-3.2 **1B** beats Llama-3.1 **8B** on MATH (arXiv:2504.04718) | Verification tokens | Only applies to machine-checkable tasks |
| R1-Code-Interpreter | RL with code interpreter | 14B: 44.0→64.1%, > GPT-4o text-only 58.6% (arXiv:2505.21668) | Tool round-trips | Sandbox security; latency |

**Implemented as:** `resources.ToolRegistry` (AST-safe arithmetic evaluator, no `eval`), `methods/tools.py`.

---

## Family 4 — Skills & Modular Prompt Libraries

| Item | Mechanism | Reported effect | Cost | Failure mode |
|---|---|---|---|---|
| ASSAY (causal skill masking) | Measure per-skill causal contribution; mask negative ones | DeepSeek-V3 +47.4% relative on AppWorld hard (69.3% goal completion) | Skill prompt tokens on every query | Skills hurt easy tasks; rankings transfer weakly across models |
| WebDev-Skills-Bench (2026) | Controlled study of 31 public skills on 1,000 tasks | Losses concentrate on easy early tasks; anti-pattern rules beat example-heavy content | Every injected skill taxes every query | Unbounded skill bloat |
| Agentic Plan Caching (NeurIPS 2025) | Reuse plan templates via keyword match + small-model adaptation | −50.31% cost, −27.28% latency, 96.61% of optimal accuracy (arXiv:2506.14852) | Cache storage; cached prefix still processed | Stale plans on distribution shift |

**Implemented as:** `resources.SkillSelector` (budget + triggers + `masked` set), `resources.PlanCache`, `methods/skills.py`.

---

## Family 5 — Retrieval, Memory & Corpus Scaling

| Item | Mechanism | Reported effect | Cost | Failure mode |
|---|---|---|---|---|
| RAG (standard) | Inject top-k passages | Baseline knowledge grounding | Retrieved prompt tokens | Irrelevant passages pollute context |
| Self-RAG / CRAG | Reflect on retrieval; critique & correct | Adaptive retrieval (arXiv:2310.11511; arXiv:2401.15884) | Reflection tokens | Extra control calls |
| Less LLM, More Documents (CMU 2025) | Scale *coverage* of answer-bearing passages | 0.6B with 5× corpus ≈ 1.7B; 8B with 2× ≈ 14B on NQ (arXiv:2510.02657) | Retrieval compute; prompt tokens for kept passages | Duplicates / sentence splitting can *reduce* multi-hop coverage (see `results/corpus_scaling.json`) |
| LazyLLM | Dynamic token pruning for long contexts | Efficient long-context inference (arXiv:2407.14057) | Pruning compute | May drop a needed bridge fact |

**Implemented as:** `resources.BM25Retriever` (bilingual EN/CJK), dynamic trimming, `methods/rag.py`.

---

## Family 6 — Routing, Cascading & Budget Control

| Item | Mechanism | Reported effect | Cost | Failure mode |
|---|---|---|---|---|
| RouteLLM (ICLR 2025) | Preference-trained router weak↔strong | 3.66× cost savings @ 95% GPT-4 quality; only 13.4% escalations on MT-Bench (arXiv:2406.18665) | Router inference | Router overhead often excluded in reported numbers |
| FrugalGPT (TMLR) | Cascade with learned stopping | 50–98% lower cost at matched quality (arXiv:2305.05176) | Weak attempt on every query | False-negative stopping hurts accuracy |
| Capability routing (BAAI 2026) | Prompt-driven per-capability activation with 14B router | −68.7% downstream tokens, −80.5% median latency vs all-capabilities | Router grows with capacity | False-positive activation wastes compute |
| Reasoning on a Budget | Adaptive / controllable test-time compute survey | Taxonomy of L1 controllability vs L2 adaptiveness (arXiv:2507.02076) | Varies | Budget calibration on dev distribution |
| SLMs are the Future of Agentic AI | Position paper for heterogeneous model serving | 7B SLM 10–30× cheaper than 70–175B LLM (arXiv:2506.02153) | System orchestration | Requires high-quality orchestration |

**Implemented as:** `methods/routing.py`, `methods/exo.py` (`triage`, `within_mean_budget`).

---

## Family 7 — Verification & Test-Time Search

| Item | Mechanism | Reported effect | Cost | Failure mode |
|---|---|---|---|---|
| Generative Verifiers (GenRM, ICLR 2025) | Next-token CoT verifier + majority vote | GSM8K 73%→93.4%, algorithmic 45.3%→73% | Verifier tokens | Verifier inherits model biases |
| Self-Verification (arXiv:2506.01369) | Unified generation + verification RL | Verification costs only 24–35% of solving tokens | 0.24–0.35× solve tokens | Weak verifier false positives |
| BEACON (EMNLP 2026 Findings) | Bayesian optimal stopping for Best-of-N | Matches BoN within 0.7pp using 50–88% fewer samples | Adaptive | Calibration of stopping posterior |
| ST-BoN (NeurIPS 2025 Spotlight, arXiv:2503.01422) | Early truncation of inferior samples | >80% memory, −50% latency, same performance | Adaptive | Needs reliable early signal |

**Implemented as:** `methods/verification.py` (`AdaptiveVerification`), `SimulatedProvider.verify`.

---

## Family 8 — System-Level & Emerging Formats

| Item | Mechanism | Reported effect |
|---|---|---|
| AgentSlimming (ACL 2025/2026) | Plug-and-play multi-agent workflow compression | Up to −78.9% token cost, negligible quality loss |
| LatentMAS (arXiv:2511.20639) | Latent-space agent collaboration | +14.6% accuracy, −70.8–83.7% output tokens, 4–4.3× speedup |
| SUPERVISORAGENT (arXiv:2510.26585) | Runtime adaptive supervision on GAIA | −29.68% tokens at equal success rate |
| Small Language Models survey (arXiv:2506.02153) | Heterogeneous SLM/LLM agentic architecture | Argues SLMs are sufficient for most agentic invocations |

**Speculative / not yet standardised** (see `docs/THEORY.md` §7):
compiled cognitive artifacts, verifier-first generation, capability markets.

---

## Cross-Cutting Design Rules

1. **Match the method to the bottleneck axis.** Retrieval cannot fix
   computation; tools cannot fix missing facts. `results/stratified.json`
   shows EXO reaches exact parity on high-externalisability tasks but not on
   novel reasoning.
2. **Select, don't stack.** Every injected skill and passage is a permanent
   tax on the prompt. The best-performing configuration in our tuning uses
   only the triggered bundle, not all skills.
3. **Count once, count everything.** See `docs/THEORY.md` §4.
4. **Tune on dev, evaluate on test.** Configs selected on dev with `top_k=1`
   looked better on dev but lost ~5pp on test; enforcing `top_k>=2` from the
   structural requirement of multi-hop QA improved held-out robustness.
5. **Prefer budget-aware mean control over per-query caps.** A rigid cap
   forbids the one expensive frontier call that rescues a hard query; a mean
   governor reallocates across a batch.
