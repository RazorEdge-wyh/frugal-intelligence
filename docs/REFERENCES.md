# Verified References

arXiv IDs verified via `export.arxiv.org/api/query` on 2026-12-25. Numbers
quoted in `docs/TAXONOMY.md` are as reported by the cited sources; several are
preprints or industry reports and should be treated as directional until
independently replicated.

## Scaling, efficiency & small models
- Belcak et al. (2025). *Small Language Models are the Future of Agentic AI.* [arXiv:2506.02153](https://arxiv.org/abs/2506.02153)
- Snell et al. (2024). *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters.* [arXiv:2408.03314](https://arxiv.org/abs/2408.03314)
- Sui et al. (2025). *Stop Overthinking: A Survey on Efficient Reasoning for Large Language Models.* [arXiv:2503.16419](https://arxiv.org/abs/2503.16419)
- *Reasoning on a Budget: A Survey of Adaptive and Controllable Test-Time Compute in LLMs.* [arXiv:2507.02076](https://arxiv.org/abs/2507.02076)
- *Making Small Language Models Efficient Reasoners: Intervention, Supervision, Reinforcement* (TLDR). [arXiv:2505.07961](https://arxiv.org/abs/2505.07961)

## Prompt programs & selective scaffolding
- Kim et al. (2025). *Guiding Reasoning in Small Language Models with LLM Assistance* (SMART). [arXiv:2504.09923](https://arxiv.org/abs/2504.09923)
- Yaron et al. (2025). *Humains-Junior: A 3.8B Language Model Achieving GPT-4o-Level Factual Accuracy by Directed Exoskeleton Reasoning.* [arXiv:2510.25933](https://arxiv.org/abs/2510.25933)
- *Efficient Thought Space Exploration Through Strategic Intervention* (HPR, AAAI 2026). [arXiv:2511.10038](https://arxiv.org/abs/2511.10038)
- *Evaluating the Effectiveness of Black-Box Prompt Optimization as the Scale of LLMs Continues to Grow.* [arXiv:2505.08303](https://arxiv.org/abs/2505.08303)
- Khattab et al. (2023). *DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines.* [arXiv:2310.03714](https://arxiv.org/abs/2310.03714)

## Tools & verification
- Gao et al. (2022). *PAL: Program-aided Language Models.* [arXiv:2211.10435](https://arxiv.org/abs/2211.10435)
- Chen et al. (2022). *Program of Thoughts Prompting* (PoT). [arXiv:2211.12588](https://arxiv.org/abs/2211.12588)
- Yao et al. (2022). *ReAct: Synergizing Reasoning and Acting in Language Models.* [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)
- *T1: Tool-integrated Verification for Test-time Compute Scaling in Small Language Models.* [arXiv:2504.04718](https://arxiv.org/abs/2504.04718)
- *R1-Code-Interpreter: LLMs Reason with Code via Supervised and Multi-stage Reinforcement Learning.* [arXiv:2505.21668](https://arxiv.org/abs/2505.21668)
- Wang et al. (2022). *Self-Consistency Improves Chain of Thought Reasoning in Language Models.* [arXiv:2203.11171](https://arxiv.org/abs/2203.11171)
- Yao et al. (2023). *Tree of Thoughts: Deliberate Problem Solving with Large Language Models.* [arXiv:2305.10601](https://arxiv.org/abs/2305.10601)
- *Incentivizing LLMs to Self-Verify Their Answers.* [arXiv:2506.01369](https://arxiv.org/abs/2506.01369)
- *Sampling-Efficient Test-Time Scaling: Self-Estimating the Best-of-N Sampling in Early Decoding* (ST-BoN, NeurIPS 2025 Spotlight). [arXiv:2503.01422](https://arxiv.org/abs/2503.01422)
- *Optimal Stopping vs Best-of-N* / Pandora's Box stopping. [arXiv:2510.01394](https://arxiv.org/abs/2510.01394)

## Retrieval & memory
- *Less LLM, More Documents: Searching for Improved RAG.* [arXiv:2510.02657](https://arxiv.org/abs/2510.02657)
- *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.* [arXiv:2310.11511](https://arxiv.org/abs/2310.11511)
- *Corrective Retrieval Augmented Generation* (CRAG). [arXiv:2401.15884](https://arxiv.org/abs/2401.15884)
- *LazyLLM: Dynamic Token Pruning for Efficient Long Context LLM Inference.* [arXiv:2407.14057](https://arxiv.org/abs/2407.14057)
- *Agentic Plan Caching: Test-Time Memory for Fast and Cost-Efficient LLM Agents.* [arXiv:2506.14852](https://arxiv.org/abs/2506.14852)

## Routing & cascading
- Ong et al. (2025). *RouteLLM: Learning to Route LLMs with Preference Data* (ICLR 2025). [arXiv:2406.18665](https://arxiv.org/abs/2406.18665) · code: `lm-sys/RouteLLM`
- Chen et al. (2023). *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance.* [arXiv:2305.05176](https://arxiv.org/abs/2305.05176)
- Dekoninck, Baader & Vechev (ICML 2025). *A Unified Approach to Routing and Cascading for LLMs.* [arXiv:2410.10347](https://arxiv.org/abs/2410.10347) · code: `eth-sri/cascade-routing`
- Moslem & Kelleher. *Dynamic Model Routing and Cascading for Efficient LLM Inference: A Survey.* [arXiv:2603.04445](https://arxiv.org/abs/2603.04445)
- Lu et al. *RouterArena: An Open Platform for Comprehensive Comparison of LLM Routers.* [arXiv:2510.00202](https://arxiv.org/abs/2510.00202)

## Prompt / context compression & protocol compliance
- Jiang et al. (EMNLP 2023). *LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models.* [arXiv:2310.06830](https://arxiv.org/abs/2310.06830) · code: `microsoft/LLMLingua`
- Jiang et al. (ICLR ME-FoMo 2024). *LongLLMLingua.* [arXiv:2310.06839](https://arxiv.org/abs/2310.06839)
- Pan et al. (ACL 2024 Findings). *LLMLingua-2.* [arXiv:2403.12968](https://arxiv.org/abs/2403.12968)
- Wen et al. (2025). *Reasoning Scaffolding: Distilling the Flow of Thought from LLMs.* [arXiv:2509.23619](https://arxiv.org/abs/2509.23619)

## External distillation, self-training & verification (verified 2026-12-26 via arXiv API)
- Hsieh et al. (Findings of ACL 2023). *Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes.* [arXiv:2305.02301](https://arxiv.org/abs/2305.02301) · code: `google-research/distilling-step-by-step`
- Zelikman, Wu, Mu & Goodman (NeurIPS 2022). *STaR: Self-Taught Reasoner Bootstrapping Reasoning With Reasoning.* [arXiv:2203.14465](https://arxiv.org/abs/2203.14465)
- Gulcehre et al. (2023). *Reinforced Self-Training (ReST) for Language Modeling.* [arXiv:2308.08998](https://arxiv.org/abs/2308.08998)
- Singh et al. (TMLR 2024). *Beyond Human Data: Scaling Self-Training for Problem-Solving with Language Models* (ReST-EM). [arXiv:2312.06585](https://arxiv.org/abs/2312.06585)
- Cobbe et al. (2021). *Training Verifiers to Solve Math Word Problems* (GSM8K verifiers). [arXiv:2110.14168](https://arxiv.org/abs/2110.14168)
- Zheng et al. (NeurIPS 2023 D&B). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* [arXiv:2306.05685](https://arxiv.org/abs/2306.05685) · code: `lm-sys/FastChat`

## Verifier / judge economics (verified 2026-12-26 via arXiv abstract pages)
- Singhi, Bansal, Hosseini, Grover, Chang & Rohrbach (COLM 2025). *When To Solve, When To Verify: Compute-Optimal Problem Solving and Generative Verification for LLM Reasoning.* [arXiv:2504.01005](https://arxiv.org/abs/2504.01005) · code: `nishadsinghi/sc-genrm-scaling` — SC beats GenRM up to 8× compute at low budgets; $S_{opt}\propto C^{0.57}$, $V_{opt}\propto C^{0.39}$.
- Zhang et al. (ICLR 2025). *Generative Verifiers: Reward Modeling as Next-Token Prediction.* [arXiv:2408.15240](https://arxiv.org/abs/2408.15240)
- Zhou et al. (ICLR 2026). *Variation in Verification: Understanding Verification Dynamics in Large Language Models.* [arXiv:2509.17995](https://arxiv.org/abs/2509.17995) — verification ability correlated with verifier's own solving; weak-generator gap shrinks 75.7%.
- Zheng et al. (ACL 2025). *ProcessBench: Identifying Process Errors in Mathematical Reasoning.* [arXiv:2412.06559](https://arxiv.org/abs/2412.06559) · code: `QwenLM/ProcessBench` — prompted critics beat trained PRMs; correct final answers still hide process errors.
- Saad-Falcon et al. (NeurIPS 2025). *Shrinking the Generation-Verification Gap with Weak Verifiers* (Weaver). [arXiv:2506.18203](https://arxiv.org/abs/2506.18203) · code: `HazyResearch/scaling-verification` — 400M distilled verifier retains ~98.7% ensemble quality at ~99.97% fewer FLOPs.
- Khalifa et al. (ICML 2025). *Process Reward Models That Think* (ThinkPRM). [arXiv:2504.16828](https://arxiv.org/abs/2504.16828) · code: `mukhal/thinkprm`
- Montgomery et al. (2025). *Budget-aware Test-time Scaling via Discriminative Verification.* [arXiv:2510.14913](https://arxiv.org/abs/2510.14913)
- Kwok et al. (2026). *LLM-as-a-Verifier: A General-Purpose Verification Framework.* [arXiv:2607.05391](https://arxiv.org/abs/2607.05391) · package `llm-verifier` — logprob expectation removes discrete judge ties (27% on Terminal-Bench).

## Open-source ecosystem (verified 2026-12-26)
- `BerriAI/liteLLM` — MIT gateway, budgets, spend logs, Auto Router v2 (heuristic/classifier/keyword tiers, Thompson-sampled pools, session affinity).
- `HazyResearch/scaling-verification` (Weaver), `mukhal/thinkprm`, `QwenLM/ProcessBench`, `nishadsinghi/sc-genrm-scaling`, `llm-verifier` — verifier training / evaluation / calibration stack.
- `Portkey-AI/gateway` — MIT TypeScript stateless routing gateway.
- `vLLM Semantic Router` — ModernBERT-based request classification for routing.
- `eth-sri/cascade-routing`, `lm-sys/RouteLLM`, `microsoft/LLMLingua` — see above.

## Skills / agentic systems
- ASSAY (2025/2026) — causal skill masking on AppWorld / tau-bench.
- WebDev-Skills-Bench (2026) — controlled study of 31 public skills on 1,000 tasks.
- AgentSlimming (ACL 2025/2026) — multi-agent workflow compression.
- SUPERVISORAGENT (2025). [arXiv:2510.26585](https://arxiv.org/abs/2510.26585)
- LatentMAS (2025). [arXiv:2511.20639](https://arxiv.org/abs/2511.20639)
