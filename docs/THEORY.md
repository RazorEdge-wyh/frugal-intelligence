# Theory: When Can External Structure Substitute for Parametric Scale?

> **Status of evidence.** Sections 1–5 are the formal framework and *design
> principles* of this repository. The quantitative results in `results/` come
> from a **mechanistic simulator** calibrated to published literature, not from
> a head-to-head evaluation of named commercial LLMs. Section 6 states exactly
> what the framework proves and what still requires real-model validation.

---

## 1. Formalisation

Let a task distribution be $\mathcal{D}$ over tasks $x$. Each task has a latent
**capability requirement vector** $r(x)\in[0,1]^d$ over axes
$\{\text{knowledge},\text{reasoning},\text{computation},\text{planning},
\text{format},\text{multi\_hop}\}$, a difficulty $\tau(x)$, and an
**externalisability** $\eta(x)\in[0,1]$.

A model $M$ has a capability profile $a_M\in[0,1]^d$. Under a latent
item-response (weakest-link) model, the probability of a correct answer is

$$
p(M,x)=\sigma\!\left(\frac{(1-\lambda)\,\overline{(a_M-r(x))}+
\lambda\min_j(a_{M,j}-r_j(x))+\beta_0}{s_0+s_1\tau(x)}\right)
$$

where $\sigma$ is the logistic function, $\lambda$ weights the weakest link
(error propagation along a chain), and $\beta_0$ is a base-competence offset.

Define system quality and cost:

$$
Q(S)=\mathbb{E}_{x\sim\mathcal{D}}[\mathbf{1}\{S(x)=y^\star(x)\}],\qquad
T(S)=\mathbb{E}_{x\sim\mathcal{D}}[\text{total tokens processed by }S]
$$

**The research objective.** Given a weak model $M_L$ and a frontier model
$M_H$ with $a_M^L < a_M^H$, construct a *external scaffold* $\Pi$ such that

$$
Q(\Pi\circ M_L)\ \ge\ Q(M_H)-\varepsilon
\quad\text{and}\quad
T(\Pi\circ M_L)\ <\ T(M_H).
$$

The constraint is on **total tokens of the whole system**, not on the weak
model's tokens alone. Every router call, retrieved passage, tool result,
skill instruction, verification retry, and cached prefix is counted **once**
(`src/frugal/accounting.py`).

---

## 2. Four Principles That Make the Inequality Attainable

### Principle 1 — Sparsity of difficulty ("critical tokens")
Small and large models agree on the vast majority of next-token predictions;
a small fraction of *critical tokens* accounts for most reasoning divergence
(HPR, arXiv:2511.10038; SMART, arXiv:2504.09923). Paying frontier rates for
every token is therefore wasteful. External structure can be applied
**selectively** at the points where $a_M^L - r_j(x)$ is negative.

### Principle 2 — Capability–knowledge decomposition
Much of what looks like "parametric intelligence" is externally supplyable:
* factual knowledge → retrieval (`Less LLM, More Documents`, arXiv:2510.02657),
* exact computation → deterministic tools (`T1`, arXiv:2504.04718; `PAL`, arXiv:2211.10435),
* protocol compliance → directed skill instructions (`Exoskeleton Reasoning`, arXiv:2510.25933),
* candidate selection → verification / search (`GenRM`, `BEACON`, arXiv:2503.01422).

These mechanisms inject *information* into the context rather than spending
frontier tokens on internal computation. They trade **parametric compute for
provided information**.

### Principle 3 — Verification asymmetry
For many tasks, checking a candidate costs substantially fewer tokens than
producing it from scratch: self-verification requires ~24–35% of solving
tokens (arXiv:2506.01369), and a deterministic oracle on arithmetic is
near-free. Thus a weak generator plus a cheap verifier can convert
"one-pass intelligence" into "search + selection", buying quality at
weak-model token prices.

### Principle 4 — Heterogeneous demand and adaptive allocation
Optimal test-time compute is task-dependent (Snell et al., arXiv:2408.03314).
A uniform scaffold wastes tokens on easy tasks and under-spends on hard ones.
Confidence-gated cascading (RouteLLM, arXiv:2406.18665; FrugalGPT,
arXiv:2305.05176), mean-budget governors, and Bayesian optimal stopping
(BEACON, EMNLP 2026 Findings; arXiv:2510.01394) allocate frontier tokens only
where the marginal value per token is highest.

---

## 3. The Feasibility Condition (Core Proposition)

Let $\Delta Q_{\text{ext}}(\Pi)$ be the quality gain from external structure on
$M_L$, and let $T_{\text{scaffold}}(\Pi)$ be the extra tokens it consumes
relative to unaided $M_L$. Then:

> **Proposition (token-limited dominance).** A scaffolded weak system dominates
> the frontier model under the strict token budget iff
>
> $$\Delta Q_{\text{ext}}(\Pi) > Q(M_H)-Q(M_L) \qquad\text{AND}\qquad
> T_{\text{scaffold}}(\Pi) < T(M_H)-T(M_L).$$
>
> Both inequalities must hold *simultaneously* on the same task distribution.

Two immediate corollaries explain most failed "small model beats big model"
claims:

* **Corollary A (overhead tax).** Stacking every available scaffold
  (all skills + long retrieval + CoT + Best-of-N) increases
  $T_{\text{scaffold}}$ until the second inequality fails, even if accuracy
  rises. In our ablation, unselective cascading costs **1.53×** the frontier
  token budget (`results/ablation_summary.json`).
* **Corollary B (externalisability ceiling).** External boosts are scaled by
  $\eta(x)$: on tasks with low externalisability (novel abstraction, unindexed
  knowledge, long-horizon planning), $\Delta Q_{\text{ext}}$ cannot close the
  parametric gap. This is *not* a tuning failure; it is a structural limit.

---

## 4. Once-Only Accounting (Why Most Efficiency Claims Are Inflated)

Retrieved passages, skill instructions, and tool results are injected into the
model prompt. Charging them both as "retrieval/skill tokens" **and** as part
of `model_input` double-counts the same tokens and can inflate the apparent
cost of RAG/skills by 30–50%. Conversely, omitting router and verification
calls under-counts cascades by 20–60%.

`TokenLedger` separates:

| Category | Counted in `strict_tokens`? | Meaning |
|---|---|---|
| `model_input`, `model_output` | ✅ | Tokens billed by any model call |
| `router`, `verification` | ✅ | Separate control / verifier model calls |
| `retrieval`, `skill`, `tool`, `cache`, `scratchpad` | ❌ (attribution only) | Information already inside a later `model_input` |

Invariant enforced by unit tests:
`TokenUsage.total == TokenLedger.strict_tokens == sum(counted entries)`.

**Why this matters for the user's constraint.** The user asked for tokens
consumed *strictly below* the advanced model. Counting every model call once
and only once is the difference between a defensible claim and an accounting
artefact.

---

## 5. What EXO Implements

`EXO` (EXOskeleton controller) is a concrete instantiation of the four
principles:

1. **Lexical capability triage** (`triage()`): a ~14-token-equivalent,
   prompt-only estimate of whether the query needs a tool, retrieval, a
   procedural skill, or frontier parametric reasoning. No hidden task fields.
2. **Budgeted bundle assembly**: combine a compact protocol, deterministic
   calculator, BM25 evidence, and triggered skills under a token budget;
   cache the bundle for repeat traffic.
3. **Mean-budget governor**: `within_mean_budget()` allows spending >average
   on genuinely hard queries while keeping the *batch mean* below the target,
   unlike a rigid per-query cap.
4. **Optional verification / escalation**: cheap verification on low
   confidence; frontier routing for low-externalisability queries (paying
   frontier tokens once instead of weak + frontier).

The controller is tuned on `dev` only under a parity-constrained objective
(*minimum tokens subject to accuracy ≥ frontier − 0.02*), then frozen and
evaluated once on `test`.

---

## 6. What Is Proven vs. What Remains Open

**Established by this repository (mechanistic simulation):**
* Exact token parity with lower consumption is attainable on the
  high-externalisability stratum: EXO `0.891 @ 268t` vs frontier
  `0.891 @ 322t` (main seed, held-out test).
* Under mean caps 180–300: EXO `0.883 @ 255t` vs frontier `0.883 @ 324t`
  (exact overall parity, −21% tokens).
* Across 5 seeds: EXO saves `16.6% ±` tokens with quality gap
  `+5.3pp ± 3.6pp`; **always** below the frontier token budget.
* Negative results are reproducible: unselective cascade (+53% tokens),
  naive sentence-split corpus scaling (−15pp accuracy), and low gains from
  plan caching in a lexical-triage system.

**Not yet established (requires real-model runs):**
* Whether a specific pair of real models (e.g. Qwen2.5-3B vs Qwen2.5-72B,
  gpt-4o-mini vs gpt-4o) satisfies the same feasibility inequalities on a
  real-world benchmark. Use `experiments/run_real_models.py` with API keys
  to obtain that evidence. The mechanistic simulator is a hypothesis and
  accounting laboratory, **not** empirical evidence about named LLMs.

---

## 7. Speculative Formats (Not Yet in the Literature)

The question asks about "any format that has appeared or has not yet appeared".
Three plausible next-generation external formats follow directly from
Principle 2:

1. **Compiled cognitive artifacts**: instead of re-deriving a plan/prompt each
   query, compile a task family into a small executable program
   (retrieval query + tool pipeline + verifier) that the weak model merely
   *fills in*. This is DSPy-style compilation (arXiv:2310.03714) extended to
   system-level programs.
2. **Verifier-first generation**: invert the usual order — obtain a cheap
   external certificate (unit test, constraint solver, citation span) first,
   then ask the weak model to produce an answer consistent with it.
3. **Capability market / dynamic ensemble**: treat tools, retrieval corpora,
   skills, and model tiers as a market of capability providers and solve a
   per-query knapsack: maximise estimated correctness subject to a token
   budget. EXO is a greedy, transparent first approximation of this.

These are hypotheses, not claimed results.
