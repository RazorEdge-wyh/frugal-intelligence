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

**Established by this repository (mechanistic simulation, after Gaussian-copula
calibration, shared-noise bug fix, true mean-budget governor, and 8 adversarial
attacks):**
* `EXO` raises weak accuracy by >30pp while saving **17.3%** tokens relative to
  `direct_strong` (`0.850 @ 267.6t` vs `0.917 @ 323.7t`, main seed). This is the
  surviving weak-version of the claim.
* **The strong version of the claim is falsified.** Main-seed quality gap is
  +6.7pp (>5pp); over 15 seeds it is **+5.78pp ± 5.27pp** with 10/15 meeting
  both constraints. Against a fair frontier equipped with the same prompt
  contract and brevity (`strong + protocol + concision`, no capability
  inflation), `EXO` loses on **both** axes: 0.8089 @ 267.6t vs **0.8800 @
  248.7t** over 15 seeds (0/15 accuracy wins).
* In expectation (latent success probabilities), `EXO` achieves `0.7862` vs
  frontier `0.8512`, while the exact knapsack oracle reaches `0.8107` at
  matched budget: prompt-only `EXO` captures **41.5%** of attainable oracle
  gain (`results/oracle_ceiling.json`).
* **The strict inequality is controller-limited, not structurally impossible.**
  The 42-cell feasibility phase diagram shows the oracle is feasible in
  **38/42** worlds while prompt-only `EXO` is feasible in **20/42**
  (`results/feasibility_phase.json`). A dev-trained Theorem-8 density router
  satisfies the inequality in expectation against the unoptimised frontier
  (`0.8374 @ 266.4t` vs `0.8512 @ 276.0t`, `results/budgeted_router.json`).
* Reproducible negative results: unselective cascade (+53% tokens), naive
  sentence-split corpus scaling (−1.7pp accuracy), low gains from plan
  caching, overhead tax from Best-of-N and verbose CoT, and a pre-flight
  error-correlation criterion that predicts parity at only 42.9% accuracy.

**Not yet established (requires real-model runs):**
* Whether any specific pair of real models satisfies these feasibility
  inequalities on a real-world benchmark. Use `experiments/run_real_models.py`
  with API keys. The mechanistic simulator is a hypothesis and accounting
  laboratory, **not** empirical evidence about named LLMs.
* Real-model parsing fidelity of compact vs prose vs XML encodings, and
  coherence loss from sentence-level evidence compression on coreference-heavy
  documents.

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

---

## 8. Optimal Budget Allocation (Routing Theorem)

The mean-budget governor in EXO is not merely a heuristic: under a known
capability profile, it is a fractional-knapsack optimum.

Consider a batch of queries $x_1,\dots,x_n$. For each query, a scaffolded weak
policy achieves success probability $p_L(x_i)$ at cost $t_L(x_i)$, while the
frontier achieves $p_H(x_i)$ at cost $t_H(x_i)>t_L(x_i)$. Let
$e_i\in\{0,1\}$ denote whether query $i$ is escalated to the frontier.

$$
\max_{e\in\{0,1\}^n}\ \sum_i \big[p_L(x_i)+e_i\big(p_H(x_i)-p_L(x_i)\big)\big]
\quad\text{s.t.}\quad
\sum_i \big[t_L(x_i)+e_i\big(t_H(x_i)-t_L(x_i)\big)\big]\le B .
$$

Relaxing $e_i\in[0,1]$ gives a single-constraint linear program. Its optimal
solution is **greedy by marginal accuracy gain per extra token**:

$$
\rho(x_i)=\frac{p_H(x_i)-p_L(x_i)}{t_H(x_i)-t_L(x_i)},
\qquad
e_i^\star=\mathbf{1}\{\rho(x_i)\ge \rho^\star(B)\},
$$

where $\rho^\star(B)$ is chosen so the expected cost equals $B$. The integral
policy attains at least the LP optimum minus the largest single $\rho$ term
(standard knapsack rounding bound).

**Corollary (why confidence-only cascades are suboptimal).** Escalating on
$p_L(x)<\theta$ ignores both the *recoverable gap* $p_H(x)-p_L(x)$ and the
*cost spread* $t_H-t_L$. A query where the weak model is moderately confident
but the frontier is almost certain to succeed can have a higher $\rho$ than a
query where both models are likely to fail. Confidence gating (our `cascade`
baseline) therefore spends 1.53× the frontier token budget to gain almost no
accuracy (`results/ablation_summary.json`), while ratio-ranked escalation
spends the same budget on the queries that actually move accuracy.

**Practical implication.** A deployable router must estimate $\rho(x)$, i.e.
the *difference* in expected success between tiers, not just weak confidence.
This is precisely what preference-trained routers such as RouteLLM learn;
`experiments/oracle_ceiling.py` quantifies the gap between the oracle
$\rho$-ranked policy and our prompt-only EXO controller.

---

## 9. Representation Economics & Controller-Limited Feasibility

Theorem 8 treats $t_H$ and $t_L$ as fixed. In practice **both** are functions of
the external representation format $f$ and the evidence compression policy $c$:

$$
\rho(x;f,c)=\frac{p_H(x)-p_L(x;\alpha_f c)}{t_H(x;f)-t_L(x;f,c)},
$$

where $\alpha_f\in(0,1]$ is the *parsing retention* of format $f$: the fraction
of injected information the model actually uses. Two regimes follow:

* **Cost-only regime (simulator).** At $\alpha_f=1$ all six semantically
  equivalent encodings (compact, prose, markdown, YAML, JSON, XML) yield the
  same accuracy, so format choice is a pure price tax: XML costs **1.80×**
  compact for identical payload (`results/format_ablation.json`).
* **Parsing-limited regime (real models).** If $\alpha_{\text{compact}}<
  \alpha_{\text{prose}}$, the cheaper syntax must still satisfy both
  feasibility inequalities; the break-even retention is a measurable quantity,
  not an assumption. `experiments/format_ablation.py` provides the sensitivity
  curve; `run_real_models.py --format <name>` collects the empirical values.

**Evidence compression** attacks $t_L$ directly by injecting only the
highest-scoring evidence *sentences* instead of whole documents. Its validity
condition is **semantic atomicity**: if the gold fact is self-contained,
compression is information-preserving (gold-sentence recall 1.00 at 85t,
injected tokens 0.64×, identical accuracy across 5 seeds in
`results/evidence_compression.json`); if evidence requires cross-sentence
coreference, $\alpha_c<1$ and the gain must be re-measured.

**Controller-limited feasibility.** Comparing prompt-only EXO (20/42 feasible
cells), a dev-trained Theorem-8 density router (feasible in expectation against
the unoptimised frontier) and the exact knapsack oracle (38/42 cells) shows
that the price of not knowing $p_H-p_L$ and $\Delta t$ per query is larger than
the price of the external scaffolds themselves. Future gains therefore come
primarily from **better online estimation of $\rho(x)$**, not from adding more
external structure.

---

## 7. Theorem 9: cost-dominated feasibility and external distillation

The original objective constrains **tokens**. If the economic constraint is
instead **total USD cost** — so that the cheap tier may spend more tokens and
wall-clock time because $c_L \ll c_H$ — the feasibility condition changes.
Let $r=c_L/c_H$, $T_H$ be frontier direct-answer tokens, $T_L$ cheap-tier
tokens, $\bar T_J = \mathbb{E}[\#\text{judge calls}](t_{in}+t_{out}) +
\mathbb{E}[\#\text{fallbacks}]T_H$ the **expected** frontier-priced judgement
and fallback expenditure per task (billed at $c_H$ — note that this is an
expectation, not a single verdict's token count), and $B$ the one-off teacher
build cost amortised over $N$ uses:

$$
\frac{\mathrm{Cost}(\Pi\circ M_L)}{\mathrm{Cost}(M_H)}
= r\frac{T_L}{T_H} + \frac{\bar T_J + B/N}{T_H} < 1
\iff
T_L < \frac{T_H - \bar T_J - B/N}{r},
$$

with the hard necessary condition $\bar T_J + B/N < T_H$. As $r\to0$, cheap-token
spending may expand by $1/r$, but frontier-priced judgement and amortisation
**cannot be diluted by $r$**. This separates two qualitatively different
strategies:

* **Pure weak scaling** (long CoT, unjudged Best-of-N): only $T_L$ grows,
  with weak marginal accuracy returns (`results/scaffold_abundance.json`).
* **External distillation**: teacher intelligence is converted into reusable
  artefacts ($B/N \to 0$) and short accept/reject judgements ($\bar T_J \ll T_H$),
  letting $T_L$ expand until quality parity is reached.

**Second-order correction.** The initial teacher judge read `task.answer`
directly, which is ground-truth leakage.  With leak-free judges the theorem's
hard condition becomes the operative boundary: an honest independent
solve-and-compare judge costs $\bar T_J > T_H$ and gives **2.107×** cost
(fails); a short blind judge gives 0.401–0.728× cost (survives) but only while
its input footprint stays below ~420–560 tokens and its effective capability
stays above ~0.4–0.6 (`docs/JUDGE_AND_CONSTRUCT_AUDIT.md`, 15/15 seeds at
0.960 vs 0.880 accuracy and 0.384× cost under `per_card` + `blind_short`).
The quality half additionally presupposes **task verifiability**; on
unverifiable distributions the judge degenerates into another uncertain
generation and Theorem 9 gives no free lunch.
