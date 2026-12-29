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

## 10. Theorem 9: cost-dominated feasibility and external distillation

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

---

## 11. Theorem 10: compute-coupled honest blind judges (third-order audit)

A third-order audit of `blind_short` found that although `verify()` never
receives `task.answer`, its verdict probability is conditioned on
`is_correct = extracted == task.answer`. That is a **latent-oracle gate**, not
a deployable blind judge: its sensitivity is invariant to the judge's compute
exponent $\alpha$ (0.6667 at both $\alpha=0$ and $\alpha=1$), whereas a genuine
blind agreement verdict degrades from 0.75 to 0.10
(`results/judge_compute_audit.json`, J4).

Model an honest blind judge that answers the item itself within $t_{out}$
tokens and accepts the candidate iff its own answer agrees:

$$
p_J(x) = \kappa \Big(\frac{t_{out}}{T_H^{out}(x)}\Big)^{\alpha} p_H(x),
\qquad q(x) = p_J(x)\,p_L'(x),
$$

where $\kappa$ is judge capability relative to the frontier, $T_H^{out}(x)$ is
the frontier's full-solve output length, $\alpha\ge0$ is the compute-returns
exponent ($\alpha=0$: verifier-adapted O(1) discrimination; $\alpha=1$:
linear in full-solve output), and $p_L'$ is single-sample conditional weak
success. With $n$ batched weak samples and first-accept judging,
$P_{\text{accept}} = 1-(1-q)^n$. The exact cost ratio is

$$
\frac{\mathrm{Cost}(\Pi\circ M_L)}{\mathrm{Cost}(M_H)}
= r\frac{nT_L}{T_H} + \frac{n(t_{in}+t_{out})}{T_H}
+ \big(1-P_{\text{accept}}\big) + \frac{B}{N T_H},
$$

so cost dominance requires $P_{\text{accept}} >
[n(t_{in}+t_{out}+rT_L)+B/N]/T_H$. Since $P_{\text{accept}}\le nq$, a
**necessary condition independent of $n$** is

$$
\kappa\Big(\frac{t_{out}}{T_H^{out}}\Big)^{\alpha} p_H p_L'
\;\ge\; \frac{t_{in}+t_{out}+rT_L+B/(nN)}{T_H}.
$$

Measured over 15 seeds (`results/judge_compute_audit.json`): $\alpha=0$ gives
0.9978 @ 0.443× (15/15 feasible), $\alpha=0.25$ gives 0.9900 @ 0.742×
(15/15), $\alpha=0.50$ gives 0.9644 @ 1.159× (2/15), and $\alpha\ge0.75$
gives 0/15. Under 11 simultaneous world perturbations, honest blind judging
survives only **4/32** worlds vs 11/32 for the latent-oracle gate
(`results/cost_world_stress.json`). The judge's compute-returns exponent —
equivalently, whether a frontier model can be *adapted* to verify in a short
budget — is the load-bearing assumption.

**Theorem 10.2 (sample-count tradeoff; corrected).** Our first draft claimed
that increasing $n$ never helps because judge spend is linear in $n$ while
acceptance is concave. That claim was **falsified** by
`results/literature_anchored_audit.json` (L1): at $\alpha=0.25$, increasing
$n$ from 1 to 4 lowers the cost ratio from 0.815 to 0.611, before rising to
0.680 at $n=10$. The correct
statement accounts for the frontier fallback: adding one sample–judge pair
costs $C_J = t_{in}+t_{out}+rT_L$ and avoids a fallback with probability
$q(1-q)^n$, saving $C_F=T_H$. Increasing $n$ is cost-improving iff

$$
q(1-q)^n > \frac{C_J}{C_F},
$$

which holds when $q$ is large ($\alpha=0.25$, finite optimum
$n^\star\approx\ln(C_Fq/C_J)/[-\ln(1-q)]$) and fails when $q$ is small
($\alpha=0.50$, cost ratio rises 1.058 → 1.231 for $n=1\to10$ in J4-d).

---

## 12. Theorem 11: price-weighted verification ratio

The phrase "verification is cheaper than generation" conflates token counts
with dollars. Define the **price-weighted verification ratio**

$$
\kappa \;=\; \frac{c_H(t_{in}+t_{out})}{c_L T_L}
\;=\; \frac{t_{in}+t_{out}}{r\,T_L}.
$$

At our baseline $r=0.04$, $t_{in}+t_{out}=164$, $T_L\approx136.5$, so
$\kappa\approx31.4$: **one frontier judge call costs ~31 cheap weak samples**,
but only $0.203$ of a full frontier solve ($t_{in}+t_{out}=164$ vs
$T_H^{out}\approx279+$ overhead). Thus cost dominance arises from *price
arbitrage plus a ~4.9× cheaper frontier verdict than a full frontier
generation*, not from verification being cheaper than weak generation.

This reconciles our result with Singhi et al. (COLM 2025, arXiv:2504.01005):
their same-tier GenRM has $r=1$ and long verification CoT ($\lambda=T_V/T_S\gg1$),
hence $\kappa\gg1$ and self-consistency wins at low budgets; our cross-tier
regime has small $r$ and short verdicts. Design follows directly: minimise
$t_{in}$ (a real constrained JSON-schema judge used **63 in + 11 out** tokens,
`results/real_judge_probe_v2.json`) and reduce the *number* of judge calls
with deterministic certificates (`cert_first_distill`: 0.983 @ 0.183× after the F1 construct repair).

---

## 13. Theorem 12: cheap student verifier and architecture crossover

If a cheap student verifier replaces the frontier-priced online verdict
(Weaver, NeurIPS 2025, arXiv:2506.18203), the cost ratio becomes

$$
\frac{\mathrm{Cost}(\Pi\circ M_L)}{\mathrm{Cost}(M_H)}
= r\frac{T_L+T_V}{T_H} + \big(1-P_{\text{accept}}\big)
+ \frac{B_V}{N T_H},
$$

with student reliability $\kappa_s$ entering $p_J=\kappa_s p_{\text{teacher}}$.
The frontier-price floor of Theorem 9, $\bar T_J+B/N<T_H$, is replaced by the
**amortisation floor** $B_V/N<T_H$: online judge spend is diluted by $r$, and
the binding constraint becomes traffic volume $N$ and student reliability.

The crossover between the two architectures occurs when
$B_V/N \approx (1-r)(t_{in}+t_{out})\,\mathbb{E}[\#\text{judge calls}]$,
i.e. $N^\star \approx B_V/[(1-r)(t_{in}+t_{out})\mathbb{E}[\#\text{calls}]]$.
Measured in `results/literature_anchored_audit.json` (L2, 15 seeds):
frontier judge wins at $N=60$ (0.438× vs 0.623×), student verifier wins at
$N=600$ (0.215× vs 0.418×), with crossover near $N\approx200$–$300$. At
low traffic, pay per verdict; at high traffic, amortise a trained verifier.


---

## 14. Theorem 13: layered-verifier cost dominance and certificate taxonomy

Theorems 9–12 analyse single signals. A deployable system layers an exact
certificate gate, a statistical agreement gate, a selective judge, and a
frontier fallback. Let $r=c_L/c_H$, $t_H$ the frontier direct token count,
$t_L$ cheap tokens per sample, $n$ samples with intra-tier correlation $\rho$
($n_{\mathrm{eff}} = n/[1+(n-1)\rho]$), $p_E$ the fraction of tasks with an
active certificate, $\gamma_E$ its recall on gold, $k$ the agreement threshold,
$\pi_J$ the fraction of tasks purchasing a frontier verdict, and $\pi_F$ the
frontier-fallback rate. Then

$$
\frac{\mathrm{Cost}(\Pi)}{\mathrm{Cost}(M_H)}
= \frac{r\,n\,t_L + \pi_J(t_J^{in}+t_J^{out}) + \pi_F t_H + B/N}{t_H} < 1,
$$

with **necessary budget condition** $r\,n\,t_L + B/N < t_H$ and certificate
leverage $\Lambda = (\mathrm{Q}(\Pi)-q_L(n_{\mathrm{eff}})) /
[\pi_J(t_J^{in}+t_J^{out})/t_H]$.

**Taxonomy (forced by the white-box audit, `results/whitebox_certificate_attack.json`).**
A public-prompt predicate $\phi$ is an *exact certificate* iff
$\phi(x) \Rightarrow x = \mathrm{gold}$ for all adversary-chosen $x$; it is an
*attribution predicate* if $\phi(x)$ only requires $x$ to appear in public
evidence. Exact certificates (AST-safe arithmetic evaluation, literal format
contracts) had **0/23** existential white-box breaks in that audit; grounding
had **30/30** breaks on extractive items, because any other entity in the
passage satisfies it. **Correction from the ninth-order audit**: public
answer-type predicates (year / numeric / person) were initially counted as
exact certificates because the fourth-order attacker happened to choose
wrong answers of a different type. They are in fact *consistency filters*,
not accept gates: a numeric misconception `gold ± Δ` passes a numeric-type
predicate, and enabling `use_type_cert` as accept evidence caused
`cost_router` to collapse to **0.3433 @ 0.284×** on certificate-free OOD
tasks with stable misconceptions. `src/frugal/certificates.py` now enforces
`ACCEPT_PREDICATE_KINDS` so `type` can only filter, never clear a candidate.
Consequently:

* exact certificates may be used as *accept* gates with soundness $\gamma_E$;
* attribution predicates must be paired with $k\ge 2$ independent agreeing
  samples (or a selective judge), reducing analytic false accept to
  $\sum_i p_i^k$ ($0.0016$ at $k=2$, $0.00014$ at $k=3$ on our corpus).

**Selective vs forced-choice judging.** `blind_coupled` abstains when its own
short solve fails, so its zero false-accept rate is a design property rather
than a simulator accident; removing abstention (`blind_coupled_guess`) or
forcing a full independent answer (`blind_compare`) over a shared public
distractor pool exposes the answer-space collision rate $\approx 1/K$
(`results/judge_whitebox_audit.json`: 0.033 on the corpus pool).

**Predictive limits.** `frugal plan` implements Theorem 13 as a screening
model. On 16 held-out Latin-hypercube worlds its cost-ratio MAE is 0.287–0.587
and it produced 0–7 false recommendations (`results/planner_calibration.json`).
The theorem's *inequalities* are sound; its point predictions require empirical
calibration on every new model pair. Under 2026-12-27 published prices, the
Astra/Luna pair has $r=0.0100$ and headroom 0.923, so the binding constraint
is verification reliability on hard questions, not price
(`results/real_pricing_case_study.json`).


---

## 15. Theorem 14: observable certificate-coverage phase boundary

Theorem 13 expresses cost dominance through the active-certificate recall
$\gamma_E p_E$, but $p_E$ is an *exact*-certificate share. Seventh-order
stratification (`docs/SEVENTH_ORDER_AUDIT.md`) shows that the predictive
observable is instead the **total predicate coverage**.

Partition any task distribution by public-prompt certificate applicability
(before any model call) into $\mathcal{X}_E$ (exact: arithmetic / literal
format), $\mathcal{X}_A$ (attribution-only: grounding), and $\mathcal{X}_0$
(no applicable predicate), with shares $\pi_E+\pi_A+\pi_0=1$. Let
$\pi_F(\pi_0)$ be the full-frontier fallback rate of a layered cascade. Since
exact and attribution gates supply independent cheap accept evidence while
$\mathcal{X}_0$ supplies none, $\partial\pi_F/\partial\pi_0 \ge 0$, and the
cost ratio satisfies

$$
\frac{\mathrm{Cost}(\Pi)}{\mathrm{Cost}(M_H)}
= r\,n\,t_L + \pi_F(\pi_0)\,t_H + \pi_J(\pi_0)\,t_J + \frac{B}{N} < 1 .
$$

**Necessary coverage condition.** If $r\,n\,t_L + B/N < t_H$ holds (cheap
samples alone fit inside the frontier budget) but $\pi_0\to 1$, then
$\pi_F(\pi_0)$ must be bounded below by the probability that weak
$k$-sample consensus fails on $\mathcal{X}_0$; once
$\pi_F(\pi_0) > 1 - r\,n\,t_L/t_H - \pi_J t_J/t_H - B/(N t_H)$, cost dominance
is impossible regardless of price ratio.

**Empirical phase transition** (`results/certificate_mix_phase.json`, 15 seeds,
default detectability 0.5): $\pi_E$ alone is not predictive — `exact_only`
(0.122×) and `attribution_only` (0.137×) both give 15/15 for `cost_router`.
The sharp boundary is $\pi_0$: at the benchmark mix ($\pi_0=7/60$) the same
router achieves 0.9800 @ 0.195× (15/15), but on 20 fresh independent
certificate-free OOD tasks it collapses to **0.8100 @ 1.032× (6/15)**, with
all other architectures at 0/15. Price-ratio sweeps confirm a stratum-dependent
headroom: `cert_first_distill` survives $r=0.30$ on `exact_only` (0.831×,
15/15) but fails on `attribution_only` (1.083×, 2/15).

**Corollary (certificate engineering as the lever).** Moving a task from
$\mathcal{X}_0$ into $\mathcal{X}_E$ via public-prompt redesign (explicit
calculable expression, literal format contract, structured extractive prompt)
is an *observable, pre-deployment* intervention that lowers $\pi_F$ without
reading hidden task fields. Conversely, a task family with no such
representation has no known cost-dominated parity guarantee from this
framework.


---

## 16. Theorem 15: consensus soundness requires error diversity or a soundness gate

Let $p_L$ be the weak tier's single-sample accuracy, $k\ge2$ the agreement
threshold, and

$$
q = \Pr[\text{two wrong attempts return the same answer string} \mid \text{both wrong}]
$$

the **wrong-answer collision rate**. For an unguarded $k$-sample agreement
rung, the probability of accepting a wrong answer is

$$
P_{\mathrm{FA}}^{\mathrm{agree}} = (1-p_L)\,q^{\,k-1}.
$$

When attempts are independent with attempt-distinct distractors ($q\approx 0$),
agreement is a powerful cheap filter. When the cheap tier suffers a **stable
misconception** ($q\to 1$, e.g. greedy decoding or a deterministic arithmetic
slip), $P_{\mathrm{FA}}^{\mathrm{agree}}\to 1-p_L$: paying for $k$ samples buys
no additional soundness, and the rung becomes a confident false-accept engine.

Adding a deterministic certificate gate $C$ bounds this by

$$
P_{\mathrm{FA}}^{\mathrm{cert+agree}} \le (1-p_L)\,q^{\,k-1}\,
\Pr[C(\text{wrong})],
$$

which collapses to $0$ for exact certificates (0/23 white-box breaks) but
remains large on $\mathcal{X}_0$, where no predicate applies.

**Necessary condition for an unguarded consensus rung.**
$k$-sample agreement is sound only if $(1-p_L)q^{k-1}<\epsilon$, i.e.
$q < (\epsilon/(1-p_L))^{1/(k-1)}$; otherwise the rung must be gated by a
predicate (exact certificate or attribution predicate with $k$-agreement) or
disabled in favour of a paid verifier.

**Empirical confirmation** (`results/correlation_phase.json`, eighth-order,
15 seeds): with `systematic_error=0.8` and `sample_rho=0.5`, on 20 fresh
certificate-free OOD tasks `cost_router` collapsed (before the ninth-order
`type`-certificate repair) to **0.3433 @ 0.284× (0/15)** vs frontier 0.8067;
after removing `type` from accept evidence, the repaired controller reaches
**0.8133 @ 1.595× (0/15)** — accuracy restored, cost above frontier. On
`benchmark_systematic_hostile` it still falls to **0.7245 @ 0.705× (0/15)**. Pure sample correlation (`sample_rho` 0→1 with
$q\approx0`) alone does **not** collapse the router (0.9767 @ 0.218× →
0.9744 @ 0.256× on the benchmark mix), confirming that $q$, not $\rho$, is
the load-bearing parameter.


---

## 17. Theorem 16: presentation anchoring and the cheapness illusion

Let $\beta$ be a short judge's presentation-anchoring susceptibility and
$c(x)\in[0,1]$ a surface cue measurable from the candidate string $x$ (e.g.
verbosity or confident framing). The effective anchoring strength is
$a=\beta\,c(x)$. Denote by $F(a)$ the judge's false-accept rate on wrong
candidates and by $\pi_F$ the layered cascade's frontier-fallback rate.

Every false accept terminates the cascade without purchasing a judge or a
frontier solve, so

$$
\frac{\partial \pi_F}{\partial F} < 0,
\qquad
\frac{\partial \mathrm{Cost}(\Pi)}{\partial F} < 0,
\qquad
\frac{\partial Q(\Pi)}{\partial F} < 0 .
$$

**Corollary (cheapness illusion).** The naive cost-dominated feasibility
predicate $Q(\Pi)\ge Q(M_H)-\epsilon \wedge \mathrm{Cost}(\Pi)<\mathrm{Cost}(M_H)$
is *not sound* as a deployment test: increasing judge permissiveness can
decrease accuracy and cost simultaneously, turning an infeasible architecture
into an apparently feasible one. A sound deployment criterion must additionally
bound the false-accept rate, $F(a)\le\delta$, or eliminate the cue,
$c(x)=0$.

**Presentation-normalisation repair.** Passing only the canonical answer
string $\mathrm{norm}(\mathrm{ans}(x))$ to the judge sets $c(x)=0$ and hence
$F=0$ under the honest blind-coupled protocol, at zero additional model or
token cost. This is available exactly when the task admits a canonical short
answer, i.e. on $\mathcal{X}_E\cup\mathcal{X}_A$.

**Empirical confirmation** (`results/judge_anchoring_attack.json`,
tenth-order, 15 seeds): with `weak_polish=1.6`, raising $\beta$ from 0 to 0.30
increases the judge's false-accept rate from 0.00 to 0.12 (true-accept rate
0.96→0.97) and flips `hybrid_distill` on the benchmark mix from
**0/15 @ 1.260×** (0.9600 accuracy) to **13/15 @ 0.896×** (0.8867 accuracy) —
a spurious feasibility verdict caused purely by accepting wrong answers. On
20 fresh certificate-free OOD tasks, `cert_first_distill` falls from 0.8433 to
0.5867 and `hybrid_distill` from 0.8600 to 0.5233. Enabling
`judge_bare_answer=True` makes every architecture **exactly invariant** to
$\beta$ on both cohorts and restores $F=0.00$ with unchanged $T=0.96$.


---

## 18. Soundness-constrained deployment criterion (Theorems 14–16 combined)

Theorems 14–16 each identify a distinct confound in the naive feasibility
predicate $Q(\Pi)\ge Q(M_H)-\epsilon \ \wedge\ \mathrm{Cost}(\Pi)<\mathrm{Cost}(M_H)$:
unobservable $\mathcal{X}_0$ coverage (Thm 14), unstable/wrong-answer collision
in consensus (Thm 15), and presentation anchoring (Thm 16). Let
$\mathrm{CFA}(\Pi)$ be the rate of wrong answers returned without a frontier
fallback and $\mathrm{FE}(\Pi)$ the rate of wrong answers after fallback. A
sound deployment criterion adds

$$
\mathrm{CFA}(\Pi)\ \le\ \mathrm{FE}(\Pi)+\delta .
$$

All three quantities are measurable from a once-only ledger plus held-out
labels, without exposing hidden task fields to the controller. Combined with
the observable coverage condition of Theorem 14 and the consensus condition
of Theorem 15, this yields a **pre-deployment screening + held-out acceptance
procedure**, not a universal guarantee.

**Empirical synthesis** (`results/soundness_constrained_feasibility.json`,
eleventh-order, 14 regimes × 7 methods × 15 seeds, $\epsilon=\delta=0.05$):
of 624 seed-level naive feasibility verdicts, **61 (9.8%) are overturned** by
the cheap-error budget. `hybrid_distill` under anchoring drops 13→4 seeds;
`cost_router` under stable misconceptions drops 15→10; `cert_first_distill`
drops 15→12 under anchoring and is restored to 15/15 by bare-answer
normalisation. On fresh certificate-free OOD traffic ($\pi_0=1$), no
architecture achieves sound cost dominance in any regime.


---

## 19. Corollary: defence hierarchy for presentation anchoring

When a canonical short answer exists, `judge_bare_answer` sets $c(x)=0$ at
zero token cost (Theorem 16). For open-ended judging, where $c(x)$ cannot be
stripped, two alternatives trade paid compute for cue invariance:

* **Evidence-lock** (PROOF-BEFORE-PREFERENCE): the judge commits to its own
  answer before evaluating the candidate, modelled as $a=0$ plus
  $\ell_{\mathrm{lock}}$ extra output tokens. It restores the $\beta=0$
  operating point exactly.
* **$v$-vote judging**: requiring $v$ independent draws to accept reduces
  anchored false acceptance from $a$ to $a^v$ at $v\times$ judge spend on
  escalated tasks, assuming independent anchor draws.

The cost-ordered hierarchy is therefore
$\text{bare} \prec \text{evidence-lock} \prec v\text{-vote} \prec
\text{combined}$, and defences should be sized to measured $\beta$ rather than
stacked: over-defence can itself violate the cost budget. None of these
defences relaxes Theorem 14's necessary coverage condition on $\mathcal{X}_0$.

**Empirical confirmation** (`results/open_ended_judge_defence.json`,
twelfth-order, 15 seeds, $\beta=0.30$): `cert_first_distill` on the benchmark
mix is 0.9233 @ 0.430× (12/15 sound) undefended, 0.9500 @ 0.622× (15/15) with
bare answer, 0.9589 @ 0.658× (15/15) with evidence-lock, 0.9400 @ 0.727×
(15/15) with 2 votes, and 0.9467 @ 0.923× (12/15) with both — the last losing
three seeds to cost. On fresh $\mathcal{X}_0$ OOD tasks every defence keeps
cost ratio > 1.0×.


---

## 20. Empirical check on a real weak/strong pair (DeepSeek, 2026-12-29)

All preceding theorems are statements about the control architecture and its
accounting, evaluated in a calibrated mechanistic simulator. The thirteenth-order
audit (`docs/DEEPSEEK_REAL_AUDIT.md`) substitutes a real pair:
$M_L=$ `deepseek-flash` (thinking disabled) and $M_H=$ `deepseek-v4-pro`
(`reasoning_effort=low`), billed from true streaming usage at official CNY peak
rates on 60 held-out TEST tasks.

Three observations refine the theoretical picture:

1. **Effort is part of the baseline, not a monotone quality knob.**
   $Q(M_H^{\text{high}})=0.8000 < Q(M_L^{\text{none}})=0.8167$ at $28\times$
   cost, because heavy reasoning breaks strict format contracts and truncates.
   Any empirical parity claim must first select the *best* strong configuration;
   using $M_H^{\text{high}}$ here would manufacture a strawman.
2. **Theorem 15's collision parameter is large in the wild.**
   The real weak tier's wrong-answer collision rate $q=0.7333$ across four
   sampling temperatures, versus $q\approx0$ under the simulator's attempt-distinct
   distractors. By $(1-p_L)q^{k-1}<\epsilon$, unguarded consensus is unsound on
   this model; predicate-gated consensus + disabled weak confidence is necessary.
3. **Cost-dominated parity survives the real transfer, with honest significance.**
   `cost_router` attains $Q=0.8667$ at $0.648\times$ the strong baseline's cost,
   with $\mathrm{CFA}=0.0167\le \mathrm{FE}+0.05=0.1667$ and 28% strong-tier
   calls. Paired McNemar exact $p=0.375$ (4 rescued / 1 lost): the evidence
   supports cost-dominated parity, **not** statistically established superiority.
   The tenth-order presentation-anchoring vulnerability did not replicate on
   this real short judge (FAR $=0.00$, TPR $=0.85$), marking a boundary on the
   simulator's anchoring result rather than refuting it.
