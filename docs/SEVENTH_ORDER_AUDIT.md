# Seventh-order audit: observable certificate coverage as a phase boundary

> The first six orders varied mostly *latent* parameters that a deployment
> engineer cannot measure before launch. This order asks: is there an
> **observable, public-prompt-only property** of the task mix that predicts
> whether cost-dominated external distillation survives? And can we falsify
> our own answer on fresh tasks?

---

## 1. Construct

Using the exact retrieval path of `CertFirstDistill` and
`applicable_kinds` (`src/frugal/certificates.py`), every TEST task is assigned
to one of three disjoint, observable strata:

| Stratum | Rule | TEST count | White-box status |
|---|---|---:|---|
| `exact` | `arithmetic` or non-vacuous `format` applicable | 23 | 0/23 existential breaks |
| `attribution` | `grounding` only | 30 | 30/30 existential breaks (`docs/FOURTH_ORDER_AUDIT.md` F2) |
| `none` | no applicable predicate | 7 | no deterministic signal |

We then synthesise controlled mixes (`exact_only`, `p75`, `p50`, `p25`,
`attribution_only`, `none_only`, `benchmark`) and sweep the cheap/frontier
price ratio $r$ on the two extremes, over 15 seeds each
(`experiments/certificate_mix_phase.py`, `make certificate-mix`). All tasks
retain default `detectability=0.5`, so this is a **mid-detectability** regime.

---

## 2. Evidence (`results/certificate_mix_phase.json`)

| Mix (60 tasks) | `cost_router` | `robust_no_consensus` | `cert_first_distill` | `distilled_verifier_distill` | `hybrid_distill` |
|---|---|---|---|---|---|
| `exact_only` | 0.9833 @ 0.122× (15/15) | 0.9844 @ 0.192× (15/15) | 0.9656 @ 0.360× (15/15) | 0.9422 @ 0.865× (15/15) | 0.9478 @ 1.261× (0/15) |
| `p75` | 0.9844 @ 0.144× (15/15) | 0.9756 @ 0.278× (15/15) | 0.9689 @ 0.403× (15/15) | 0.9411 @ 0.866× (14/15) | 0.9456 @ 1.236× (0/15) |
| `p50` | 0.9800 @ 0.185× (15/15) | 0.9645 @ 0.425× (15/15) | 0.9567 @ 0.520× (15/15) | 0.9422 @ 0.887× (15/15) | 0.9444 @ 1.239× (0/15) |
| `p25` | 0.9789 @ 0.218× (15/15) | 0.9600 @ 0.505× (15/15) | 0.9555 @ 0.611× (15/15) | 0.9367 @ 0.907× (14/15) | 0.9422 @ 1.289× (0/15) |
| `attribution_only` | 0.9844 @ 0.137× (15/15) | 0.9689 @ 0.434× (15/15) | 0.9600 @ 0.536× (15/15) | 0.9433 @ 0.895× (15/15) | 0.9533 @ 1.263× (0/15) |
| `none_only` (recycled 7) | 0.9300 @ 0.736× (15/15) | 0.8878 @ 1.374× (0/15) | 0.9200 @ 1.268× (0/15) | 0.9256 @ 0.972× (12/15) | 0.9411 @ 1.358× (0/15) |
| `benchmark` (23/30/7) | 0.9800 @ 0.195× (15/15) | 0.9611 @ 0.452× (15/15) | 0.9600 @ 0.558× (15/15) | 0.9411 @ 0.904× (15/15) | 0.9456 @ 1.245× (0/15) |
| **`ood_none_only` (20 fresh)** | **0.8233 @ 1.516× (0/15)** | 0.8233 @ 1.516× (0/15) | 0.8433 @ 1.604× (0/15) | 0.8433 @ 1.270× (0/15) | 0.8600 @ 1.851× (0/15) |

Price-ratio sweep (15 seeds, `cost_router` / `cert_first_distill`):

| $r$ | `exact_only` | `attribution_only` |
|---|---|---|
| 0.01 | 0.081× / 0.319× (15/15, 15/15) | 0.086× / 0.486× (15/15, 15/15) |
| 0.05 | 0.151× / 0.389× (15/15, 15/15) | 0.169× / 0.568× (15/15, 15/15) |
| 0.10 | 0.240× / 0.478× (15/15, 15/15) | 0.272× / 0.671× (15/15, 15/15) |
| 0.20 | 0.417× / 0.654× (15/15, 15/15) | 0.478× / 0.877× (15/15, 14/15) |
| 0.30 | 0.593× / 0.831× (15/15, 15/15) | 0.684× / **1.083× (15/15, 2/15)** |

### Three findings, including one that falsifies an earlier optimistic reading

1. **Exact-certificate share alone is *not* the predictive variable.**
   `exact_only` (0.122×) and `attribution_only` (0.137×) are essentially
   indistinguishable for `cost_router`. A narrative that "only exact
   certificates save cost dominance" is **falsified** in the benign/mid-
   detectability regime: calibrated weak consensus plus cheap retrieval
   grounding already carries the extractive stratum.
2. **Total predicate coverage is the sharp boundary.** Once tasks leave both
   the exact and attribution strata, cost dominance collapses. On the
   independent OOD certificate-free cohort (20 fresh unique tasks),
   `cost_router` falls to **0/15 @ 1.516×** and every other architecture is
   **0/15**. This is a stronger, observable counterpart to the sixth-order
   detectability boundary. (After the ninth-order `type`-certificate repair,
   this cohort's cost ratio rose from 1.032× to 1.516× while accuracy improved
   from 0.8100 to 0.8233; the conclusion is unchanged and stronger.)
3. **We falsified our own `none_only` result.** The 15/15 @ 0.736× figure came
   from recycling just 7 benchmark tasks (~9× each) and overstated robustness.
   Re-running the identical architecture on fresh OOD certificate-free tasks
   reversed the verdict. We keep both numbers in the record rather than
   silently replacing the more favourable one.
4. **Price headroom is stratum-dependent.** At $r=0.30$, `cert_first_distill`
   still holds 15/15 on `exact_only` (0.831×) but collapses to 2/15 on
   `attribution_only` (1.083×); `cost_router` survives both (0.593× / 0.684×)
   because its consensus rung avoids frontier calls.

---

## 3. Meta-critique of the critique

One may object that the OOD `open_reasoning` tasks are word problems with a
*hidden* arithmetic structure (`rate*hours+bonus`), so a real deployment could
add a machine-checkable calculator certificate and move them back into the
`exact` stratum. That is true and is in fact the practical recommendation:
**certificate engineering is the lever that moves a task out of $\mathcal{X}_0$**.
But under the information boundary, adding that certificate requires changing
the public prompt or task representation, not peeking at `gold_expr`; our
result therefore quantifies the *cost of not doing that engineering* on
open-ended wording.

The converse objection also applies: the mechanistic provider's solve
probability is still driven by latent difficulty rather than semantic
content, so `ood_none_only` validates controller sensitivity to observable
strata, **not** real-LLM performance on novel open-ended reasoning.

---

## 4. Seventh-order verdict

The honest deployment decision rule is now:

1. Measure $\pi_0$ = fraction of traffic with **no applicable public-prompt
   predicate** (exact or attribution) before launch.
2. If $\pi_0$ is small (e.g. ≤15%, the benchmark mix), cost-dominated parity is
   reproducible across 15 seeds and survives up to $r\approx0.30$.
3. If $\pi_0$ is large, **invest in certificate engineering** (explicit
   machine-checkable expressions, literal output contracts, structured
   extractive prompts) or accept frontier escalation; do not expect cheap
   consensus or a short judge to rescue cost dominance on that traffic.
