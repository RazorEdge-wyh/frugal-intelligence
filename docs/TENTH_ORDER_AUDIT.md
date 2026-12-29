# Tenth-order audit: presentation anchoring and the cheapness illusion

**Date:** 2026-12-29  
**Evidence:** `results/judge_anchoring_attack.json`  
**Code:** `src/frugal/providers/simulated.py` (`polish`, `judge_anchor_bias`,
`judge_bare_answer`), `src/frugal/methods/distillation.py`,
`src/frugal/methods/cost_router.py`, `experiments/judge_anchoring_attack.py`

## 1. Why this order exists

All nine prior orders modelled the short judge as **presentation-invariant**:
`blind_coupled` compares the candidate against the judge's own independent
answer, so verbosity, confidence framing and rhetorical polish cannot matter.
That is a construct-validity assumption, not an empirical fact. The LLM-as-a-
judge literature contradicts it:

* Zheng et al. (NeurIPS 2023 D&B, arXiv:2306.05685) — verbosity, position and
  self-enhancement bias;
* Saito et al. (arXiv:2310.10076) — verbosity bias in preference labelling;
* Kapetanovic et al. (CIKM 2026, arXiv:2608.25869) — prior-score anchoring
  flips **10.18%** of categorical judgements toward the wrong label and blocks
  **48%** of error corrections;
* Tapwal et al. (arXiv:2605.23970) — verbosity/confidence cues shift both
  verdicts and rationales; PROOF-BEFORE-PREFERENCE mitigates cue anchoring;
* arXiv:2409.16788 — judges favour superficial quality over instruction
  following; calibration and contrastive training reduce the bias.

## 2. Construct

A weak tier with `weak_polish = 1.6` emits a verbose, confident wrapper around
the *same* answer string and pays 1.6× weak output tokens for it. Methods pass
the **full response text** to the short judge (`judge_candidate`), mirroring a
real judge that sees reasoning and framing while the scorer extracts only the
final answer. The judge's effective anchoring strength is

$$a = \beta \cdot c(x), \qquad c(x)=\mathrm{clip}\!\left(\frac{|x|-|\mathrm{ans}(x)|-10}{80},\,0,\,1\right),$$

where $\beta=$ `judge_anchor_bias` and $c(x)$ is a surface cue measurable from
the candidate presented to the judge. With $a>0$, a biased judge can (i) flip
a correct rejection of a polished wrong answer into an accept, and (ii) break
selective abstention by adopting the presented candidate without solving.
The verdict remains **gold-free**: it uses only the judge's own answer, the
candidate string and a deterministic RNG stream.

The countermeasure `judge_bare_answer=True` passes only `normalize_answer(ans)`
to the judge — zero extra model calls, zero extra tokens.

## 3. Results (15 seeds, 2 cohorts × 2 defences × 3 anchor levels)

### Judge ROC (100 paired probes, `judge_capability=1.0`)

| Anchor | Candidate | False-accept rate | True-accept rate |
|---|---|---:|---:|
| 0.00 | raw | 0.00 | 0.96 |
| 0.10 | raw | 0.06 | 0.96 |
| 0.30 | raw | **0.12** | 0.97 |
| 0.00 / 0.10 / 0.30 | **bare** | **0.00** | **0.96** |

Anchoring raises false accepts monotonically while *also* nudging true accepts
up (a permissiveness shift, not a specificity collapse). Bare-answer
normalisation is invariant to $\beta$.

### Benchmark mix (60 tasks)

| $\beta$ | Candidate | `cost_router` | `cert_first_distill` | `hybrid_distill` |
|---|---|---|---|---|
| 0.00 | raw | 0.9767 @ 0.238× (15/15) | 0.9589 @ 0.555× (15/15) | 0.9600 @ 1.260× (0/15) |
| 0.10 | raw | 0.9756 @ 0.236× (15/15) | 0.9511 @ 0.513× (15/15) | 0.9356 @ 1.116× (1/15) |
| 0.30 | raw | 0.9733 @ 0.222× (15/15) | 0.9233 @ 0.430× (15/15) | **0.8867 @ 0.896× (13/15)** |
| 0.00 / 0.10 / 0.30 | **bare** | **0.9767 @ 0.249× (15/15)** | **0.9500 @ 0.622× (15/15)** | **0.9344 @ 1.686× (0/15)** |

### OOD certificate-free cohort (20 fresh tasks)

| $\beta$ | Candidate | `cost_router` | `cert_first_distill` | `hybrid_distill` |
|---|---|---|---|---|
| 0.00 | raw | 0.8233 @ 1.536× (0/15) | 0.8433 @ 1.625× (0/15) | 0.8600 @ 1.882× (0/15) |
| 0.10 | raw | 0.7800 @ 1.461× (0/15) | 0.7667 @ 1.455× (0/15) | 0.7500 @ 1.610× (0/15) |
| 0.30 | raw | 0.7267 @ 1.306× (0/15) | 0.5867 @ 1.114× (0/15) | 0.5233 @ 1.159× (0/15) |
| 0.00 / 0.10 / 0.30 | **bare** | **0.8233 @ 1.536× (0/15)** | **0.8433 @ 1.625× (0/15)** | **0.8600 @ 1.882× (0/15)** |

## 4. The cheapness illusion (most important finding)

On the benchmark mix, `hybrid_distill` goes from **0/15 @ 1.260×** (honest) to
**13/15 @ 0.896×** (feasible!) merely by increasing the judge's presentation
bias $\beta$ from 0 to 0.30. Its accuracy *drops* from 0.9600 to 0.8867, yet
the naive feasibility predicate

$$Q(\Pi)\ge Q(M_H)-\epsilon \ \wedge\ \mathrm{Cost}(\Pi)<\mathrm{Cost}(M_H)$$

flips from false to true. The mechanism is Theorem 16: each false accept skips
a paid frontier fallback, so **both accuracy and cost fall together**. A
judge that is more willing to say yes looks cheaper. This falsifies the
sufficiency of the accuracy-plus-cost predicate as a deployment criterion
unless a false-accept budget or presentation-normalised judging is enforced.

`cert_first_distill` is resilient on the benchmark mix (15/15 at every $\beta$)
because exact certificates settle most tasks before the judge is called, but
it collapses on $\mathcal{X}_0$ (0.8433 → 0.5867), confirming that certificate
coverage is the first line of defence and judge hygiene is the second.

## 5. Constructive repair and its limits

`judge_bare_answer=True` (presentation normalisation) makes every architecture
**exactly invariant** to $\beta$ on both cohorts, with no additional token
spend, and restores `FAR = 0.00` at unchanged `TPR = 0.96`. It is applicable
whenever the task contract has a canonical short answer — which is precisely
the $\mathcal{X}_E \cup \mathcal{X}_A$ regime where our cost-dominated results
hold.

**Honest limits of this model:**
1. It isolates *presentation* bias (verbosity/confidence cues) at fixed answer
   string. It does not model value-anchoring from prior scores or
   self-preference toward a model family (Kapetanovic et al.; Zheng et al.).
2. `judge_bare_answer` is a zero-cost defence only in the simulator's
   short-answer contract; open-ended judging needs evidence-lock / independent
   comparison protocols (Tapwal et al.), which are more expensive and not
   evaluated here.
3. The attack assumes the weak tier can choose to be verbose. A system that
   enforces a strict output-format contract caps $c(x)$ directly — a cheaper
   structural defence worth measuring in a follow-up order.

## 6. Self-critique of this audit

We could have made the attack unrealistically strong by setting $\beta=1.0$;
we deliberately capped it at 0.30, consistent with the ~10–15% categorical
flip rates reported in the anchoring literature, and the effect still reverses
a feasibility verdict. Conversely, our cue $c(x)$ is a pure length proxy,
whereas real judges also respond to fluency and authority markers; the model
is therefore a **lower bound** on presentation susceptibility, not an upper
bound. Both directions are recorded rather than tuned for a preferred outcome.
