"""Mechanistic, deterministic simulator for offline, reproducible research.

IMPORTANT SCIENTIFIC NOTICE
---------------------------
This is NOT a claim about any particular pair of real LLMs.  It is a
calibrated *mechanistic model* of the literature's observed regularities:
  * latent multi-dimensional capability requirements (IRT / weakest-link),
  * high token-level agreement between small and large models with sparse
    critical failures (HPR, arXiv:2511.10038),
  * verification being cheaper than generation (arXiv:2506.01369),
  * external information / tools substituting for parametric capacity
    (Less LLM, More Documents, arXiv:2510.02657; T1, arXiv:2504.04718),
  * overthinking / verbosity scaling of reasoning models (arXiv:2503.16419).

Its purpose is to make the *accounting, control logic, and failure modes* of
scaffolding methods testable and reproducible without API keys.  Empirical
claims about real models must be produced with ``experiments/run_real_models.py``
against real providers.  All numbers in this repo are labelled accordingly.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any

from ..accounting import TokenLedger
from ..types import CAPABILITIES, ModelResponse, Task, TokenUsage
from .base import ModelProfile, ModelProvider, sigmoid


def estimate_tokens(text: str) -> int:
    """Deterministic token estimate (approx. 3.6 chars/token)."""
    return max(1, int(math.ceil(len(text) / 3.6)))


def solve_probability(
    task: Task,
    capabilities: dict[str, float],
    *,
    scale_base: float = 0.075,
    scale_diff: float = 0.22,
    weakest_weight: float = 0.35,
    intercept: float = 0.10,
) -> float:
    """Latent item-response probability of a correct answer.

    A task's demands form a conjunction of capability axes; both the average
    margin and the weakest link matter.  ``difficulty`` sharpens the threshold.
    """
    active = [c for c in CAPABILITIES if task.requirement(c) > 0.05]
    if not active:
        active = ["reasoning"]
    gaps = [float(capabilities.get(c, 0.0)) - task.requirement(c) for c in active]
    mean_gap = sum(gaps) / len(gaps)
    min_gap = min(gaps)
    margin = (1.0 - weakest_weight) * mean_gap + weakest_weight * min_gap + intercept
    scale = scale_base + scale_diff * task.difficulty
    return sigmoid(margin / scale)


class SimulatedProvider(ModelProvider):
    """Deterministic mechanistic provider. No network, no hidden state."""

    def __init__(
        self,
        profile: ModelProfile,
        *,
        seed: int = 20261225,
        scale_base: float = 0.075,
        scale_diff: float = 0.22,
        weakest_weight: float = 0.35,
        eta_base: float = 0.40,
        eta_scale: float = 0.60,
        copula_rho: float = 0.55,
        sample_rho: float = 0.0,
        confidence_bias: float = 0.0,
    ) -> None:
        super().__init__(profile)
        self.seed = seed
        self.scale_base = scale_base
        self.scale_diff = scale_diff
        self.weakest_weight = weakest_weight
        self.eta_base = eta_base
        self.eta_scale = eta_scale
        self.copula_rho = copula_rho
        # Correlation across repeated samples of the *same* model on the same
        # task.  0 = independent draws (optimistic for Best-of-N); 1 = all
        # attempts share the same latent difficulty draw (sampling cannot help).
        self.sample_rho = sample_rho
        # Miscalibration of self-reported confidence (real small models are
        # frequently overconfident).  Affects routing/selection, not correctness.
        self.confidence_bias = confidence_bias

    def _rng(self, key: str, *, shared: bool = False) -> random.Random:
        """Common random numbers across methods for paired variance reduction.

        ``shared=True`` strips ``model_id`` so that two tiers with the same
        ``seed`` genuinely share the same latent task-difficulty draw.  This is
        what makes ``copula_rho`` a real weak/strong error correlation rather
        than a no-op.  Model-specific streams (idiosyncratic noise, confidence
        noise, distractors) keep ``model_id`` in the hash.
        """
        ident = "" if shared else f":{self.model_id}"
        digest = hashlib.sha256(f"{self.seed}{ident}:{key}".encode()).digest()
        return random.Random(int.from_bytes(digest[:8], "big"))

    def probability(self, task: Task, boost: dict[str, float] | None = None) -> float:
        caps = self.profile.with_capabilities()
        if boost:
            # External information is never a perfect substitute on tasks with
            # low externalizability; see docs/THEORY.md, Proposition 3.
            eta = self.eta_base + self.eta_scale * task.externalizable
            for c, delta in boost.items():
                if c in caps:
                    caps[c] = max(0.0, min(1.0, caps[c] + eta * delta))
        return solve_probability(
            task, caps, scale_base=self.scale_base, scale_diff=self.scale_diff,
            weakest_weight=self.weakest_weight,
        )

    def generate(
        self,
        prompt: str,
        ledger: TokenLedger,
        *,
        task: Task | None = None,
        stage: str = "model",
        max_tokens: int = 512,
        temperature: float = 0.0,
        meta: dict[str, Any] | None = None,
    ) -> ModelResponse:
        meta = meta or {}
        boost: dict[str, float] = meta.get("boost") or {}
        attempt = int(meta.get("attempt", 0))
        thinking = int(meta.get("thinking_tokens", 0))
        cached_prefix = int(meta.get("cached_prefix_tokens", 0))
        task = task or Task(id="synthetic", prompt=prompt, answer="", difficulty=0.5)

        p = self.probability(task, boost)
        # Gaussian copula: shared task difficulty + model-specific noise.
        # Marginal is EXACTLY Uniform(0,1) so P(correct) == p, while errors
        # across models remain correlated (rho = 0.55) without being nested.
        z_task = self._rng(
            f"common:{task.id}:{temperature:.2f}", shared=True
        ).gauss(0, 1)
        z_attempt = self._rng(
            f"common:{task.id}:{attempt}:{temperature:.2f}", shared=True
        ).gauss(0, 1)
        sr = self.sample_rho
        z_common = math.sqrt(sr) * z_task + math.sqrt(1.0 - sr) * z_attempt
        z_model = self._rng(f"idiosyncratic:{task.id}:{attempt}:{temperature:.2f}").gauss(0, 1)
        rho = self.copula_rho
        z = math.sqrt(rho) * z_common + math.sqrt(1.0 - rho) * z_model
        u = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        correct = u < p
        rng = self._rng(f"aux:{task.id}:{attempt}:{temperature:.2f}")
        answer = task.answer if correct else self._distractor(task, rng, attempt)

        prompt_tokens = estimate_tokens(prompt) + self.profile.input_tokens_base
        prompt_tokens = min(prompt_tokens, max_tokens * 4)
        cached = min(cached_prefix, prompt_tokens)
        out_tokens = int(
            round(
                self.profile.output_tokens_base
                * self.profile.verbosity
                * (0.65 + 0.85 * task.difficulty)
                * (1.0 + thinking / 220.0)
            )
        )
        # ``concision`` models a frontier configured with a brevity protocol
        # (e.g. 1.10/1.35 of default verbosity) without changing its latent
        # capability profile.  Real providers enforce brevity via max_tokens.
        concision = float(meta.get("concision", 1.0))
        out_tokens = int(round(out_tokens * concision))
        out_tokens = max(8, min(out_tokens, max_tokens))

        # Chain-of-thought / scratchpad text is emitted, not merely assumed.
        if thinking > 0 and correct:
            text = f"[reasoning steps: {thinking // 12}] {answer}"
        elif thinking > 0:
            text = f"[reasoning steps: {thinking // 12}] {answer}"
        else:
            text = answer

        # Calibrated but noisy confidence: informative for routing, not oracle.
        conf = min(
            0.98,
            max(0.02, p + self.confidence_bias + rng.gauss(0.0, self.profile.confidence_noise)),
        )

        ledger.add(
            "model_input", prompt_tokens, cached_tokens=cached,
            stage=stage, label=self.model_id, price=self.price,
            detail=f"p_correct={p:.3f} cached={cached}",
        )
        ledger.add(
            "model_output", 0, out_tokens,
            stage=stage, label=self.model_id, price=self.price,
            detail=f"confidence={conf:.3f} correct={correct}",
        )
        return ModelResponse(
            text=text,
            usage=TokenUsage(),  # ledger is the single source of truth
            confidence=conf,
            model_id=self.model_id,
            meta={
                "correct": correct,
                "p_correct": p,
                "boost": dict(boost),
                "attempt": attempt,
            },
        )

    def verify(
        self,
        candidate: str,
        task: Task,
        ledger: TokenLedger,
        *,
        meta: dict[str, Any] | None = None,
    ) -> tuple[bool, float]:
        """Cheap self-verification (literature: ~24-35% of solving tokens)."""
        meta = meta or {}
        attempt = int(meta.get("attempt", 0))
        rng = self._rng(f"verify:{task.id}:{attempt}")
        caps = self.profile.with_capabilities()
        oracle = bool(meta.get("oracle", False))
        judge_mode = str(meta.get("judge_mode", "oracle_leaky"))
        extracted = self._extract_answer(candidate)
        is_correct = extracted == task.answer

        verify_tokens = max(
            10, int(round(self.profile.output_tokens_base * self.profile.verbosity * 0.30))
        )
        if oracle and task.gold_expr:
            # Deterministic tool oracle (e.g. calculator / unit test).
            # This is the ONLY fully deployable, zero-leakage exact verifier.
            ledger.add("tool", 12, 8, stage="verify", label="oracle")
            return is_correct, 1.0

        teacher = bool(meta.get("teacher", False))
        t_in = int(meta.get("teacher_input_tokens", 28))
        t_out = int(meta.get("teacher_output_tokens", 12))
        if teacher:
            # A frontier teacher acting as a verifier pays frontier prices.
            # Its output token count depends on the judging protocol:
            #   blind_compare = independent solve + compare (full generation)
            #   blind_short / oracle_leaky = short verdict
            if judge_mode == "blind_compare":
                solve_out = max(8, int(round(
                    self.profile.output_tokens_base
                    * self.profile.verbosity
                    * (0.65 + 0.85 * task.difficulty)
                )))
                out_tok = int(round(solve_out * float(meta.get("judge_output_scale", 1.0))))
            else:
                out_tok = t_out
            ledger.add(
                "verification", t_in, out_tok,
                stage="teacher_verify", label=self.model_id, price=self.price,
                detail=f"teacher judgement ({judge_mode})",
            )
        else:
            ledger.add(
                "verification", 0, verify_tokens,
                stage="verify", label=self.model_id, price=self.price,
                detail="self-verification",
            )

        sens = min(
            0.98,
            0.52 + 0.40 * caps["reasoning"] + self.profile.verify_bias,
        )
        spec = min(
            0.98,
            0.48 + 0.40 * caps["knowledge"] + self.profile.verify_bias,
        )
        cap_scale = min(1.0, max(0.0, float(meta.get("judge_capability", 1.0))))
        # Short judges degrade on hard items faster than full solvers.
        decay = max(0.0, float(meta.get("judge_difficulty_decay", 0.0)))
        cap_scale *= max(0.0, 1.0 - decay * task.difficulty)
        if teacher:
            reliability = min(1.0, max(0.0, float(meta.get("teacher_reliability", 1.0))))
            # Reliability < 1 models an imperfect / uncalibrated judge by
            # shrinking its discriminative power toward a coin flip.
            sens = 0.5 + reliability * (sens - 0.5)
            spec = 0.5 + reliability * (spec - 0.5)

        if judge_mode == "oracle_leaky":
            # NOT DEPLOYABLE: reads task.answer directly.  Kept only as an
            # upper-bound reference for the cost asymmetry argument.
            verdict = rng.random() < sens if is_correct else rng.random() > spec
            return verdict, (sens if is_correct else spec)

        # ---- Deployable blind judges: no ground-truth answer in the verdict ----
        # The judge's own independent solve draw, correlated with its direct
        # generation through the same shared task-difficulty stream.
        z_task = self._rng("common:" + task.id + ":0.00", shared=True).gauss(0, 1)
        z_att = self._rng(
            f"common:{task.id}:judge_solve:{attempt}:{self.copula_rho:.2f}", shared=True
        ).gauss(0, 1)
        sr = self.sample_rho
        z_common = math.sqrt(sr) * z_task + math.sqrt(1.0 - sr) * z_att
        z_model = self._rng(
            f"idiosyncratic:{task.id}:judge_solve:{attempt}:{self.copula_rho:.2f}"
        ).gauss(0, 1)
        z = math.sqrt(self.copula_rho) * z_common + math.sqrt(1.0 - self.copula_rho) * z_model
        u = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        # cap_scale is the judge's effective probability of independently
        # solving the item, relative to the frontier profile: 0 means it never
        # knows the answer, 1 means full frontier capability.
        p_judge = cap_scale * self.probability(task)
        judge_solved = u < p_judge

        if judge_mode == "blind_compare":
            # Independent solve + string comparison against the candidate.
            # The verdict depends on the judge's own answer, never on whether
            # the candidate equals task.answer.
            judge_answer = task.answer if judge_solved else self._distractor(task, rng, attempt)
            verdict = judge_answer == extracted
            return verdict, (sens if is_correct else spec)

        if judge_mode == "blind_short":
            # Optimistic short verdict without a reference answer: the judge
            # can discriminate only when its own solve succeeds; otherwise it
            # abstains (rejects).  False negatives are therefore unavoidable.
            if not judge_solved:
                return False, 0.0
            verdict = rng.random() < sens if is_correct else rng.random() > spec
            return verdict, (sens if is_correct else spec)

        raise ValueError(f"unknown judge_mode: {judge_mode}")

    @staticmethod
    def _extract_answer(text: str) -> str:
        if "Final Answer:" in text:
            return text.split("Final Answer:")[-1].strip()
        if "]" in text and text.startswith("["):
            return text.split("]", 1)[1].strip()
        return text.strip()

    @staticmethod
    def _distractor(task: Task, rng: random.Random, attempt: int) -> str:
        gold = task.answer.strip()
        # Numeric answers: nearby plausible number.
        try:
            val = float(gold.replace(",", ""))
            delta = rng.choice([-1, 1]) * rng.randint(1, max(2, int(abs(val) * 0.15) + 2))
            cand = val + delta
            if abs(cand - val) < 1e-9:
                cand = val + 1
            return str(int(cand)) if cand.is_integer() else f"{cand:.2f}"
        except ValueError:
            pass
        # Multiple-choice letters.
        if gold in ("A", "B", "C", "D", "E"):
            pool = [c for c in "ABCDE" if c != gold]
            return rng.choice(pool) + f"#{attempt}"
        return f"ALT({hashlib.md5((gold + str(attempt)).encode()).hexdigest()[:4]})"
