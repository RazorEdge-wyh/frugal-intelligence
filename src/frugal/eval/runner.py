"""Reproducible experiment runner.

Enforces:
  * strict information boundary (methods see only ``PublicTask``),
  * strict token accounting (every provider call and scaffold goes through
    ``TokenLedger``),
  * explicit budget comparison against the frontier baseline on the same tasks.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..accounting import TokenLedger
from ..methods import METHODS, Environment, Method, MethodContext, PublicTask
from ..providers.base import ModelProfile, ModelProvider
from ..providers.simulated import SimulatedProvider
from ..resources import (
    BM25Retriever,
    Document,
    EvidenceCompressor,
    PlanCache,
    Skill,
    SkillSelector,
    ToolRegistry,
)
from ..types import EvalResult, Price, Task


def _jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_benchmark(path: str | Path) -> list[Task]:
    return [Task(**row) for row in _jsonl(path)]


def load_corpus(path: str | Path) -> list[Document]:
    return [Document(**row) for row in _jsonl(path)]


def load_skills(path: str | Path) -> dict[str, Skill]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: Skill(id=k, **v) for k, v in data.items()}


def load_concepts(path: str | Path) -> list[str]:
    p = Path(path)
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    return list(data.get("concepts", []))


def scale_corpus(docs: list[Document], factor: int) -> list[Document]:
    """Increase *coverage of answer-bearing passages* (Less LLM, More Documents).

    ``factor=1`` uses whole documents; ``factor>1`` additionally indexes each
    document's individual sentences as standalone passages, so retrieval can
    select the exact fact-bearing snippet rather than a long document.  These
    are genuinely new passages, not duplicate copies.
    """
    if factor <= 1:
        return list(docs)
    out: list[Document] = []
    for d in docs:
        out.append(d)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", d.text) if len(s.strip()) > 10]
        for k, sent in enumerate(sents[:factor], 1):
            out.append(
                Document(
                    id=f"{d.id}__s{k}",
                    title=d.title,
                    text=sent,
                    tags=list(d.tags),
                    dup_group=d.dup_group or d.id,
                )
            )
    return out


def normalize_answer(text: str) -> str:
    """SQuAD-style normalisation plus citation stripping.

    Citation stripping is required because evidence-grounding skills instruct
    the model to cite a passage id; observed in the live-API smoke test where
    ``Apollo 11 (from space_missions)`` was scored incorrect against
    ``Apollo 11``.
    """
    s = text.strip().lower()
    m = re.search(r"<answer>(.*?)</answer>", s, re.DOTALL)
    if m:
        s = m.group(1).strip()
    s = re.sub(r"^final answer:\s*", "", s)
    s = re.sub(r"\s*\[[a-z0-9_]+\]", "", s)
    s = re.sub(r"\s*\(from\s+[a-z0-9_]+\)", "", s)
    s = re.sub(r"[。.,;；\s]+$", "", s)
    return s.strip()


@dataclass
class ExperimentConfig:
    weak_profile: ModelProfile = field(default_factory=lambda: ModelProfile(
        model_id="weak-slm-3b",
        capabilities={
            "knowledge": 0.44, "reasoning": 0.46, "computation": 0.38,
            "planning": 0.48, "format": 0.60, "multi_hop": 0.38,
        },
        price=Price(input_per_m=0.10, output_per_m=0.30),
        input_tokens_base=20, output_tokens_base=85, verbosity=1.0,
        confidence_noise=0.11,
    ))
    strong_profile: ModelProfile = field(default_factory=lambda: ModelProfile(
        model_id="frontier-llm",
        capabilities={
            "knowledge": 0.94, "reasoning": 0.93, "computation": 0.88,
            "planning": 0.94, "format": 0.96, "multi_hop": 0.91,
        },
        price=Price(input_per_m=2.50, output_per_m=10.00),
        input_tokens_base=45, output_tokens_base=170, verbosity=1.35,
        confidence_noise=0.05,
    ))
    seed: int = 20261225
    corpus_scale: int = 1
    repeat: int = 1
    masked_skills: set[str] = field(default_factory=set)
    method_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    concepts: list[str] = field(default_factory=list)
    # Optional real providers; when supplied, the simulator is not used.
    weak_provider: ModelProvider | None = None
    strong_provider: ModelProvider | None = None
    output_weight: float = 1.0
    # Optional amortised teacher bank (external distillation).
    distillate_bank: Any = None
    # Optional amortised offline teacher-labelled student verifier (Weaver-style).
    verifier_bank: Any = None
    distill_n_uses: int = 1
    # Correlation across repeated samples of the same model on one task.
    sample_rho: float = 0.0
    # Probability of a stable misconception (same wrong answer across attempts).
    systematic_error: float = 0.0
    # Weak-tier presentation polish (extra output tokens + surface cue).
    weak_polish: float = 1.0
    # Weak<->strong latent task-difficulty correlation (Gaussian copula).
    copula_rho: float = 0.55
    # Weak-model confidence miscalibration (0 = calibrated).
    weak_confidence_bias: float = 0.0
    # Adversarial corpus-grounded distractors (attacks grounding certificates).
    adversarial_distractor: bool = False
    adversarial_pool: tuple[str, ...] = ()
    adversarial_by_task: dict[str, str] = field(default_factory=dict)


class ExperimentRunner:
    def __init__(
        self,
        *,
        corpus: list[Document],
        skills: dict[str, Skill],
        config: ExperimentConfig | None = None,
    ) -> None:
        self.cfg = config or ExperimentConfig()
        self.corpus = scale_corpus(corpus, self.cfg.corpus_scale)
        self.skills = skills
        # Same seed for both tiers: the shared `common` noise stream induces
        # the configured copula_rho error correlation, while idiosyncratic
        # streams remain distinct via model_id.
        self.weak = self.cfg.weak_provider or SimulatedProvider(
            self.cfg.weak_profile, seed=self.cfg.seed, sample_rho=self.cfg.sample_rho,
            systematic_error=self.cfg.systematic_error, polish=self.cfg.weak_polish,
            copula_rho=self.cfg.copula_rho,
            confidence_bias=self.cfg.weak_confidence_bias,
            adversarial_distractor=self.cfg.adversarial_distractor,
            adversarial_pool=self.cfg.adversarial_pool,
            adversarial_by_task=self.cfg.adversarial_by_task,
            verifier_teacher_profile=(
                self.cfg.strong_profile if self.cfg.verifier_bank is not None else None
            ))
        self.strong = self.cfg.strong_provider or SimulatedProvider(
            self.cfg.strong_profile, seed=self.cfg.seed, sample_rho=self.cfg.sample_rho,
            copula_rho=self.cfg.copula_rho)
        self.tools = ToolRegistry()
        self.cache = PlanCache()
        self._strong_label = self.strong.model_id.lower()

    def _build_method(self, name: str) -> Method:
        if name not in METHODS:
            raise KeyError(f"unknown method: {name}")
        cls = METHODS[name]
        if name == "prompt_program":
            return cls(self.cfg.concepts)
        if name == "skills":
            return cls(masked=self.cfg.masked_skills)
        return cls()

    def run(self, method_name: str, tasks: list[Task]) -> list[EvalResult]:
        method = self._build_method(method_name)
        extra = dict(self.cfg.method_params.get(method_name) or {})
        results: list[EvalResult] = []
        expanded: list[tuple[str, Task]] = []
        for rep in range(self.cfg.repeat):
            for t in tasks:
                expanded.append((t.id if rep == 0 else f"{t.id}__r{rep}", t))

        retriever = BM25Retriever(self.corpus)
        compressor = EvidenceCompressor(self.corpus)
        selector = SkillSelector(self.skills)
        # Per-method cache: prevents cross-method plan contamination while
        # still allowing amortisation across repeated traffic within a method.
        cache = PlanCache()
        # One persistent environment per method run: spent_tokens/solved_tasks
        # must accumulate across tasks so within_mean_budget() is a genuine
        # batch-level governor rather than a single-task cap.
        env = Environment(seed=self.cfg.seed)
        for task_id, task in expanded:
            ledger = TokenLedger(price=self.weak.price, output_weight=self.cfg.output_weight)
            env.latent_task = task
            env.relevant_docs = set(task.support_docs) | (
                {
                    f"{d}__s{k}"
                    for d in task.support_docs
                    for k in range(1, self.cfg.corpus_scale + 1)
                }
                if self.cfg.corpus_scale > 1 else set()
            )
            public = PublicTask(id=task_id, prompt=task.prompt)
            ctx = MethodContext(
                weak=self.weak,
                strong=self.strong,
                task=public,
                ledger=ledger,
                retriever=retriever,
                skill_selector=selector,
                tools=self.tools,
                cache=cache,
                env=env,
                params=extra,
                compressor=compressor,
                distillate_bank=self.cfg.distillate_bank,
                verifier_bank=self.cfg.verifier_bank,
            )
            answer = method.solve(ctx)
            env.spent_tokens += ledger.strict_tokens
            env.solved_tasks += 1
            correct = normalize_answer(answer) == normalize_answer(task.answer)
            strong_called = any(
                "strong" in e.stage or "escalate" in e.stage or self._strong_label in e.label.lower()
                for e in ledger.entries
            )
            # Strong-model calls are billed at the frontier price in cost_usd.
            # Teacher build cost is amortised separately so strict token
            # accounting is never polluted by a dollar-denominated amortisation.
            # Only methods that actually consumed a teacher artefact pay the
            # amortised build cost ("who uses, who pays").
            used_distillate = any(e.stage == "distill_card" for e in ledger.entries)
            used_student_verifier = any(e.stage == "student_verify" for e in ledger.entries)
            amortized = (
                self.cfg.distillate_bank.amortized_usd(self.cfg.distill_n_uses)
                if (self.cfg.distillate_bank is not None and used_distillate)
                else 0.0
            ) + (
                self.cfg.verifier_bank.amortized_usd(self.cfg.distill_n_uses)
                if (self.cfg.verifier_bank is not None and used_student_verifier)
                else 0.0
            )
            meta = {
                "cost_usd": ledger.cost_usd,
                "amortized_usd": amortized,
                "cost_usd_allin": ledger.cost_usd + amortized,
                "used_distillate": used_distillate,
                "used_student_verifier": used_student_verifier,
                "strong_called": strong_called,
                "cache_hit": any(e.stage == "cache" for e in ledger.entries),
                "breakdown": ledger.snapshot(),
            }
            results.append(
                EvalResult(
                    task_id=task_id,
                    method=method_name,
                    correct=correct,
                    answer=answer,
                    gold=task.answer,
                    usage=ledger.usage,
                    budget_ok=False,  # filled by suite once baseline is known
                    events=ledger.events,
                    meta=meta,
                )
            )
        return results

    def run_all(self, method_names: list[str], tasks: list[Task]) -> dict[str, list[EvalResult]]:
        return {name: self.run(name, tasks) for name in method_names}
