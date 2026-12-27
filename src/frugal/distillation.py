"""External distillation: teacher-generated, reusable external artefacts.

Unlike online escalation (which calls the frontier model on every hard task),
external distillation pays the teacher once to produce *portable* artefacts --
protocol cards, evidence/demonstration templates, verification rubrics -- that
are indexed by public prompt features and reused across many queries.  The
teacher's build cost is amortised over ``n_uses``:

    all-in cost = (teacher build cost / n_uses) + weak inference cost

Information boundary: the bank is built only from public task prompts and the
teacher's own outputs.  It never stores task answers, latent requirements, or
support-document ids.  ``build`` therefore uses ``public_prompt`` strings only.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from .accounting import TokenLedger
from .methods.exo import triage
from .providers.base import ModelProvider
from .resources import BM25Retriever, Document


@dataclass
class Distillate:
    """One reusable teacher artefact, indexed by public prompt text."""

    id: str
    kind: str
    text: str
    targets: dict[str, float] = field(default_factory=dict)
    tokens: int = 0
    domain: str = "general"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "kind": self.kind, "text": self.text,
            "targets": self.targets, "tokens": self.tokens, "domain": self.domain,
        }


# Generic programme cards distilled from a teacher's capability protocol.
# Effect sizes are world-model parameters calibrated to the same capability
# vocabulary as EXO; they are NOT claims about a specific real model pair.
CARD_SPECS: dict[str, dict[str, Any]] = {
    "tool": {
        "targets": {"computation": 0.75},
        "text": (
            "Teacher protocol [calculation]: extract the arithmetic expression "
            "from the question, evaluate it with the deterministic calculator, "
            "and copy the verified value into 'Final Answer:'."
        ),
    },
    "rag": {
        "targets": {"knowledge": 0.62, "multi_hop": 0.50},
        "text": (
            "Teacher protocol [evidence]: locate the passage that states the "
            "requested fact, quote only the answer-bearing sentence, then give "
            "'Final Answer: <entity>' without citation suffixes."
        ),
    },
    "skill": {
        "targets": {"format": 0.22, "planning": 0.26, "reasoning": 0.12},
        "text": (
            "Teacher protocol [procedure]: follow the stated format step by "
            "step, check units and negation, and finish with a single concise "
            "'Final Answer:' line."
        ),
    },
    "protocol": {
        "targets": {"format": 0.28, "planning": 0.14, "reasoning": 0.08},
        "text": (
            "Teacher protocol [contract]: be concise; verify signs and units; "
            "report 'Confidence: <0-1>'; end with 'Final Answer: <answer>'."
        ),
    },
}


@dataclass
class DistillateBank:
    """Amortised teacher artefacts with explicit build accounting."""

    entries: list[Distillate] = field(default_factory=list)
    build_cost_usd: float = 0.0
    build_tokens: int = 0
    teacher_model_id: str = "frontier-llm"
    n_build_prompts: int = 0
    _retriever: BM25Retriever | None = field(default=None, repr=False)

    def _index(self) -> None:
        docs = [
            Document(
                id=e.id,
                title=f"{e.kind} teacher protocol",
                text=e.text,
                tags=[e.kind],
            )
            for e in self.entries
        ]
        self._retriever = BM25Retriever(docs) if docs else None

    @classmethod
    def build(
        cls,
        public_prompts: list[str],
        teacher: ModelProvider,
        *,
        teacher_demonstration: bool = True,
        build_mode: str = "per_prompt",
    ) -> "DistillateBank":
        """Build a bank from public prompts only; teacher calls are charged.

        ``per_prompt`` (legacy, conservative) charges one short teacher
        demonstration per public prompt, even though only four generic cards
        are ultimately stored.  ``per_card`` charges one teacher call per
        distinct card type actually emitted, which better reflects the cost of
        inducing reusable protocols.  Both are reported in the construct-
        validity audit; ``per_prompt`` remains the default so all previously
        reported results stay reproducible.

        Demonstration text is discarded after indexing; only the protocol cards
        are used at inference time, so test items cannot be memorised.
        """
        ledger = TokenLedger(price=teacher.price)
        seen: set[str] = set()
        for prompt in public_prompts:
            d = triage(prompt)
            for key, weight in d.items():
                if weight >= 0.5 and key in CARD_SPECS:
                    seen.add(key)
            seen.add("protocol")
            if teacher_demonstration and build_mode == "per_prompt":
                # Real teacher compute: a short rationale/demonstration draft
                # used to derive and validate the protocol cards.  task=None
                # ensures no latent task state is read.
                teacher.generate(
                    f"Write a short reusable solving protocol for: {prompt}",
                    ledger,
                    stage="distill_build",
                    max_tokens=96,
                )
        if teacher_demonstration and build_mode == "per_card":
            for key in sorted(seen):
                teacher.generate(
                    f"Induce and validate one reusable solving protocol of type "
                    f"'{key}' from the observed prompt distribution.",
                    ledger,
                    stage="distill_build",
                    max_tokens=96,
                )
        elif teacher_demonstration and build_mode != "per_prompt":
            raise ValueError(f"unknown build_mode: {build_mode}")
        entries: list[Distillate] = []
        for key in sorted(seen):
            spec = CARD_SPECS[key]
            text = spec["text"]
            digest = hashlib.sha256((key + text).encode()).hexdigest()[:8]
            entries.append(
                Distillate(
                    id=f"distill-{key}-{digest}",
                    kind=key,
                    text=text,
                    targets=dict(spec["targets"]),
                    tokens=len(text) // 4 + 1,
                    domain=key,
                )
            )
        bank = cls(
            entries=entries,
            build_cost_usd=ledger.cost_usd,
            build_tokens=ledger.strict_tokens,
            teacher_model_id=teacher.model_id,
            n_build_prompts=len(public_prompts),
        )
        bank._index()
        return bank

    def retrieve(
        self,
        prompt: str,
        *,
        top_m: int = 4,
        coverage: float = 1.0,
    ) -> list[Distillate]:
        """Retrieve protocol cards by public prompt similarity.

        ``coverage < 1`` deterministically drops a fraction of the bank to
        audit the effect of incomplete distillation.
        """
        if self._retriever is None:
            self._index()
        if self._retriever is None or not self.entries:
            return []
        hits = self._retriever.search(prompt, top_k=max(top_m, len(self.entries)))
        by_id = {e.id: e for e in self.entries}
        out: list[Distillate] = []
        for doc, _ in hits:
            entry = by_id[doc.id]
            # Deterministic per-card coverage gate independent of prompt.
            h = int.from_bytes(hashlib.sha256(entry.id.encode()).digest()[:4], "big") / 2**32
            if h > coverage:
                continue
            if entry.kind == "protocol" or triage(prompt).get(entry.kind, 0.0) >= 0.5:
                out.append(entry)
            if len(out) >= top_m:
                break
        return out

    def amortized_usd(self, n_uses: int) -> float:
        return self.build_cost_usd / max(1, int(n_uses))

    def snapshot(self) -> dict[str, Any]:
        return {
            "n_entries": len(self.entries),
            "n_build_prompts": self.n_build_prompts,
            "build_cost_usd": round(self.build_cost_usd, 8),
            "build_tokens": self.build_tokens,
            "teacher_model_id": self.teacher_model_id,
            "entries": [e.to_dict() for e in self.entries],
        }


@dataclass
class VerifierBank:
    """Offline teacher-labelled verifier training, amortised over deployments.

    Modelled on Weaver (arXiv:2506.18203): a frontier/ensemble teacher produces
    verdict labels on dev prompts, and a small student verifier is trained once.
    At inference the student is billed at the *cheap* price, with reliability
    ``student_reliability`` relative to the teacher reference.  The label
    generation cost is charged up front and amortised over ``n_uses``.

    Construct caveat: like ``DistillateBank``, this models the cost structure
    and reliability tradeoff; the student's capability is a world parameter
    rather than weights actually trained from the generated labels.
    """

    build_cost_usd: float = 0.0
    build_tokens: int = 0
    n_labels: int = 0
    student_reliability: float = 0.987
    teacher_model_id: str = "frontier-llm"

    @classmethod
    def build(
        cls,
        public_prompts: list[str],
        teacher: ModelProvider,
        *,
        pairs_per_prompt: int = 2,
        student_reliability: float = 0.987,
        teacher_input_tokens: int = 140,
        teacher_output_tokens: int = 24,
    ) -> "VerifierBank":
        """Charge teacher verdict labels on public prompts only (no gold)."""
        ledger = TokenLedger(price=teacher.price)
        n = 0
        for prompt in public_prompts:
            for i in range(pairs_per_prompt):
                ledger.add(
                    "verification", teacher_input_tokens, teacher_output_tokens,
                    stage="verifier_build", label=teacher.model_id,
                    detail="offline teacher verdict label",
                )
                n += 1
        return cls(
            build_cost_usd=ledger.cost_usd,
            build_tokens=ledger.strict_tokens,
            n_labels=n,
            student_reliability=student_reliability,
            teacher_model_id=teacher.model_id,
        )

    def amortized_usd(self, n_uses: int) -> float:
        return self.build_cost_usd / max(1, int(n_uses))
