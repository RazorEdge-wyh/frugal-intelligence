"""External resources: retrieval corpus, skill library, deterministic tools, cache.

Everything here is pure Python (stdlib only) and charges tokens through the
ledger when consumed.  No hidden model calls are made.
"""

from __future__ import annotations

import ast
import hashlib
import math
import operator
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from .accounting import TokenLedger
from .providers.simulated import estimate_tokens
from .types import CAPABILITIES


@dataclass
class Document:
    id: str
    title: str
    text: str
    tags: list[str] = field(default_factory=list)
    dup_group: str = ""  # for corpus-scaling experiments

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.title + " " + self.text)


@dataclass
class Skill:
    id: str
    instruction: str
    targets: dict[str, float] = field(default_factory=dict)
    triggers: list[str] = field(default_factory=list)
    negative_on: list[str] = field(default_factory=list)  # domains where it hurts

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.instruction)


def tokenize(text: str) -> list[str]:
    """Bilingual (EN words + CJK bigrams) tokenizer for BM25."""
    text = text.lower()
    words = re.findall(r"[a-z0-9_]+", text)
    cjk = re.findall(r"[\u4e00-\u9fff]+", text)
    bigrams: list[str] = []
    for run in cjk:
        if len(run) == 1:
            bigrams.append(run)
        else:
            bigrams.extend(run[i : i + 2] for i in range(len(run) - 1))
    return words + bigrams


class BM25Retriever:
    """OKAPI BM25 with deterministic tie-breaking and dynamic trimming."""

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self._df: Counter[str] = Counter()
        self._tf: list[Counter[str]] = []
        self._avgdl = 0.0
        self._index()

    def _index(self) -> None:
        self._tf = []
        total_len = 0
        for doc in self.documents:
            toks = tokenize(doc.title + " " + doc.text)
            self._tf.append(Counter(toks))
            total_len += len(toks)
            for t in set(toks):
                self._df[t] += 1
        n = max(1, len(self.documents))
        self._avgdl = total_len / n

    def search(self, query: str, top_k: int = 3) -> list[tuple[Document, float]]:
        q = tokenize(query)
        n = max(1, len(self.documents))
        scores: list[tuple[float, int]] = []
        for i, doc in enumerate(self.documents):
            toks = tokenize(doc.title + " " + doc.text)
            dl = max(1, len(toks))
            score = 0.0
            for term in q:
                f = self._tf[i].get(term, 0)
                if f == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
                score += idf * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * dl / self._avgdl))
            scores.append((score, i))
        scores.sort(key=lambda x: (-x[0], self.documents[x[1]].id))
        return [(self.documents[i], s) for s, i in scores[:top_k] if s > 0]

    @staticmethod
    def trim(docs: list[Document], budget_tokens: int) -> list[Document]:
        """Dynamic context trimming: keep as many top docs as the budget allows."""
        kept: list[Document] = []
        spent = 0
        for doc in docs:
            if spent + doc.tokens <= budget_tokens:
                kept.append(doc)
                spent += doc.tokens
        return kept


@dataclass(frozen=True)
class EvidenceSnippet:
    doc_id: str
    title: str
    text: str
    score: float

    @property
    def tokens(self) -> int:
        return estimate_tokens(f"[{self.doc_id}] {self.text}")


def split_sentences(text: str) -> list[str]:
    """Split English and Chinese prose into evidence sentences."""
    parts = re.split(r"(?<=[。！？])|(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 8]


class EvidenceCompressor:
    """Extractive sentence-level evidence selection (public data only).

    Ranking individual sentences instead of whole documents attacks the dominant
    strict-token cost in RAG-style scaffolding: injected `model_input` text.
    IDF is computed over the full sentence corpus, while ``select`` may restrict
    candidates to a shortlist of retrieved documents.  No latent task fields are
    consulted; this is a deterministic, auditable compression stage.
    """

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.snippets: list[EvidenceSnippet] = []
        for doc in documents:
            for sent in split_sentences(doc.text):
                self.snippets.append(EvidenceSnippet(doc.id, doc.title, sent, 0.0))
        self._tf: list[Counter[str]] = []
        self._df: Counter[str] = Counter()
        total_len = 0
        for i, sn in enumerate(self.snippets):
            toks = tokenize(sn.title + " " + sn.text)
            self._tf.append(Counter(toks))
            total_len += len(toks)
            for t in set(toks):
                self._df[t] += 1
        n = max(1, len(self.snippets))
        self._avgdl = total_len / n
        self._n = n

    def select(
        self,
        query: str,
        budget_tokens: int,
        *,
        allowed_docs: set[str] | None = None,
        max_sentences: int = 3,
    ) -> list[EvidenceSnippet]:
        """Score sentences and greedily pack the best ones under a token budget."""
        q = tokenize(query)
        scored: list[tuple[float, str, str, int]] = []
        for i, sn in enumerate(self.snippets):
            if allowed_docs is not None and sn.doc_id not in allowed_docs:
                continue
            toks = tokenize(sn.title + " " + sn.text)
            dl = max(1, len(toks))
            score = 0.0
            for term in q:
                f = self._tf[i].get(term, 0)
                if f == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))
                score += idf * (f * (self.k1 + 1)) / (
                    f + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
                )
            if score > 0:
                scored.append((score, sn.doc_id, sn.text, sn.tokens))
        scored.sort(key=lambda x: (-x[0], x[1], x[2]))
        chosen: list[EvidenceSnippet] = []
        spent = 0
        for score, doc_id, text, cost in scored:
            if len(chosen) >= max_sentences:
                break
            if spent + cost <= budget_tokens:
                chosen.append(EvidenceSnippet(doc_id, "", text, score))
                spent += cost
        return chosen


class SkillSelector:
    """Trigger-based skill routing with explicit token budget and causal masking."""

    def __init__(self, skills: dict[str, Skill]) -> None:
        self.skills = skills

    def select(
        self,
        prompt: str,
        budget_tokens: int,
        *,
        masked: set[str] | None = None,
        max_skills: int = 3,
    ) -> list[Skill]:
        ql = prompt.lower()
        qtoks = set(tokenize(prompt))
        masked = masked or set()
        scored: list[tuple[float, Skill]] = []
        for skill in self.skills.values():
            if skill.id in masked:
                continue
            hits = sum(1 for t in skill.triggers if t.lower() in ql or t.lower() in qtoks)
            if hits > 0:
                scored.append((hits / max(1, len(skill.triggers)), skill))
        scored.sort(key=lambda x: (-x[0], x[1].id))
        chosen: list[Skill] = []
        spent = 0
        for _, skill in scored:
            if len(chosen) >= max_skills:
                break
            if spent + skill.tokens <= budget_tokens:
                chosen.append(skill)
                spent += skill.tokens
        return chosen


_ALLOWED_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_ALLOWED_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_calc(expr: str) -> float:
    """Evaluate a pure arithmetic expression without ``eval``."""
    tree = ast.parse(expr.strip(), mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            a, b = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(b) > 64:
                raise ValueError("exponent too large")
            return float(_ALLOWED_BINOPS[type(node.op)](a, b))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
            return float(_ALLOWED_UNARY[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            args = [_eval(a) for a in node.args]
            if fn == "sqrt" and len(args) == 1 and args[0] >= 0:
                return math.sqrt(args[0])
            if fn == "abs" and len(args) == 1:
                return abs(args[0])
            if fn == "round" and len(args) <= 2:
                return float(round(*args))
        raise ValueError(f"unsupported expression node: {type(node).__name__}")

    return _eval(tree)


class ToolRegistry:
    """Deterministic tools. Each invocation is charged to the ledger."""

    def __init__(self) -> None:
        self.call_count = 0

    def calculator(self, expr: str, ledger: TokenLedger) -> str | None:
        self.call_count += 1
        ledger.add("tool", estimate_tokens(expr), 8, stage="tool", label="calculator", detail=expr)
        try:
            value = safe_calc(expr)
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
            return None
        if abs(value - round(value)) < 1e-9:
            return str(int(round(value)))
        return f"{value:.4f}".rstrip("0").rstrip(".")

    def extract_expression(self, prompt: str) -> str | None:
        """Find an explicit arithmetic expression in a prompt (no hidden gold)."""
        patterns = [
            r"expr\s*=\s*([0-9+\-*/().\s]+)",
            r"表达式\s*[:：=]\s*([0-9+\-*/().\s]+)",
            r"计算\s*([0-9+\-*/().\s]+)[?？。]?\s*$",
        ]
        for pat in patterns:
            m = re.search(pat, prompt, re.IGNORECASE)
            if m:
                cand = m.group(1).strip()
                if any(ch in cand for ch in "+-*/") and any(ch.isdigit() for ch in cand):
                    return cand
        return None


class PlanCache:
    """Test-time memory: reuse (skill bundle, retrieval set, protocol) across queries."""

    def __init__(self) -> None:
        self.entries: dict[str, list[str]] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(prompt: str) -> str:
        toks = sorted(set(tokenize(prompt)))
        return hashlib.sha256(" ".join(toks).encode("utf-8")).hexdigest()[:16]

    def lookup(self, prompt: str) -> list[str] | None:
        k = self.key(prompt)
        if k in self.entries:
            self.hits += 1
            return list(self.entries[k])
        self.misses += 1
        return None

    def store(self, prompt: str, plan: list[str]) -> None:
        self.entries[self.key(prompt)] = list(plan)


def capability_deltas(boost: dict[str, float], skills: list[Skill]) -> dict[str, float]:
    total = dict(boost)
    for skill in skills:
        for cap, delta in skill.targets.items():
            if cap in CAPABILITIES:
                total[cap] = total.get(cap, 0.0) + delta
    return total
