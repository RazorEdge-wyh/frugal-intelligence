"""Deterministic, public-prompt-only certificates for zero-leakage verification.

A *certificate* is a decidable predicate C(prompt, public_evidence, candidate)
whose truth can be checked without any frontier model and without access to
hidden task fields.  Passing a certificate is a **necessary**, not sufficient,
condition for correctness; a verifier-first method may therefore reject good
candidates (false negatives) but should rarely accept bad ones (false
positives).

Three certificate families are implemented:

1. ``arithmetic`` — explicit expression in the public prompt evaluated by the
   AST-safe calculator (exact).
2. ``format`` — public output contract (JSON keys / table columns / step count /
   explicit ``Final Answer:`` target) checked by a deterministic parser.
3. ``grounding`` — candidate answer literally appears in retrieved public
   evidence passages (extractive-attribution check, a la RAG citation
   verification).  Its precision depends entirely on whether answers are
   extractive; see ``experiments/certificate_coverage.py`` for the audit.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .accounting import TokenLedger
from .resources import Document, ToolRegistry


@dataclass(frozen=True)
class Certificate:
    kind: str
    passed: bool
    detail: str = ""
    vacuous: bool = False


def _norm(s: str) -> str:
    return s.strip().lower().rstrip(".,;：。 ")


def check_arithmetic(prompt: str, candidate: str, tools: ToolRegistry,
                     ledger: TokenLedger) -> Certificate | None:
    expr = tools.extract_expression(prompt)
    if expr is None:
        return None
    result = tools.calculator(expr, ledger)
    if result is None:
        return None
    passed = _norm(candidate) == _norm(result)
    return Certificate("arithmetic", passed, f"expr={expr} -> {result}")


def check_format(prompt: str, candidate: str,
                 response: str | None = None) -> Certificate | None:
    """Check explicit public output contracts without reading gold answers.

    Contracts are split by what the observable object supports:
    * *answer-level* (JSON keys / final-answer target or label) can be checked
      on the extracted candidate answer;
    * *response-level* (table layout / step count) require the full response
      text and are skipped when ``response is None`` — checking them against a
      bare answer is a construct error that rejects every correct answer.
    """
    low = prompt.lower()
    checks: list[tuple[str, bool]] = []
    # JSON key contract: "keys 'name' and 'count' where count is 4 in JSON format"
    if "json" in low and "key" in low:
        keys = re.findall(r"['\"]([a-zA-Z_][a-zA-Z0-9_]*)['\"]", prompt)
        try:
            obj = json.loads(candidate)
            ok = isinstance(obj, dict) and all(k in obj for k in keys)
            # Publicly stated fixed values, e.g. "where count is 4"
            for m in re.finditer(r"where\s+['\"]?([a-zA-Z_][a-zA-Z0-9_]*)['\"]?\s+is\s+(\d+)", prompt):
                ok = ok and str(obj.get(m.group(1))) == m.group(2)
            checks.append(("json_keys", bool(keys) and ok))
        except (ValueError, TypeError):
            checks.append(("json_keys", False))
    if response is not None:
        # Table contract: "table with columns 'item' and 'qty' with 2 rows"
        if "table" in low and "column" in low:
            cols = re.findall(r"['\"]([a-zA-Z_][a-zA-Z0-9_]*)['\"]", prompt)
            lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
            rows = re.search(r"with\s+(\d+)\s+rows?", prompt)
            header_ok = bool(cols) and bool(lines) and all(c in lines[0].lower() for c in cols)
            row_ok = True if rows is None else len(lines) >= int(rows.group(1)) + 1
            checks.append(("table", header_ok and row_ok))
        # Step-count contract: "List exactly N steps ... Final Answer: N"
        m_steps = re.search(r"exactly\s+(\d+)\s+steps?", prompt)
        if m_steps:
            n_steps = int(m_steps.group(1))
            lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
            checks.append(("steps", len(lines) >= n_steps))
    # Explicit final-answer target in the prompt, e.g. "end with Final Answer: 4".
    # Placeholders such as "<answer>" or "<number>" specify a *label*, not a
    # literal value: requiring candidate == "<answer>" is a construct bug that
    # rejects every correct answer on placeholder-contract prompts.
    m_target = re.search(r"end with\s+final\s+answer\s*:\s*([^\n.]+)", prompt, re.IGNORECASE)
    if m_target:
        target = _norm(m_target.group(1))
        got = _norm(candidate.split("Final Answer:")[-1] if "Final Answer:" in candidate else candidate)
        if re.fullmatch(r"<[^>]+>", target):
            checks.append(("final_label", bool(got)))
        else:
            checks.append(("final_target", got == target))
    if not checks:
        return None
    vacuous = all(k == "final_label" for k, _ in checks)
    return Certificate("format", all(ok for _, ok in checks),
                       ",".join(f"{k}={int(ok)}" for k, ok in checks),
                       vacuous=vacuous)


def is_extractive_prompt(prompt: str) -> bool:
    """True when the public prompt asks for an answer grounded in passages.

    Requiring a candidate to appear in retrieved documents is only meaningful
    for extractive questions; applying it to arithmetic or format tasks is a
    construct error that rejects exact gold answers (e.g. 67*3-8 = 193).
    """
    low = prompt.strip().lower()
    return low.startswith("according to ") or "according to passage" in low


def check_grounding(candidate: str, docs: list[Document],
                    applicable: bool = True) -> Certificate | None:
    """Extractive attribution: candidate must appear in public evidence."""
    if not applicable or not docs:
        return None
    ans = _norm(candidate)
    if not ans or len(ans) < 2:
        return Certificate("grounding", False, "empty")
    hay = " ".join(_norm(d.text) + " " + _norm(d.title) for d in docs)
    if len(ans) <= 3 and ans.isalnum():
        # Short tokens (years, element symbols) need word boundaries to avoid
        # accidental substring hits such as "Na" inside "Napoleon".
        hit = re.search(r"(?<![a-z0-9])" + re.escape(ans) + r"(?![a-z0-9])", hay) is not None
    else:
        hit = ans in hay
    return Certificate("grounding", hit, f"docs={len(docs)}")


def check_type_consistency(prompt: str, candidate: str) -> Certificate | None:
    """Answer-type predicate derived solely from the public question wording."""
    low = prompt.lower()
    ans = candidate.strip()
    rules: list[tuple[str, bool]] = []
    if "in what year" in low or "what year" in low:
        rules.append(("year", re.search(r"\b(1[89]\d\d|20\d\d)\b", ans) is not None))
    if "who " in low or "who's" in low:
        rules.append(("person", not re.fullmatch(r"[\d.,\s+\-*/()]+", ans)))
    if "how many" in low or "expr =" in low:
        rules.append(("numeric", re.search(r"\d", ans) is not None))
    if not rules:
        return None
    return Certificate("type", all(ok for _, ok in rules),
                       ",".join(f"{k}={int(ok)}" for k, ok in rules))


_STOPWORDS = set(
    "a an the of in on at to for and or is are was were be by with from what "
    "which who whom whose when where how many much did does do according "
    "passage space_missions history_dates computing sports inventions "
    "geo_capitals chemistry languages astronomy physics_units scientists "
    "economics math_defs".split()
)


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower())) - _STOPWORDS


def check_grounding_strict(candidate: str, prompt: str, docs: list[Document],
                           top_sentences: int = 1) -> Certificate | None:
    """Attribution check restricted to the most question-relevant sentence(s).

    Still only an attribution predicate, NOT a correctness certificate: another
    entity in the same sentence can satisfy it.  Narrowing the sentence window
    reduces the attacker's candidate pool at a measurable recall cost.
    """
    if not is_extractive_prompt(prompt) or not docs:
        return None
    sentences: list[str] = []
    for d in docs:
        for s in re.split(r"(?<=[.!?])\s+|\n+", d.text):
            s = s.strip()
            if len(s) >= 12:
                sentences.append(s)
    q = _tokens(prompt)
    ranked = sorted(sentences,
                    key=lambda s: (len(q & _tokens(s)), -len(s)), reverse=True)
    hay = " ".join(ranked[:top_sentences]).lower()
    ans = _norm(candidate)
    if not ans or len(ans) < 2:
        return Certificate("grounding_strict", False, "empty")
    if len(ans) <= 3 and ans.isalnum():
        hit = re.search(r"(?<![a-z0-9])" + re.escape(ans) + r"(?![a-z0-9])", hay) is not None
    else:
        hit = ans in hay
    return Certificate("grounding_strict", hit, f"top={top_sentences}")


def check_all(prompt: str, candidate: str, docs: list[Document],
              tools: ToolRegistry, ledger: TokenLedger,
              *, include_type: bool = False,
              response: str | None = None,
              grounding_top_sentences: int | None = None) -> list[Certificate]:
    """Conjunction of all applicable certificates for a candidate."""
    ground = (check_grounding_strict(candidate, prompt, docs, grounding_top_sentences)
              if grounding_top_sentences is not None
              else check_grounding(candidate, docs, is_extractive_prompt(prompt)))
    out: list[Certificate] = []
    for fn, args in (
        (check_arithmetic, (prompt, candidate, tools, ledger)),
        (check_format, (prompt, candidate, response)),
        (lambda *a: ground, ()),
    ):
        cert = fn(*args)  # type: ignore[arg-type]
        if cert is not None and not cert.vacuous:
            out.append(cert)
    if include_type:
        cert = check_type_consistency(prompt, candidate)
        if cert is not None:
            out.append(cert)
    return out


# Kinds that may serve as *accept* evidence when combined with k-sample
# agreement.  ``type`` is deliberately excluded: it checks only answer type
# (year / numeric / person), so a plausible wrong answer of the same type
# (e.g. rate*hours+bonus +/- delta) passes it.  Type predicates remain useful
# as a consistency *filter* inside the conjunction, never as sole accept proof.
ACCEPT_PREDICATE_KINDS = frozenset(
    {"arithmetic", "format", "grounding", "grounding_strict"}
)


def sound_predicate_present(certs: list[Certificate]) -> bool:
    """True if at least one non-type public-prompt predicate is applicable."""
    return any(c.kind in ACCEPT_PREDICATE_KINDS for c in certs)


def clears_sound_certificates(certs: list[Certificate]) -> bool:
    """A candidate clears only when a sound predicate exists and all pass."""
    return sound_predicate_present(certs) and all(c.passed for c in certs)


def applicable_kinds(prompt: str, docs: list[Document], tools: ToolRegistry,
                     ledger: TokenLedger) -> list[str]:
    """Which certificates are active for a prompt, using a dummy candidate."""
    return [c.kind for c in check_all(prompt, "X", docs, tools, ledger)]
