"""Semantically equivalent external representation formats.

The same fixed semantic payload can be encoded in several surface formats.
Holding the payload constant isolates the *pure format cost* (tokens spent on
delimiters, keys, boilerplate) from the information content.  Any accuracy
difference observed on real models is therefore attributable to how the model
parses the encoding, not to what information was provided.

Formats:
  ``prose``    natural-language instructions and labelled evidence
  ``markdown`` headings and bullets
  ``xml``      explicit tagged elements
  ``json``     JSON objects with string keys
  ``yaml``     indentation-based key/value
  ``compact``  minimal delimiter-separated symbolic encoding
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .resources import EvidenceSnippet
from .providers.simulated import estimate_tokens

FORMAT_NAMES = ("prose", "markdown", "xml", "json", "yaml", "compact")

# Fixed semantic payload for the EXO execution contract.
CONTRACT_PAYLOAD = {
    "style": "concise",
    "checks": "units and signs",
    "final": "Final Answer: <answer>",
    "confidence": "Confidence: <0-1>",
}


def render_contract(fmt: str) -> str:
    """Render ``CONTRACT_PAYLOAD`` in ``fmt`` without changing its meaning."""
    p = CONTRACT_PAYLOAD
    if fmt == "markdown":
        return (
            "## Protocol\n"
            f"- style: {p['style']}\n"
            f"- check: {p['checks']}\n"
            f"- end with: {p['final']}\n"
            f"- report: {p['confidence']}"
        )
    if fmt == "xml":
        return (
            "<protocol>"
            f"<style>{p['style']}</style>"
            f"<check>{p['checks']}</check>"
            f"<final>{p['final']}</final>"
            f"<report>{p['confidence']}</report>"
            "</protocol>"
        )
    if fmt == "json":
        return (
            '{"protocol":{"style":"concise","check":"units and signs",'
            '"final":"Final Answer: <answer>","report":"Confidence: <0-1>"}}'
        )
    if fmt == "yaml":
        return (
            "protocol:\n"
            f"  style: {p['style']}\n"
            f"  check: {p['checks']}\n"
            f"  final: {p['final']}\n"
            f"  report: {p['confidence']}"
        )
    if fmt == "compact":
        return "P:concise|units,signs|FINAL:Final Answer: <answer>|CONF:<0-1>"
    if fmt == "prose":
        return (
            "Protocol: be concise; check units and signs; "
            "end with 'Final Answer: <answer>'. Confidence: <0-1>."
        )
    raise ValueError(f"unknown format: {fmt}")


@dataclass(frozen=True)
class EvidenceBlock:
    doc_id: str
    title: str
    text: str


def render_evidence(blocks: Iterable[EvidenceBlock], fmt: str) -> str:
    """Render evidence blocks in ``fmt`` with identical semantic fields."""
    items = list(blocks)
    if fmt == "markdown":
        return "\n".join(f"### [{b.doc_id}] {b.title}\n{b.text}" for b in items)
    if fmt == "xml":
        return "\n".join(
            f'<evidence id="{b.doc_id}"><title>{b.title}</title>'
            f"<text>{b.text}</text></evidence>"
            for b in items
        )
    if fmt == "json":
        import json
        return "\n".join(
            json.dumps({"id": b.doc_id, "title": b.title, "text": b.text}, ensure_ascii=False)
            for b in items
        )
    if fmt == "yaml":
        return "\n".join(
            f"- id: {b.doc_id}\n  title: {b.title}\n  text: {b.text}" for b in items
        )
    if fmt == "compact":
        return "\n".join(f"{b.doc_id}|{b.title}|{b.text}" for b in items)
    if fmt == "prose":
        return "\n".join(f"[{b.doc_id}] {b.title}: {b.text}" for b in items)
    raise ValueError(f"unknown format: {fmt}")


def format_cost_profile(sample: list[EvidenceSnippet] | None = None) -> dict[str, dict]:
    """Measure exact deterministic token cost of each format on fixed payloads."""
    if sample is None:
        sample = [
            EvidenceSnippet("inventions", "Invention timeline",
                            "The telephone was patented by Alexander Graham Bell in 1876.", 1.0),
            EvidenceSnippet("scientists", "Scientist biographies",
                            "Alexander Graham Bell was born in 1847 in Edinburgh.", 1.0),
        ]
    blocks = [EvidenceBlock(s.doc_id, s.title, s.text) for s in sample]
    out: dict[str, dict] = {}
    for fmt in FORMAT_NAMES:
        c = render_contract(fmt)
        e = render_evidence(blocks, fmt)
        out[fmt] = {
            "contract_chars": len(c),
            "contract_tokens": estimate_tokens(c),
            "evidence_chars": len(e),
            "evidence_tokens": estimate_tokens(e),
            "total_tokens": estimate_tokens(c) + estimate_tokens(e),
        }
    base = min(v["total_tokens"] for v in out.values())
    for fmt, v in out.items():
        v["overhead_vs_cheapest_tokens"] = v["total_tokens"] - base
        v["overhead_ratio"] = round(v["total_tokens"] / base, 4)
    return out
