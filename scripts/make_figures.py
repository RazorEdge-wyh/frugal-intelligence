#!/usr/bin/env python3
"""Generate publication-ready SVG figures directly from results JSON.

Pure stdlib; no matplotlib required.  Figures are rendered on an explicit
light card so they remain readable in both light and dark GitHub themes.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BG = "#ffffff"
INK = "#17202a"
MUTED = "#5d6d7e"
GRID = "#e5e9ee"
BLUE = "#2563eb"
RED = "#dc2626"
GREEN = "#059669"
AMBER = "#d97706"
PURPLE = "#7c3aed"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def frame(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        f'<rect width="{w}" height="{h}" fill="{BG}" rx="12"/>',
        f'<text x="36" y="44" font-family="system-ui, sans-serif" font-size="20" font-weight="700" fill="{INK}">{esc(title)}</text>',
        f'<text x="36" y="68" font-family="system-ui, sans-serif" font-size="12" fill="{MUTED}">{esc(subtitle)}</text>',
    ]


def fig_efficiency_frontier() -> None:
    summary = json.loads((RES / "ablation_summary.json").read_text(encoding="utf-8"))
    methods = summary["methods"]
    strong_tok = summary["strong_mean_tokens"]
    strong_acc = summary["strong_accuracy"]
    pareto = set(summary["pareto"])

    w, h = 860, 520
    x0, y0, pw, ph = 90, 110, 690, 330
    xmax = max(560.0, max(m["mean_tokens"] for m in methods) * 1.08)
    ymin, ymax = 0.30, 1.00

    def X(t: float) -> float:
        return x0 + (t / xmax) * pw

    def Y(a: float) -> float:
        return y0 + ph - ((a - ymin) / (ymax - ymin)) * ph

    out = frame(w, h, "Accuracy vs. Total Tokens (Held-out Test, Mechanistic Simulation)",
                "Strict once-only accounting; lower-left is better. Dashed line = frontier baseline tokens.")
    for i in range(4):
        v = ymin + i * (ymax - ymin) / 3
        y = Y(v)
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{x0-10}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="{MUTED}" font-family="system-ui">{v:.2f}</text>')
    for t in (0, 100, 200, 300, 400, 500):
        if t > xmax:
            break
        x = X(t)
        out.append(f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0+ph}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{x:.1f}" y="{y0+ph+22}" text-anchor="middle" font-size="11" fill="{MUTED}" font-family="system-ui">{t}</text>')
    out.append(f'<text x="{x0+pw/2:.1f}" y="{h-16}" text-anchor="middle" font-size="12" fill="{INK}" font-family="system-ui">Mean total tokens per query (all components)</text>')
    out.append(f'<text x="26" y="{y0+ph/2:.1f}" transform="rotate(-90 26 {y0+ph/2:.1f})" text-anchor="middle" font-size="12" fill="{INK}" font-family="system-ui">Accuracy</text>')

    sx = X(strong_tok)
    out.append(f'<line x1="{sx:.1f}" y1="{y0}" x2="{sx:.1f}" y2="{y0+ph}" stroke="{RED}" stroke-width="2" stroke-dasharray="6 4"/>')
    out.append(f'<text x="{sx+6:.1f}" y="{y0+14}" font-size="11" fill="{RED}" font-family="system-ui">frontier budget {strong_tok:.0f}t</text>')
    hy = Y(strong_acc)
    out.append(f'<line x1="{x0}" y1="{hy:.1f}" x2="{x0+pw}" y2="{hy:.1f}" stroke="{RED}" stroke-width="1" stroke-dasharray="3 4" opacity="0.6"/>')

    # Pareto staircase
    pm = sorted([m for m in methods if m["method"] in pareto], key=lambda m: m["mean_tokens"])
    if len(pm) >= 2:
        pts = " ".join(f"{X(m['mean_tokens']):.1f},{Y(m['accuracy']):.1f}" for m in pm)
        out.append(f'<polyline points="{pts}" fill="none" stroke="{PURPLE}" stroke-width="2" stroke-dasharray="2 3" opacity="0.7"/>')

    offsets = {
        "direct_strong": (10, -10), "exo": (-92, -14), "cascade": (8, 8),
        "rag": (8, -8), "verification": (8, 14), "tools": (10, -8),
        "skills": (10, 14), "prompt_program": (-118, -8),
        "external_cot": (10, 16), "direct_weak": (10, -8),
    }
    for m in methods:
        x, y = X(m["mean_tokens"]), Y(m["accuracy"])
        name = m["method"]
        col = RED if name == "direct_strong" else (BLUE if name == "exo" else (GREEN if name in pareto else AMBER))
        r = 8 if name in ("direct_strong", "exo") else 5.5
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{col}" stroke="{BG}" stroke-width="1.5"/>')
        dx, dy = offsets.get(name, (8, -8))
        out.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" font-size="11" font-weight="600" fill="{INK}" font-family="system-ui">{esc(name)}</text>')
    out.append("</svg>")
    (FIG / "accuracy_vs_tokens.svg").write_text("\n".join(out), encoding="utf-8")


def fig_budget_frontier() -> None:
    d = json.loads((RES / "budget_sweep.json").read_text(encoding="utf-8"))
    pts = d["points"]
    w, h = 860, 440
    x0, y0, pw, ph = 90, 100, 690, 270
    xmax = 550.0
    ymin, ymax = 0.75, 1.00

    def X(t: float) -> float:
        return x0 + (t / xmax) * pw

    def Y(a: float) -> float:
        return y0 + ph - ((a - ymin) / (ymax - ymin)) * ph

    out = frame(w, h, "EXO Accuracy vs. Mean Token Budget",
                "Frozen dev-selected controller; held-out test. Dashed line = frontier accuracy.")
    for v in (0.80, 0.85, 0.90, 0.95, 1.00):
        y = Y(v)
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{x0-10}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="{MUTED}" font-family="system-ui">{v:.2f}</text>')
    for t in (100, 200, 300, 400, 500):
        x = X(t)
        out.append(f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0+ph}" stroke="{GRID}"/>')
        out.append(f'<text x="{x:.1f}" y="{y0+ph+22}" text-anchor="middle" font-size="11" fill="{MUTED}" font-family="system-ui">{t}</text>')
    out.append(f'<text x="{x0+pw/2:.1f}" y="{h-16}" text-anchor="middle" font-size="12" fill="{INK}" font-family="system-ui">Mean token budget cap</text>')

    hy = Y(d["strong_accuracy"])
    out.append(f'<line x1="{x0}" y1="{hy:.1f}" x2="{x0+pw}" y2="{hy:.1f}" stroke="{RED}" stroke-width="2" stroke-dasharray="6 4"/>')
    out.append(f'<text x="{x0+pw-6}" y="{hy-8:.1f}" text-anchor="end" font-size="11" fill="{RED}" font-family="system-ui">frontier {d["strong_accuracy"]:.3f} @ {d["strong_mean_tokens"]:.0f}t</text>')

    coords = " ".join(f"{X(p['target_mean_budget']):.1f},{Y(p['accuracy']):.1f}" for p in pts)
    out.append(f'<polyline points="{coords}" fill="none" stroke="{BLUE}" stroke-width="3"/>')
    for p in pts:
        x, y = X(p["target_mean_budget"]), Y(p["accuracy"])
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{BLUE}" stroke="{BG}" stroke-width="1.5"/>')
        out.append(f'<text x="{x:.1f}" y="{y-12:.1f}" text-anchor="middle" font-size="10" fill="{INK}" font-family="system-ui">{p["accuracy"]:.3f}</text>')
    out.append("</svg>")
    (FIG / "budget_frontier.svg").write_text("\n".join(out), encoding="utf-8")


def fig_domain_breakdown() -> None:
    rows = [json.loads(l) for l in (RES / "traces.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tasks = {t["id"]: t for t in (
        json.loads(l) for l in (ROOT / "benchmarks" / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    )}
    domains = sorted({t["domain"] for t in tasks.values()})
    series = [("direct_strong", RED), ("exo", BLUE), ("direct_weak", AMBER)]
    by: dict[tuple[str, str], float] = {}
    for m, _ in series:
        for d in domains:
            sub = [r for r in rows if r["method"] == m and tasks[r["task_id"]]["domain"] == d]
            by[(m, d)] = sum(r["correct"] for r in sub) / max(1, len(sub))

    w, h = 900, 440
    x0, y0, pw, ph = 80, 100, 780, 260
    n = len(domains)
    gw = pw / n
    bw = gw * 0.24
    out = frame(w, h, "Per-Domain Accuracy: Frontier vs. EXO vs. Weak",
                "Held-out test; mechanistic simulation. EXO wins on externalizable domains, loses on novel reasoning.")
    for v in (0.0, 0.25, 0.50, 0.75, 1.0):
        y = y0 + ph - v * ph
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{x0-10}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="{MUTED}" font-family="system-ui">{v:.2f}</text>')
    for i, d in enumerate(domains):
        gx = x0 + i * gw
        for j, (m, col) in enumerate(series):
            bx = gx + gw * 0.10 + j * bw
            bh = by[(m, d)] * ph
            out.append(f'<rect x="{bx:.1f}" y="{y0+ph-bh:.1f}" width="{bw-3:.1f}" height="{bh:.1f}" fill="{col}" rx="2"/>')
        out.append(f'<text x="{gx+gw/2:.1f}" y="{y0+ph+20}" text-anchor="middle" font-size="10" fill="{INK}" font-family="system-ui">{esc(d)}</text>')
    lx = x0
    for m, col in series:
        out.append(f'<rect x="{lx}" y="{h-38}" width="12" height="12" fill="{col}" rx="2"/>')
        out.append(f'<text x="{lx+18}" y="{h-28}" font-size="11" fill="{INK}" font-family="system-ui">{m}</text>')
        lx += 170
    out.append("</svg>")
    (FIG / "domain_breakdown.svg").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    fig_efficiency_frontier()
    fig_budget_frontier()
    fig_domain_breakdown()
    print("generated figures:", ", ".join(p.name for p in sorted(FIG.glob("*.svg"))))
