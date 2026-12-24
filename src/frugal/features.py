"""Public-prompt feature extraction for learned capability routing.

Only ``prompt`` text is used — no task metadata, ground truth, or latent
capability vectors.  This is the same information a production router has.
"""

from __future__ import annotations

import re

from .methods.exo import triage


FEATURE_NAMES = (
    "bias",
    "chars_200",
    "words_20",
    "sentences",
    "has_expr",
    "has_according_to",
    "has_json",
    "has_format",
    "has_if_then",
    "has_must",
    "has_which",
    "has_born_year",
    "has_steps",
    "has_next_number",
    "has_yes_no",
    "triage_tool",
    "triage_rag",
    "triage_skill",
    "triage_frontier",
)


def extract_features(prompt: str) -> list[float]:
    low = prompt.lower()
    t = triage(prompt)
    return [
        1.0,
        min(4.0, len(prompt) / 200.0),
        min(4.0, len(re.findall(r"[a-z0-9]+", low)) / 20.0),
        min(4.0, len(re.findall(r"[.!?。？！]", low)) / 3.0),
        float(bool(re.search(r"expr\s*=|表达式|计算\s*[0-9+\-*/()]", low))),
        float("according to" in low or "根据" in low),
        float("json" in low),
        float("format" in low or "格式" in low),
        float("if " in low and "then" in low),
        float("must " in low or "必然" in low),
        float("which " in low),
        float("born" in low or "year" in low or "哪一年" in low),
        float("step" in low or "步骤" in low),
        float("next number" in low or "sequence" in low),
        float("yes or no" in low or "yes or no." in low),
        t["tool"], t["rag"], t["skill"], t["frontier"],
    ]


def sigmoid(x: float) -> float:
    import math
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)
