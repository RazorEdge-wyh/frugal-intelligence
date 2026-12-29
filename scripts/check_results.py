"""Audit that every generated results/*.json is named in the documentation.

Prevents unreferenced / orphan results from accumulating, and checks that no
JSON contains NaN or Infinity (which are invalid JSON but Python's json module
emits by default).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results"
DOC_FILES = [ROOT / "README.md", ROOT / "README_zh.md"] + sorted((ROOT / "docs").glob("*.md"))


def scan(obj, path: str = "$") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        bad.append(path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(scan(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(scan(v, f"{path}[{i}]"))
    return bad


def main() -> int:
    docs = "\n".join(p.read_text(encoding="utf-8") for p in DOC_FILES)
    results = sorted(RESULT_DIR.glob("*.json"))
    missing = [p.name for p in results if p.name not in docs]
    invalid: list[str] = []
    for p in results:
        try:
            data = json.loads(p.read_text(encoding="utf-8"),
                              parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
        except ValueError as exc:
            invalid.append(f"{p.name}: {exc}")
            continue
        bad = scan(data)
        if bad:
            invalid.append(f"{p.name}: non-finite at {bad[:3]}")
    print(f"results JSON: {len(results)} | unreferenced: {len(missing)} | invalid: {len(invalid)}")
    for name in missing:
        print(f"  UNREFERENCED {name}")
    for err in invalid:
        print(f"  INVALID {err}")
    return 1 if (missing or invalid) else 0


if __name__ == "__main__":
    sys.exit(main())
