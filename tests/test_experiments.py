"""Reproducibility and headline claim checks on the simulator."""

import json
from pathlib import Path

from frugal.eval.metrics import summarize
from frugal.eval.runner import ExperimentConfig, ExperimentRunner, load_benchmark, load_corpus, load_skills, normalize_answer
from frugal.methods import METHODS

ROOT = Path(__file__).resolve().parents[1]


def make_runner(seed: int = 20261225) -> ExperimentRunner:
    cfg = ExperimentConfig(
        seed=seed,
        method_params={"exo": json.loads((ROOT / "benchmarks" / "exo_config.json").read_text(encoding="utf-8"))},
    )
    return ExperimentRunner(
        corpus=load_corpus(ROOT / "benchmarks" / "corpus.jsonl"),
        skills=load_skills(ROOT / "benchmarks" / "skills.json"),
        config=cfg,
    )


def test_all_methods_are_deterministic():
    tasks = [t for t in load_benchmark(ROOT / "benchmarks" / "tasks.jsonl") if t.split == "test"][:8]
    for name in METHODS:
        a = make_runner().run(name, tasks)
        b = make_runner().run(name, tasks)
        assert [(r.answer, r.usage.total, r.correct) for r in a] == [
            (r.answer, r.usage.total, r.correct) for r in b
        ], f"non-deterministic method: {name}"


def test_usage_matches_ledger_strict_tokens():
    tasks = [t for t in load_benchmark(ROOT / "benchmarks" / "tasks.jsonl") if t.split == "test"][:6]
    for name in METHODS:
        for r in make_runner().run(name, tasks):
            assert r.usage.total == r.meta["breakdown"]["strict_tokens"], name
            assert r.usage.total > 0


def test_strict_token_inequality_on_main_seed():
    """EXO strictly improves weak accuracy under the frontier token budget.

    The stronger 5pp near-parity claim was FALSIFIED after fixing the shared
    noise copula and strengthening the frontier baseline with concision; see
    ``docs/LIMITS.md`` and ``results/strong_baseline_audit.json``.  This test
    only locks the surviving, weaker invariant.
    """
    tasks = [t for t in load_benchmark(ROOT / "benchmarks" / "tasks.jsonl") if t.split == "test"]
    runner = make_runner()
    res = runner.run_all(["direct_weak", "exo", "direct_strong"], tasks)
    s = summarize(res)
    by = {m.method: m for m in s.methods}
    assert by["exo"].accuracy > by["direct_weak"].accuracy + 0.30
    assert by["exo"].mean_tokens < by["direct_strong"].mean_tokens
    assert s.strong_accuracy - by["exo"].accuracy <= 0.10


def test_answer_normalization_strips_citations():
    assert normalize_answer("Final Answer: Apollo 11 (from space_missions)") == "apollo 11"
    assert normalize_answer("[geo_capitals] Canberra.") == "canberra"
    assert normalize_answer("  YES. ") == "yes"
