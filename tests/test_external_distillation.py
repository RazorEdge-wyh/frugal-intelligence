"""Regression tests for cost-dominated external distillation (Theorem 9)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import build_runner, split_tasks
from frugal.distillation import DistillateBank
from frugal.eval.runner import ExperimentConfig
from frugal.eval.metrics import summarize


def test_bank_uses_only_public_prompts():
    dev = split_tasks("dev")
    r = build_runner(ExperimentConfig())
    bank = DistillateBank.build([t.prompt for t in dev], r.strong)
    assert len(bank.entries) == 4
    assert bank.build_cost_usd > 0
    assert bank.build_tokens > 0
    for e in bank.entries:
        assert "answer" not in e.id.lower()
        # Protocol templates mention "Final Answer: <answer>" as a format
        # contract, but must never store any task's actual answer string.
        for t in dev[:10]:
            assert t.answer.lower() not in e.text.lower()
    assert abs(bank.amortized_usd(60) - bank.build_cost_usd / 60) < 1e-12


def test_teacher_judge_charges_frontier_price_and_short_budget():
    from frugal.accounting import TokenLedger
    from frugal.providers.simulated import SimulatedProvider
    from frugal.types import Task

    cfg = ExperimentConfig()
    judge = SimulatedProvider(cfg.strong_profile, seed=cfg.seed)
    ledger = TokenLedger(price=cfg.weak_profile.price)
    task = Task(id="t1", prompt="q", answer="42")
    judge.verify(
        "42", task, ledger,
        meta={"teacher": True, "teacher_input_tokens": 140, "teacher_output_tokens": 24},
    )
    v = [e for e in ledger.entries if e.category == "verification"]
    assert len(v) == 1
    assert v[0].input_tokens == 140 and v[0].output_tokens == 24
    assert v[0].price == cfg.strong_profile.price
    assert abs(ledger.cost_usd - cfg.strong_profile.price.usd(140, 24)) < 1e-12


def test_amortisation_charged_only_to_bank_consumers():
    dev, test = split_tasks("dev"), split_tasks("test")[:6]
    r0 = build_runner(ExperimentConfig())
    bank = DistillateBank.build([t.prompt for t in dev], r0.strong)
    cfg = ExperimentConfig(
        distillate_bank=bank, distill_n_uses=60,
        method_params={"offline_distill": {}},
    )
    r = build_runner(cfg)
    res = r.run_all(["direct_strong", "offline_distill"], test)
    assert all(x.meta["amortized_usd"] == 0.0 for x in res["direct_strong"])
    assert any(x.meta["amortized_usd"] > 0.0 for x in res["offline_distill"])
    for x in res["offline_distill"]:
        assert (x.meta["amortized_usd"] > 0.0) == x.meta["used_distillate"]
        assert abs(x.meta["cost_usd_allin"] - x.meta["cost_usd"] - x.meta["amortized_usd"]) < 1e-12
        assert x.usage.total == x.meta["breakdown"]["strict_tokens"]


def test_cost_dominated_feasibility_on_main_seed():
    dev, test = split_tasks("dev"), split_tasks("test")
    r0 = build_runner(ExperimentConfig())
    bank = DistillateBank.build([t.prompt for t in dev], r0.strong)
    cfg = ExperimentConfig(
        distillate_bank=bank, distill_n_uses=60,
        method_params={
            "exo": {},
            "online_teacher_verify": {
                "n_samples": 6, "teacher_input_tokens": 140, "teacher_output_tokens": 24,
            },
        },
    )
    r = build_runner(cfg)
    s = summarize(r.run_all(["direct_strong", "online_teacher_verify"], test))
    by = {m.method: m for m in s.methods}
    h, st = by["online_teacher_verify"], by["direct_strong"]
    assert h.accuracy >= st.accuracy - 0.05
    assert h.mean_cost_allin_usd < st.mean_cost_allin_usd
    assert h.mean_tokens > st.mean_tokens  # more tokens, lower cost
