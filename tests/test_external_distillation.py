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
                "judge_mode": "blind_short",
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


def test_blind_judges_do_not_read_ground_truth():
    """A zero-capability blind judge must never accept the right answer.

    With ``judge_capability=0`` the judge has no discriminative power; the
    oracle-leaky mode still accepts ~50% of correct candidates because it reads
    ``task.answer``, while both deployable blind modes reject everything.  This
    behaviourally certifies that the blind verdict is not driven by
    ``is_correct``.
    """
    from frugal.accounting import TokenLedger
    from frugal.providers.simulated import SimulatedProvider
    from frugal.types import Task

    cfg = ExperimentConfig()
    judge = SimulatedProvider(cfg.strong_profile, seed=cfg.seed)
    tasks = split_tasks("test")[:20]
    for mode in ("blind_short", "blind_compare"):
        accepted = 0
        for t in tasks:
            ok, _ = judge.verify(
                t.answer, t, TokenLedger(price=judge.price),
                meta={"teacher": True, "judge_mode": mode, "judge_capability": 0.0},
            )
            accepted += int(ok)
        assert accepted == 0, (mode, accepted)
    leaky_accepted = sum(
        int(judge.verify(
            t.answer, t, TokenLedger(price=judge.price),
            meta={"teacher": True, "judge_mode": "oracle_leaky", "judge_capability": 0.0},
        )[0])
        for t in tasks
    )
    assert leaky_accepted >= 5


def test_blind_compare_charges_full_solve_output():
    from frugal.accounting import TokenLedger
    from frugal.providers.simulated import SimulatedProvider
    from frugal.types import Task

    cfg = ExperimentConfig()
    judge = SimulatedProvider(cfg.strong_profile, seed=cfg.seed)
    t = Task(id="t-out", prompt="q", answer="7", difficulty=0.8)
    out = {}
    for mode in ("blind_short", "blind_compare"):
        led = TokenLedger(price=judge.price)
        judge.verify(
            "7", t, led,
            meta={"teacher": True, "judge_mode": mode,
                  "teacher_input_tokens": 140, "teacher_output_tokens": 24},
        )
        out[mode] = [e.output_tokens for e in led.entries if e.category == "verification"][0]
    assert out["blind_short"] == 24
    assert out["blind_compare"] > 200


def test_sample_rho_preserves_calibration():
    from frugal.accounting import TokenLedger
    from frugal.providers.simulated import SimulatedProvider

    cfg = ExperimentConfig()
    tasks = split_tasks("test")
    for rho in (0.0, 0.5, 1.0):
        w = SimulatedProvider(cfg.weak_profile, seed=cfg.seed, sample_rho=rho)
        realized, expected = [], []
        for i in range(5):
            for t in tasks:
                resp = w.generate(t.prompt, TokenLedger(), task=t, meta={"attempt": i})
                realized.append(int(resp.meta["correct"]))
                expected.append(w.probability(t))
        assert abs(sum(realized) / len(realized) - sum(expected) / len(expected)) < 0.05


def test_zero_judge_deployable_baseline_never_calls_frontier_judge():
    dev, test = split_tasks("dev"), split_tasks("test")
    r0 = build_runner(ExperimentConfig())
    bank = DistillateBank.build([t.prompt for t in dev], r0.strong, build_mode="per_card")
    cfg = ExperimentConfig(
        distillate_bank=bank, distill_n_uses=60,
        method_params={"tool_oracle_distill": {
            "n_samples": 2, "confidence_threshold": 0.75,
        }},
    )
    rows = build_runner(cfg).run("tool_oracle_distill", test)
    assert all(not any(e.stage == "teacher_verify" for e in x.events) for x in rows)
    assert any(x.meta["breakdown"]["by_category"].get("tool", 0) > 0 for x in rows)
    # Only the public prompt may drive the calculator / routing decision.
    assert all(x.usage.total == x.meta["breakdown"]["strict_tokens"] for x in rows)


def test_adaptive_judge_gate_controls_frontier_verdict_calls():
    test = split_tasks("test")[:8]
    for thr, expect_judge in ((0.0, False), (1.01, True)):
        cfg = ExperimentConfig(method_params={"adaptive_judge_distill": {
            "n_samples": 2, "confidence_threshold": thr,
        }})
        rows = build_runner(cfg).run("adaptive_judge_distill", test)
        called = [any(e.stage == "teacher_verify" for e in x.events) for x in rows]
        assert all(called) is expect_judge


def test_confidence_overconfidence_degrades_confidence_routing():
    dev, test = split_tasks("dev"), split_tasks("test")
    r0 = build_runner(ExperimentConfig())
    bank = DistillateBank.build([t.prompt for t in dev], r0.strong, build_mode="per_card")
    params = {"tool_oracle_distill": {"n_samples": 4, "confidence_threshold": 0.75}}
    acc = {}
    for bias in (0.0, 0.20):
        cfg = ExperimentConfig(
            distillate_bank=bank, distill_n_uses=60,
            method_params=params, weak_confidence_bias=bias,
        )
        rows = build_runner(cfg).run("tool_oracle_distill", test)
        acc[bias] = sum(x.correct for x in rows) / len(rows)
    assert acc[0.20] < acc[0.0] - 0.05


def test_build_modes_have_same_cards_different_cost():
    dev = split_tasks("dev")
    r = build_runner(ExperimentConfig())
    bp = DistillateBank.build([t.prompt for t in dev], r.strong, build_mode="per_prompt")
    bc = DistillateBank.build([t.prompt for t in dev], r.strong, build_mode="per_card")
    assert bp.build_tokens > bc.build_tokens
    assert [e.id for e in bp.entries] == [e.id for e in bc.entries]

