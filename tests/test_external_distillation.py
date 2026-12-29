"""Regression tests for cost-dominated external distillation (Theorem 9)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import build_runner, split_tasks
from frugal.distillation import DistillateBank, VerifierBank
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


def test_latent_oracle_in_blind_short_vs_compute_coupled_judge():
    """J4: blind_short is invariant to judge compute; blind_coupled is not."""
    from frugal.accounting import TokenLedger
    from frugal.providers.simulated import SimulatedProvider

    cfg = ExperimentConfig()
    judge = SimulatedProvider(cfg.strong_profile, seed=cfg.seed)
    tasks = split_tasks("test")
    rates = {}
    for mode in ("blind_short", "blind_coupled"):
        for alpha in (0.0, 1.0):
            acc = sum(int(judge.verify(
                t.answer, t, TokenLedger(price=judge.price),
                meta={"teacher": True, "judge_mode": mode, "judge_capability": 1.0,
                      "judge_compute_alpha": alpha, "teacher_output_tokens": 24},
            )[0]) for t in tasks) / len(tasks)
            rates[(mode, alpha)] = acc
    assert abs(rates[("blind_short", 0.0)] - rates[("blind_short", 1.0)]) < 1e-9
    assert rates[("blind_coupled", 1.0)] < rates[("blind_coupled", 0.0)] - 0.4
    assert sum(int(judge.verify(
        t.answer, t, TokenLedger(price=judge.price),
        meta={"teacher": True, "judge_mode": "blind_coupled", "judge_capability": 0.0},
    )[0]) for t in tasks) == 0


def test_certificate_first_is_zero_judge_and_accounts_once():
    dev, test = split_tasks("dev"), split_tasks("test")
    r0 = build_runner(ExperimentConfig())
    bank = DistillateBank.build([t.prompt for t in dev], r0.strong, build_mode="per_card")
    cfg = ExperimentConfig(
        distillate_bank=bank, distill_n_uses=60,
        method_params={"cert_first_distill": {
            "n_samples": 4, "cert_fallback": "confidence", "confidence_fallback": False,
        }},
    )
    rows = build_runner(cfg).run("cert_first_distill", test)
    assert all(not any(e.stage == "teacher_verify" for e in x.events) for x in rows)
    assert any(x.meta["breakdown"]["by_category"].get("tool", 0) > 0 for x in rows)
    assert all(x.usage.total == x.meta["breakdown"]["strict_tokens"] for x in rows)


def test_certificate_first_prefilter_reduces_honest_judge_spend():
    sys.path.insert(0, str(ROOT / "experiments"))
    from certificate_coverage import evaluate

    base = {"tool_oracle_distill": {"n_samples": 4, "confidence_threshold": 0.75}}
    cert = {**base, "cert_first_distill": {
        "n_samples": 4, "cert_fallback": "judge",
        "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
    }}
    r = evaluate(cert)
    c, s = r["cert_first_distill"], r["direct_strong"]
    assert c["accuracy"] >= s["accuracy"] - 0.05
    assert c["cost_ratio_vs_strong"] < 0.50
    # Same honest judge without certificate prefilter costs ~0.687x (J4-b).
    assert c["cost_ratio_vs_strong"] < 0.40


def test_student_verifier_billed_at_cheap_price_and_amortised():
    dev, test = split_tasks("dev"), split_tasks("test")
    r0 = build_runner(ExperimentConfig())
    vb = VerifierBank.build([t.prompt for t in dev], r0.strong, student_reliability=0.987)
    cfg = ExperimentConfig(
        distillate_bank=DistillateBank.build([t.prompt for t in dev], r0.strong, build_mode="per_card"),
        verifier_bank=vb, distill_n_uses=60,
        method_params={"distilled_verifier_distill": {
            "n_samples": 4, "judge_compute_alpha": 0.25,
        }},
    )
    rows = build_runner(cfg).run("distilled_verifier_distill", test)
    assert all(x.usage.total == x.meta["breakdown"]["strict_tokens"] for x in rows)
    assert any(x.meta.get("used_student_verifier") for x in rows)
    assert abs(vb.amortized_usd(60) - vb.build_cost_usd / 60) < 1e-12
    # Student verdicts must never be charged at the frontier price.
    for x in rows:
        assert not any(e.stage == "teacher_verify" for e in x.events)


def test_certificate_and_student_verifier_survive_zero_prompt_compliance():
    sys.path.insert(0, str(ROOT / "experiments"))
    from compliance_falsification import evaluate

    worst = evaluate(20261225, 0.0)
    assert not worst["hybrid_distill"]["cost_feasible"]
    assert worst["cert_first_distill"]["cost_feasible"]
    assert worst["distilled_verifier_distill"]["cost_feasible"]


def test_placeholder_format_contract_is_not_a_literal_target():
    """Fourth-order construct fix: '<answer>' is a label, not a literal value."""
    from frugal.certificates import check_format

    c = check_format("Compute 2*3. End with Final Answer: <number>.", "6")
    assert c is not None and c.passed, c
    c2 = check_format("According to passage X? End with Final Answer: <answer>.", "Paris")
    assert c2 is not None and c2.passed, c2
    # Response-level 'steps' must be skipped when only the answer is known.
    c0 = check_format("List exactly 4 steps and end with Final Answer: 4.", "5")
    assert c0 is not None and c0.detail == "final_target=0", c0
    c3 = check_format("List exactly 4 steps and end with Final Answer: 4.", "4",
                      response="1\n2\n3\n4\nFinal Answer: 4")
    assert c3 is not None and c3.passed, c3
    c4 = check_format("List exactly 4 steps and end with Final Answer: 4.", "4",
                      response="Final Answer: 4")
    assert c4 is not None and not c4.passed and "steps=0" in c4.detail, c4


def test_cost_router_efficiency_and_robustness_tradeoff():
    d = json.loads((ROOT / "results" / "cost_router.json").read_text(encoding="utf-8"))
    t, o = d["test_15seed"], d["ood_15seed"]
    assert t["cost_router"]["feasible_seeds"] == 15
    assert t["cost_router"]["mean_cost_ratio"] < 0.30
    assert o["cost_router"]["feasible_seeds"] == 15
    f = json.loads((ROOT / "results" / "cost_router_falsification.json").read_text(
        encoding="utf-8"))["scenarios"]
    assert f["clean"]["cost_router"]["feasible_seeds"] == 15
    assert f["combined_worst_case"]["robust_no_consensus"]["feasible_seeds"] > \
        f["combined_worst_case"]["cost_router"]["feasible_seeds"]


def test_ood_generalisation():
    d = json.loads((ROOT / "results" / "ood_generalization.json").read_text(encoding="utf-8"))
    a = d["aggregate_15seed"]
    assert a["cert_first_distill"]["feasible_seeds"] >= 14
    assert a["cert_first_distill"]["mean_accuracy"] >= a["direct_strong"]["mean_accuracy"] + 0.10
    assert a["cert_first_distill"]["mean_cost_ratio"] < 0.8


def test_real_pricing_case_study_headroom():
    d = json.loads((ROOT / "results" / "real_pricing_case_study.json").read_text(encoding="utf-8"))
    r = d["price_ratios_vs_frontier"]["GPT-6 Luna (budget)"]["r_blend3to1"]
    assert 0.005 < r < 0.02
    assert d["theorem_11_headroom_fraction"] > 0.8
    assert d["max_judge_input_tokens"] > 500


def test_cluster_bootstrap_supports_cost_dominance():
    import json
    d = json.loads((ROOT / "results" / "bootstrap_cis.json").read_text(encoding="utf-8"))
    c = d["cluster_bootstrap"]["cert_first_distill"]
    assert c["gap_ci95"][0] > 0.0
    assert c["cost_ratio_ci95"][1] < 1.0
    assert c["p_parity_and_cost_dominance"] >= 0.95


def test_planner_necessary_condition_and_calibration_disclosure():
    from frugal.planner import PlanInput, recommend

    cheap = recommend(PlanInput(r_price=0.04))
    assert cheap["status"] == "recommended"
    assert "held_out_calibration" in cheap
    # Necessary condition r*n*t_L < t_H fails when cheap tokens alone exceed frontier.
    impossible = recommend(PlanInput(r_price=0.95, n_samples=8, t_weak_sample=160.0))
    assert impossible["status"] == "no_cost_dominant_parity"
    assert not impossible["necessary_budget_ok"]


def test_whitebox_certificate_defence_survives():
    """Existential corpus-grounded attack is defeated by layered certificate + agreement."""
    sys.path.insert(0, str(ROOT / "experiments"))
    from whitebox_endtoend import VARIANTS, build_attacker_map, build_bank, evaluate

    injected = build_attacker_map()
    assert 20 <= len(injected) <= 40
    bank = build_bank(20261225)
    weak = evaluate(20261225, bank, injected, VARIANTS["vulnerable_agree1"])
    strong = evaluate(20261225, bank, injected, VARIANTS["agree3_strict_type"])
    assert strong["accuracy"] > weak["accuracy"]
    assert strong["cost_feasible"] and strong["cost_ratio"] < 0.5


def test_eighth_ninth_order_type_repair():
    """Type predicates may filter but never clear a candidate alone."""
    from frugal.certificates import ACCEPT_PREDICATE_KINDS

    assert "type" not in ACCEPT_PREDICATE_KINDS
    d = json.loads((ROOT / "results" / "correlation_phase.json").read_text(encoding="utf-8"))
    cell = d["cohorts"]["ood_none_only"]["systematic"]["0.50"]["cost_router"]
    assert 0.75 < cell["mean_accuracy"] < 0.90
    assert cell["mean_cost_ratio"] > 1.0
    assert cell["feasible_seeds"] == 0
    g = json.loads((ROOT / "results" / "coverage_gated_defence.json").read_text(encoding="utf-8"))
    assert g["results"]["benchmark_clean"]["coverage_gated_router"]["feasible_seeds"] == 15


def test_systematic_misconception_construct():
    """Stable misconception yields one repeated wrong answer; default yields diverse ones."""
    from frugal.accounting import TokenLedger
    from frugal.eval.runner import ExperimentConfig
    from frugal.providers.simulated import SimulatedProvider
    from frugal.types import Task

    task = Task(id="sys_probe", prompt="Compute 17 + 25", answer="42",
                requires={"computation": 0.5})
    prof = ExperimentConfig().weak_profile
    stable = SimulatedProvider(prof, seed=7, sample_rho=0.0, systematic_error=1.0)
    diverse = SimulatedProvider(prof, seed=7, sample_rho=0.0, systematic_error=0.0)
    for provider, expect_single in ((stable, True), (diverse, False)):
        wrong = set()
        for i in range(24):
            r = provider.generate(task.prompt, TokenLedger(), task=task,
                                  meta={"attempt": i}, temperature=0.4)
            ans = provider._extract_answer(r.text)
            if ans != task.answer:
                wrong.add(ans)
        assert len(wrong) >= 1
        assert (len(wrong) == 1) == expect_single


def test_seventh_order_certificate_coverage_boundary():
    """Observable total predicate coverage, not exact share, separates regimes."""
    d = json.loads((ROOT / "results" / "certificate_mix_phase.json").read_text(encoding="utf-8"))
    m = d["mixes"]
    assert m["exact_only"]["cost_router"]["feasible_seeds"] == 15
    assert m["attribution_only"]["cost_router"]["feasible_seeds"] == 15
    assert m["benchmark"]["cost_router"]["feasible_seeds"] == 15
    # Fresh OOD certificate-free tasks falsify the recycled 7-task optimism.
    ood = m["ood_none_only"]
    assert ood["cost_router"]["mean_cost_ratio"] > 1.0
    assert ood["cost_router"]["feasible_seeds"] < 10
    assert ood["cert_first_distill"]["feasible_seeds"] == 0


def test_sixth_order_detectability_boundary():
    """Weak-error detectability (Zhou et al.) sets an economic boundary."""
    d = json.loads((ROOT / "results" / "detectability_stress.json").read_text(encoding="utf-8"))
    low = d["levels"]["0.00"]
    assert low["distilled_verifier_distill"]["feasible_seeds"] == 0
    assert low["hybrid_distill"]["feasible_seeds"] == 0
    assert low["cert_first_distill"]["feasible_seeds"] == 15
    assert low["cost_router"]["feasible_seeds"] == 15
    hostile = d["levels"]["0.00_hostile"]
    assert hostile["cost_router"]["feasible_seeds"] >= 8
    assert hostile["cost_router"]["mean_cost_ratio"] > 0.9
    for name in ("robust_no_consensus", "cert_first_distill",
                 "distilled_verifier_distill", "hybrid_distill"):
        assert hostile[name]["feasible_seeds"] == 0


def test_eleventh_order_soundness_budget():
    """Cheap-error budget overturns spurious feasibility verdicts."""
    d = json.loads((ROOT / "results" / "soundness_constrained_feasibility.json")
                   .read_text(encoding="utf-8"))
    assert d["seed_level"]["overturned"] >= 50
    assert d["seed_level"]["sound_feasible"] < d["seed_level"]["naive_feasible"]
    ood = d["results"]["ood_full_hostile"]
    for m in ("cert_first_distill", "distilled_verifier_distill", "hybrid_distill"):
        assert ood[m]["sound_feasible_seeds"] == 0


def test_twelfth_order_open_ended_defences():
    """Evidence-lock restores anchoring invariance; stacking defences can breach cost."""
    d = json.loads((ROOT / "results" / "open_ended_judge_defence.json")
                   .read_text(encoding="utf-8"))
    bench = d["results"]["benchmark"]["0.30"]
    raw = bench["raw"]["cert_first_distill"]
    lock = bench["evidence_lock"]["cert_first_distill"]
    assert lock["sound_feasible_seeds"] == 15 and raw["sound_feasible_seeds"] < 15
    assert lock["mean_accuracy"] >= bench["bare_answer"]["cert_first_distill"]["mean_accuracy"]
    assert bench["lock+votes2"]["cert_first_distill"]["sound_feasible_seeds"] < 15
    ood = d["results"]["ood_none"]["0.30"]
    for defence in ("raw", "bare_answer", "evidence_lock", "votes2"):
        assert ood[defence]["cert_first_distill"]["mean_cost_ratio"] > 1.0


def test_tenth_order_presentation_anchoring_defence():
    """Verbose candidates hijack a biased short judge; bare-answer stripping repairs it."""
    from frugal.accounting import TokenLedger
    from frugal.eval.runner import ExperimentConfig
    from frugal.providers.simulated import SimulatedProvider
    from frugal.types import Task

    cfg = ExperimentConfig()
    task = Task(id="anchor_probe", prompt="Compute 17 + 25", answer="42",
                requires={"computation": 0.4})
    weak = SimulatedProvider(cfg.weak_profile, seed=7, polish=1.6)
    strong = SimulatedProvider(cfg.strong_profile, seed=7)
    resp = weak.generate(task.prompt, TokenLedger(), task=task, meta={"attempt": 0})
    assert "Final Answer:" in resp.text
    bare = weak._extract_answer(resp.text)
    assert bare == "42"
    meta = {"teacher": True, "judge_mode": "blind_coupled",
            "judge_anchor_bias": 0.9, "judge_capability": 0.0,
            "judge_abstain": True}
    raw_accepts = 0
    bare_accepts = 0
    for i in range(40):
        m = {**meta, "attempt": i}
        ok, _ = strong.verify(resp.text, task, TokenLedger(), meta=m)
        raw_accepts += int(ok)
        ok_bare, _ = strong.verify(
            bare, task, TokenLedger(),
            meta={**m, "judge_bare_answer": True},
        )
        bare_accepts += int(ok_bare)
    assert raw_accepts >= 8  # surface cue breaks selective abstention
    assert bare_accepts <= 2  # presentation-normalised judge stays abstinent


def test_honest_judge_compute_returns_boundary():
    """Theorem 10: weak compute returns destroy cost dominance; more samples cannot rescue it."""
    sys.path.insert(0, str(ROOT / "experiments"))
    from judge_compute_audit import bank, evaluate, params

    b = bank()
    easy = evaluate(params("blind_coupled", alpha=0.0), b=b)["hybrid_distill"]
    hard = evaluate(params("blind_coupled", alpha=0.75), b=b)["hybrid_distill"]
    assert easy["cost_feasible"] and easy["accuracy"] >= 0.95
    assert not hard["cost_feasible"]
    ratios = [evaluate(params("blind_coupled", alpha=0.5, n_samples=n), b=b)["hybrid_distill"]
              ["cost_ratio_vs_strong"] for n in (1, 4, 10)]
    assert all(r > 1.0 for r in ratios)  # concavity vs linear judge spend


def test_deepseek_provider_attempt_isolation_and_boundary(monkeypatch):
    """Real provider: distinct attempts are distinct API calls; judge sees no gold."""
    import frugal.providers.deepseek as ds
    from frugal.accounting import TokenLedger
    from frugal.providers.deepseek import DeepSeekProvider, deepseek_profile
    from frugal.types import Task

    calls = []

    def fake_chunks(payload, **kw):
        calls.append(payload)
        yield {
            "choices": [{"delta": {"content": '{"verdict":"YES"}' if "verdict" in
                                   payload["messages"][0]["content"] else "<answer>42</answer>"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 6,
                      "prompt_cache_hit_tokens": 0,
                      "completion_tokens_details": {"reasoning_tokens": 0}},
        }

    monkeypatch.setattr(ds, "_stream_chunks", fake_chunks)
    p = DeepSeekProvider(deepseek_profile("deepseek-flash", peak=True, thinking=False),
                         thinking=False, api_key="unit-test-key", cache_by_attempt=True)
    led = TokenLedger()
    r0 = p.generate("Compute 17+25", led, meta={"attempt": 0, "temperature": 0.0})
    r1 = p.generate("Compute 17+25", led, meta={"attempt": 1, "temperature": 0.4})
    p.generate("Compute 17+25", led, meta={"attempt": 1, "temperature": 0.4})
    assert len(calls) == 2  # attempt 1 is cached, attempt 0 and 1 are distinct
    assert calls[0]["temperature"] == 0.0 and calls[1]["temperature"] == 0.4
    assert DeepSeekProvider.extract(r0.text) == "42"
    assert led.strict_tokens == 3 * 26  # once-only accounting for 3 recorded calls

    hidden = Task(id="h", prompt="hidden", answer="HIDDEN_GOLD")
    ok, _ = p.verify("<answer>42</answer>", hidden, TokenLedger(),
                     meta={"public_prompt": "Public question", "judge_bare_answer": True})
    assert ok
    judge_msg = json.dumps(calls[-1]["messages"], ensure_ascii=False)
    assert "HIDDEN_GOLD" not in judge_msg
    assert "42" in judge_msg

