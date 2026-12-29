.PHONY: all data test doctor ablation sweep multiseed oracle strong-audit audit world-stress deep-falsify router-rank router budgeted-router abundance compress formats preflight phase distill judge-audit construct-audit fair-baseline deployable judge-compute cost-stress certs lit-anchor compliance cert-attack shift latency real-calibration real-judge-probe real-smoke figures whitebox whitebox-e2e judge-whitebox planner bootstrap ood pricing real-cert-pilot cost-router cost-router-falsify detectability-stress certificate-mix correlation-phase coverage-gated-defence judge-anchoring soundness-constrained open-ended-defence deepseek-real

PYTHON ?= python
export PYTHONPATH := src

all: data doctor test ablation sweep multiseed figures

data:
	$(PYTHON) scripts/generate_benchmark.py

doctor:
	$(PYTHON) -m frugal.cli doctor

test:
	$(PYTHON) -m pytest -q tests

ablation:
	$(PYTHON) experiments/run_ablation.py --split test

tune:
	$(PYTHON) experiments/tune_exo.py

sweep:
	$(PYTHON) experiments/run_budget_sweep.py

multiseed:
	$(PYTHON) experiments/run_multiseed.py

oracle:
	$(PYTHON) experiments/oracle_ceiling.py

strong-audit:
	$(PYTHON) experiments/strong_baseline_audit.py

audit: oracle strong-audit
	$(PYTHON) experiments/adversarial_audit.py

world-stress:
	$(PYTHON) experiments/world_model_stress.py

deep-falsify:
	$(PYTHON) experiments/deep_falsification.py

router-rank:
	$(PYTHON) experiments/router_rank_diagnostics.py

router:
	$(PYTHON) experiments/train_router.py
	$(PYTHON) experiments/eval_learned_router.py

budgeted-router:
	$(PYTHON) experiments/train_budgeted_router.py

abundance:
	$(PYTHON) experiments/scaffold_abundance.py

compress:
	$(PYTHON) experiments/evidence_compression.py

formats:
	$(PYTHON) experiments/format_ablation.py

preflight:
	$(PYTHON) experiments/preflight_validation.py

phase:
	$(PYTHON) experiments/feasibility_phase.py

distill:
	$(PYTHON) experiments/external_distillation.py

judge-audit:
	$(PYTHON) experiments/judge_leakage_audit.py

construct-audit:
	$(PYTHON) experiments/distillation_construct_validity.py

fair-baseline:
	$(PYTHON) experiments/distillation_fair_baseline.py

deployable:
	$(PYTHON) experiments/deployable_ceiling.py

judge-compute:
	$(PYTHON) experiments/judge_compute_audit.py

cost-stress:
	$(PYTHON) experiments/cost_world_stress.py

certs:
	$(PYTHON) experiments/certificate_coverage.py

lit-anchor:
	$(PYTHON) experiments/literature_anchored_audit.py

compliance:
	$(PYTHON) experiments/compliance_falsification.py

cert-attack:
	$(PYTHON) experiments/adversarial_certificate_attack.py

shift:
	$(PYTHON) experiments/distribution_shift_audit.py

latency:
	$(PYTHON) experiments/latency_accounting.py

real-calibration:
	$(PYTHON) experiments/real_probe_calibration.py

judge-probe:
	$(PYTHON) experiments/real_judge_probe.py --limit 2

real-judge-probe:
	$(PYTHON) experiments/real_judge_probe_v2.py

figures:
	$(PYTHON) scripts/make_figures.py

real-smoke:
	$(PYTHON) experiments/run_real_models.py --smoke --limit 1 --methods direct_weak exo direct_strong --out results/real_smoke

whitebox:
	$(PYTHON) experiments/whitebox_certificate_attack.py

whitebox-e2e:
	$(PYTHON) experiments/whitebox_endtoend.py

judge-whitebox:
	$(PYTHON) experiments/judge_whitebox_audit.py

planner:
	$(PYTHON) experiments/planner_calibration.py

bootstrap:
	$(PYTHON) experiments/bootstrap_cis.py

ood:
	$(PYTHON) experiments/ood_generalization.py

pricing:
	$(PYTHON) experiments/real_pricing_case_study.py

real-cert-pilot:
	$(PYTHON) experiments/real_cert_first_pilot.py --limit 10

cost-router:
	$(PYTHON) experiments/cost_router.py

cost-router-falsify:
	$(PYTHON) experiments/cost_router_falsification.py

detectability-stress:
	$(PYTHON) experiments/detectability_stress.py

certificate-mix:
	$(PYTHON) experiments/certificate_mix_phase.py

correlation-phase:
	$(PYTHON) experiments/correlation_phase.py

coverage-gated-defence:
	$(PYTHON) experiments/coverage_gated_defence.py

judge-anchoring:
	$(PYTHON) experiments/judge_anchoring_attack.py

soundness-constrained:
	$(PYTHON) experiments/soundness_constrained_feasibility.py

open-ended-defence:
	$(PYTHON) experiments/open_ended_judge_defence.py

# Requires DEEPSEEK_API_KEY; responses are cached so re-runs are free.
deepseek-real:
	$(PYTHON) experiments/deepseek_real_distillation.py --stage all
