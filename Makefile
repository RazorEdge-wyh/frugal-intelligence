.PHONY: all data test doctor ablation sweep multiseed oracle strong-audit audit world-stress deep-falsify router-rank router budgeted-router abundance compress formats preflight phase distill judge-audit construct-audit fair-baseline deployable real-smoke figures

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

judge-probe:
	$(PYTHON) experiments/real_judge_probe.py --limit 2

figures:
	$(PYTHON) scripts/make_figures.py

real-smoke:
	$(PYTHON) experiments/run_real_models.py --smoke --limit 1 --methods direct_weak exo direct_strong --out results/real_smoke
