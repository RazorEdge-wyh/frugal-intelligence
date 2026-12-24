.PHONY: all data test doctor ablation sweep multiseed oracle strong-audit audit world-stress real-smoke figures

PYTHON ?= python
export PYTHONPATH := src:$(PYTHONPATH)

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

figures:
	$(PYTHON) scripts/make_figures.py

real-smoke:
	$(PYTHON) experiments/run_real_models.py --smoke --limit 1 --methods direct_weak exo direct_strong --out results/real_smoke
