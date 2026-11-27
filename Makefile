.PHONY: regress regress-local regress-test

PYTHON ?= backend/.venv/Scripts/python.exe

regress:
	$(PYTHON) evals/regression/run_suite.py --tier fast --compare evals/regression/baselines/fast.json

regress-local:
	$(PYTHON) evals/regression/run_suite.py --tier fast-local

regress-test:
	$(PYTHON) -m pytest evals/tests/test_regression_compare.py -v
