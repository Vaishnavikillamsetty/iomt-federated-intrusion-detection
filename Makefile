# Linux / macOS Makefile for IoMT Intrusion Detection
# On Windows (without GNU Make), use: python tasks.py <target>

PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)

.PHONY: prepare-data federated federated-quick fed-benchmark wustl-test train-comparison report test serve

prepare-data:
	$(PYTHON) -u federated_learning/fl_data.py

federated:
	$(PYTHON) -u federated_learning/run_experiments.py --secagg-ablation

federated-quick:
	$(PYTHON) -u federated_learning/run_experiments.py --quick

fed-benchmark:
	$(PYTHON) -u benchmarks/federated_efficiency.py

wustl-test:
	$(PYTHON) -u federated_learning/grouped_evaluation.py

train-comparison:
	$(PYTHON) -u federated_learning/multi_dataset.py

report:
	$(PYTHON) -u federated_learning/report.py

test:
	$(PYTHON) -m pytest tests -v

serve:
	$(PYTHON) -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
