# Linux / macOS Makefile for IoMT Intrusion Detection
# On Windows (without GNU Make), use: python tasks.py <target>

PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)

.PHONY: prepare-data federated federated-quick fed-benchmark benchmark train-all privacy-sweep edge-profile test serve

prepare-data:
	$(PYTHON) -u federated_learning/fl_data.py

federated:
	$(PYTHON) -u federated_learning/run_experiments.py --secagg-ablation

federated-quick:
	$(PYTHON) -u federated_learning/run_experiments.py --quick

fed-benchmark:
	$(PYTHON) -u benchmarks/federated_efficiency.py

benchmark:
	$(PYTHON) -u benchmarks/model_efficiency.py

train-all:
	$(PYTHON) -u federated_learning/multi_dataset.py

privacy-sweep:
	$(PYTHON) -u federated_learning/privacy_sweep.py

edge-profile:
	$(PYTHON) -u benchmarks/edge_profile.py

test:
	$(PYTHON) -m pytest tests/test_dataset_loaders.py tests/test_fedlgbm.py tests/test_secagg_dp_privacy.py tests/test_api_contracts.py -v
	$(PYTHON) tests/test_security_hardening.py

serve:
	$(PYTHON) -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
