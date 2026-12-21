#!/usr/bin/env python3
"""
Cross-platform Task Runner for IoMT Intrusion Detection (Windows / Linux / macOS).

Usage:
    python tasks.py prepare-data     # cache the 3 datasets for federated training
    python tasks.py federated        # Flower + SecAgg+ + DP federated LightGBM, full grid
    python tasks.py federated-quick  # one short federated run (WUSTL, binary, eps=10)
    python tasks.py fed-benchmark    # edge efficiency: federated LightGBM vs other tree models
    python tasks.py benchmark
    python tasks.py train-all
    python tasks.py privacy-sweep
    python tasks.py edge-profile
    python tasks.py test
    python tasks.py serve
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent


def _python() -> str:
    venv_win = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_win.exists():
        return str(venv_win)
    venv_nix = PROJECT_ROOT / ".venv" / "bin" / "python"
    if venv_nix.exists():
        return str(venv_nix)
    return sys.executable


def _run(cmd: list[str], cwd: Path = PROJECT_ROOT) -> int:
    print(f"[tasks] $ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd))
    return int(proc.returncode)


def cmd_prepare_data() -> int:
    return _run([_python(), "-u", "federated_learning/fl_data.py"])


def cmd_federated() -> int:
    return _run([_python(), "-u", "federated_learning/run_experiments.py", "--secagg-ablation"])


def cmd_federated_quick() -> int:
    return _run([_python(), "-u", "federated_learning/run_experiments.py", "--quick"])


def cmd_fed_benchmark() -> int:
    return _run([_python(), "-u", "benchmarks/federated_efficiency.py"])


def cmd_benchmark() -> int:
    return _run([_python(), "-u", "benchmarks/model_efficiency.py"])


def cmd_train_all() -> int:
    return _run([_python(), "-u", "federated_learning/multi_dataset.py"])


def cmd_privacy_sweep() -> int:
    return _run([_python(), "-u", "federated_learning/privacy_sweep.py"])


def cmd_edge_profile() -> int:
    return _run([_python(), "-u", "benchmarks/edge_profile.py"])


def cmd_test() -> int:
    py = _python()
    rc = _run(
        [
            py,
            "-m",
            "pytest",
            "tests/test_dataset_loaders.py",
            "tests/test_fedlgbm.py",
            "tests/test_secagg_dp_privacy.py",
            "tests/test_api_contracts.py",
            "-v",
        ]
    )
    if rc != 0:
        return rc
    return _run([py, "tests/test_security_hardening.py"])


def cmd_serve() -> int:
    return _run(
        [
            _python(),
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ]
    )


COMMANDS = {
    "prepare-data": cmd_prepare_data,
    "federated": cmd_federated,
    "federated-quick": cmd_federated_quick,
    "fed-benchmark": cmd_fed_benchmark,
    "benchmark": cmd_benchmark,
    "train-all": cmd_train_all,
    "privacy-sweep": cmd_privacy_sweep,
    "edge-profile": cmd_edge_profile,
    "test": cmd_test,
    "serve": cmd_serve,
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Cross-platform task runner for IoMT Intrusion Detection."
    )
    parser.add_argument(
        "task",
        choices=sorted(COMMANDS.keys()),
        help="Target task to execute.",
    )
    args = parser.parse_args()
    return COMMANDS[args.task]()


if __name__ == "__main__":
    raise SystemExit(main())
