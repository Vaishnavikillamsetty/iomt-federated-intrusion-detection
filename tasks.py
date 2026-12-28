#!/usr/bin/env python3
"""
PURPOSE: One short command for every job of the project. Works on Windows, Linux and macOS.

Used most:
    python tasks.py serve            # start the backend
    python tasks.py test             # run ALL tests
    python tasks.py federated-quick  # one short federated training (WUSTL, epsilon 10)

Training and measuring (slow):
    python tasks.py prepare-data     # read and save the 3 datasets for federated training
    python tasks.py federated        # train and test all federated models
    python tasks.py fed-benchmark    # speed and memory of our method and other tree models

Older experiments:
    python tasks.py train-all        # soft voting models
    python tasks.py privacy-sweep    # first privacy trial
    python tasks.py benchmark        # speed of normal tree models
    python tasks.py edge-profile     # speed on 1 CPU core
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent


def _python() -> str:
    """PURPOSE: Finds the Python of the .venv folder. If there is none, uses the current Python."""
    venv_win = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_win.exists():
        return str(venv_win)
    venv_nix = PROJECT_ROOT / ".venv" / "bin" / "python"
    if venv_nix.exists():
        return str(venv_nix)
    return sys.executable


def _run(cmd: list[str], cwd: Path = PROJECT_ROOT) -> int:
    """PURPOSE: Shows the command and runs it. OUTPUT: 0 if it worked."""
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
    """PURPOSE: Runs every test file in the tests/ folder (a few minutes)."""
    return _run([_python(), "-m", "pytest", "tests", "-v"])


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
