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
    python tasks.py wustl-test       # the harder WUSTL test (whole attack bursts kept apart)
    python tasks.py train-comparison # models to compare with: all data in one place, soft voting
    python tasks.py fed-benchmark    # speed and memory of our method and other tree models
    python tasks.py report           # write results/FEDERATED_RESULTS.md from the saved results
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


def cmd_wustl_test() -> int:
    """PURPOSE: Trains only the runs that are not saved yet."""
    return _run([_python(), "-u", "federated_learning/grouped_evaluation.py"])


def cmd_report() -> int:
    return _run([_python(), "-u", "federated_learning/report.py"])


def cmd_train_comparison() -> int:
    return _run([_python(), "-u", "federated_learning/multi_dataset.py"])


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
    "wustl-test": cmd_wustl_test,
    "train-comparison": cmd_train_comparison,
    "report": cmd_report,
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
