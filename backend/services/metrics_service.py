"""
PURPOSE: Reads the saved test results (JSON files in results/) for the website.
WHY:     The backend must show the real saved numbers. It never changes or invents one.
HOW:     The files are read once at start-up and kept in memory.
         A file that is missing gives a FileNotFoundError, and the route answers with 503.
"""

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

METRICS_FILES: Dict[str, str] = {
    "baseline_evaluation": "results/metrics/baseline_evaluation.json",
    "federated_evaluation": "results/metrics/federated_evaluation.json",
    "comparative_experiments": "results/metrics/comparative_experiments.json",
    "stage1b_feasibility": "results/metrics/stage1b_feasibility_results.json",
    "privacy_utility_tradeoff": "results/metrics/privacy_utility_tradeoff.json",
}
EFFICIENCY_METRICS_FILE = "results/model_efficiency.json"
DATASETS_OVERVIEW_FILE = "results/metrics/datasets_overview.json"
PRIVACY_SWEEP_FILE = "results/metrics/privacy_sweep.json"
EDGE_PROFILE_FILE = "results/edge_profile.json"
FEDLGBM_SUMMARY_FILE = "results/metrics/fedlgbm/summary.json"
FEDLGBM_GROUPED_FILE = "results/metrics/fedlgbm/grouped_split.json"
FEDERATED_EFFICIENCY_FILE = "results/federated_efficiency.json"
EFFICIENCY_FILE_PER_DATASET = {
    "wustl_ehms": FEDERATED_EFFICIENCY_FILE,
    "ecu_ioht": "results/federated_efficiency_ecu_ioht.json",
    "ciciomt2024": "results/federated_efficiency_ciciomt2024.json",
}
FEDLGBM_RUN_FILE = "results/metrics/fedlgbm/runs/{dataset}__{task}__{partition}__eps{epsilon}__seed42.json"
EPSILONS = ("1", "5", "10", "inf")  # "inf" means no privacy noise


class MetricsService:
    """PURPOSE: Keeps the saved results in memory and gives out copies of them."""

    def __init__(self, project_root: Optional[Path] = None):
        self.project_root = Path(project_root) if project_root else PROJECT_ROOT
        self._cache: Dict[str, Any] = {}

        # The files of the first project phases are needed for the overview page.
        self._raw_cache: Dict[str, Dict[str, Any]] = {}
        for name, relative_path in METRICS_FILES.items():
            content = self._read_json(relative_path)
            if content is None:
                raise FileNotFoundError(f"Required metrics artifact not found: {self.project_root / relative_path}")
            self._raw_cache[name] = content

        # These files are optional. Reading them now makes the first request faster.
        for relative_path in (EFFICIENCY_METRICS_FILE, DATASETS_OVERVIEW_FILE, PRIVACY_SWEEP_FILE, EDGE_PROFILE_FILE):
            self._read_cached(relative_path)

    def _read_json(self, relative_path: str) -> Optional[Dict[str, Any]]:
        """PURPOSE: Reads one JSON file. OUTPUT: its content, or None if the file is missing."""
        path = self.project_root / relative_path
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def _read_cached(self, relative_path: str) -> Optional[Dict[str, Any]]:
        """PURPOSE: Reads a file only the first time. Later calls use the copy in memory."""
        if self._cache.get(relative_path) is None:
            self._cache[relative_path] = self._read_json(relative_path)
        return self._cache[relative_path]

    def _get_saved_file(self, relative_path: str, name: str) -> Dict[str, Any]:
        """PURPOSE: Gives a copy of one result file, plus the file name as the source."""
        content = self._read_cached(relative_path)
        if content is None:
            raise FileNotFoundError(f"{name} not found at {relative_path}.")
        return {**deepcopy(content), "source_file": relative_path}

    def get_efficiency(self) -> Dict[str, Any]:
        """PURPOSE: Speed and memory of LightGBM compared with other tree models."""
        return self._get_saved_file(EFFICIENCY_METRICS_FILE, "Model efficiency benchmark artifact")

    def get_privacy_sweep(self) -> Dict[str, Any]:
        """PURPOSE: Scores of the first privacy experiment, for different epsilon values."""
        return self._get_saved_file(PRIVACY_SWEEP_FILE, "Privacy sweep artifact")

    def get_edge_profile(self) -> Dict[str, Any]:
        """PURPOSE: Speed and memory on a small computer (1 CPU core, 512 MB)."""
        return self._get_saved_file(EDGE_PROFILE_FILE, "Edge resource profile artifact")

    def get_datasets_metrics(self) -> Dict[str, Any]:
        """PURPOSE: Scores of the older models on all three datasets."""
        overview = self._read_cached(DATASETS_OVERVIEW_FILE)
        if overview is None:
            raise FileNotFoundError(f"Multi-dataset metrics overview not found at {DATASETS_OVERVIEW_FILE}.")
        reports = {}
        for entry in overview.get("datasets", []):
            report = self._read_cached(entry["source_file"])
            if report is not None:
                reports[entry["dataset_id"]] = report
        return deepcopy(
            {
                "source_file": DATASETS_OVERVIEW_FILE,
                "datasets": overview.get("datasets", []),
                "reports": reports,
                "honesty_notes": overview.get("honesty_notes", []),
            }
        )

    def get_federated_lightgbm(self) -> Dict[str, Any]:
        """PURPOSE: Scores of our main models (Flower, SecAgg+, privacy noise) and their speed test."""
        files = {
            "experiments": FEDLGBM_SUMMARY_FILE,
            "grouped_split": FEDLGBM_GROUPED_FILE,
            "edge_efficiency": FEDERATED_EFFICIENCY_FILE,
        }
        # Read fresh every time, so new training results appear without a restart.
        results: Dict[str, Any] = {name: self._read_json(relative_path) for name, relative_path in files.items()}
        results["source_files"] = [files[name] for name in files if results[name] is not None]
        if not results["source_files"]:
            raise FileNotFoundError(
                f"Federated LightGBM results not found at {FEDLGBM_SUMMARY_FILE} or {FEDERATED_EFFICIENCY_FILE}."
            )
        return results

    # ----- The overview page: the same facts and scores for all three datasets -----

    def get_dashboard(self) -> Dict[str, Any]:
        """
        PURPOSE: Everything the overview page needs, in one answer.
        WHY:     Every dataset gets exactly the same fields, so the page can treat them equally.
        HOW:     Facts come from datasets_overview.json, scores from the saved training runs.
        """
        summary = self._read_json(FEDLGBM_SUMMARY_FILE)
        overview = self._read_cached(DATASETS_OVERVIEW_FILE)
        if summary is None or overview is None:
            raise FileNotFoundError(f"Results not found: {FEDLGBM_SUMMARY_FILE} or {DATASETS_OVERVIEW_FILE}.")
        epsilon = str(summary["headline_epsilon"])
        attack_vectors = summary["abstract_attack_vectors_at_headline_epsilon"]
        return {
            "headline_epsilon": epsilon,
            "datasets": [self._dashboard_dataset(entry, epsilon) for entry in overview["datasets"]],
            "attack_vectors": [
                {
                    "attack": attack,
                    # A dataset without this attack has a text instead of numbers. The website gets null.
                    "results": {
                        dataset: {key: result[key] for key in ("test_records", "detection_rate")}
                        if isinstance(result, dict)
                        else None
                        for dataset, result in results.items()
                    },
                }
                for attack, results in attack_vectors.items()
            ],
        }

    def _load_run(self, dataset: str, task: str, partition: str, epsilon: str) -> Dict[str, Any]:
        """PURPOSE: The saved result of one training run."""
        path = FEDLGBM_RUN_FILE.format(dataset=dataset, task=task, partition=partition, epsilon=epsilon)
        run = self._read_json(path)
        if run is None:
            raise FileNotFoundError(f"Training result not found at {path}.")
        return run

    def _dashboard_dataset(self, entry: Dict[str, Any], epsilon: str) -> Dict[str, Any]:
        """
        PURPOSE: Facts and scores of one dataset.
        INPUT:   entry   - its part of datasets_overview.json
                 epsilon - the privacy level of our main model
        """
        dataset = entry["dataset_id"]
        report = self._read_cached(entry["source_file"])
        if report is None:
            raise FileNotFoundError(f"Dataset report not found at {entry['source_file']}.")
        main_run = self._load_run(dataset, "binary", "iid", epsilon)
        no_noise_run = self._load_run(dataset, "binary", "iid", "inf")
        attack_records = sum(
            count for family, count in report["class_mapping"]["unified_family_counts"].items() if family != "Normal"
        )
        privacy = {
            partition: [self._privacy_point(dataset, partition, eps) for eps in EPSILONS]
            for partition in ("iid", "non_iid")
        }
        return {
            "dataset_id": dataset,
            "display_name": entry["display_name"],
            "num_features": entry["num_features"],
            "total_records": entry["num_total_samples"],
            "attack_records": attack_records,
            "train_records": sum(main_run["meta"]["client_partition_sizes"]),
            "test_records": entry["split_protocol"]["test_samples"],
            "detector": {
                **{
                    name: main_run["metrics"][name]
                    for name in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "fpr", "confusion_matrix")
                },
                "model_file_kb": main_run["model_file_kb"],
            },
            "per_attack": [
                {"name": name, "test_records": result["support"], "detection_rate": result["value"]}
                for name, result in main_run["per_attack"].items()
                if result["metric"] == "detection_rate"
            ],
            "attack_f1_by_method": {
                "centralized": report["binary"]["comparison"]["Centralized_Baseline"]["f1_score"],
                "federated": no_noise_run["metrics"]["f1_score"],
                "federated_private": main_run["metrics"]["f1_score"],
            },
            "privacy": privacy,
            "edge": self._dashboard_edge(dataset),
        }

    def _privacy_point(self, dataset: str, partition: str, epsilon: str) -> Dict[str, Any]:
        """PURPOSE: The scores at one privacy level: Normal/Attack, and naming the attack type."""
        return {
            "epsilon": epsilon,
            "attack_f1": self._load_run(dataset, "binary", partition, epsilon)["metrics"]["f1_score"],
            "macro_f1": self._load_run(dataset, "multiclass", partition, epsilon)["metrics"]["macro_f1"],
        }

    def _dashboard_edge(self, dataset: str) -> List[Dict[str, Any]]:
        """PURPOSE: Size and speed of our model and other tree models. Empty if it was not measured."""
        measured = self._read_json(EFFICIENCY_FILE_PER_DATASET[dataset])
        if measured is None:
            return []
        return [
            {
                "method": method,
                "model_size_kb": result["global_model_size_kb"],
                "latency_ms": result["latency_1_record_p50_ms"],
                "attack_f1": result["attack_f1"],
            }
            for method, result in measured["methods"].items()
        ]

    def get_overview(self) -> Dict[str, Any]:
        """PURPOSE: Results of the first three experiments: normal model, soft voting, privacy trials."""
        baseline = self._raw_cache["baseline_evaluation"]
        federated = self._raw_cache["federated_evaluation"]
        comparative = self._raw_cache["comparative_experiments"]
        stage1b = self._raw_cache["stage1b_feasibility"]
        option_c = self._raw_cache["privacy_utility_tradeoff"]

        disclaimers: List[str] = []
        if "scientific_disclaimer" in stage1b:
            disclaimers.append(str(stage1b["scientific_disclaimer"]))
        if "scientific_disclaimer" in option_c:
            disclaimers.append(str(option_c["scientific_disclaimer"]))

        stage1b_summary = {
            "stage": stage1b.get("stage"),
            "status": stage1b.get("status"),
            "experiment_scope": deepcopy(stage1b.get("experiment_scope")),
            "statistical_parameters": deepcopy(stage1b.get("statistical_parameters")),
            "reproducibility_checks": deepcopy(stage1b.get("reproducibility_checks")),
            "source_client_metrics_reference": deepcopy(
                stage1b.get("source_client_metrics_reference")
            ),
            "statistical_summary": deepcopy(stage1b.get("statistical_summary")),
            "scientific_disclaimer": stage1b.get("scientific_disclaimer"),
        }

        option_c_summary = {
            "phase": option_c.get("phase"),
            "status": option_c.get("status"),
            "authorized_tiers": deepcopy(option_c.get("authorized_tiers")),
            "tier3_sweep_executed": option_c.get("tier3_sweep_executed"),
            "test_set_identifier": option_c.get("test_set_identifier"),
            "preprocessing_mode": option_c.get("preprocessing_mode"),
            "classification_threshold": option_c.get("classification_threshold"),
            "clipping_threshold": option_c.get("clipping_threshold"),
            "discontinuation_rationale": option_c.get("discontinuation_rationale"),
            "scientific_disclaimer": option_c.get("scientific_disclaimer"),
            "phase4_reproduction_max_abs_diffs": deepcopy(
                option_c.get("phase4_reproduction_checks")
            ),
            "ensemble_records": deepcopy(option_c.get("ensemble_records")),
            "client_records": deepcopy(option_c.get("client_records")),
        }

        return {
            "source_files": dict(METRICS_FILES),
            "baseline_evaluation": deepcopy(baseline),
            "federated_evaluation": deepcopy(federated),
            "comparative_experiments": deepcopy(comparative),
            "privacy_feasibility_stage1b": stage1b_summary,
            "privacy_option_c_summary": option_c_summary,
            "scientific_disclaimers": disclaimers,
        }
