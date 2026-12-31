"""
PURPOSE: Reads the saved test results (JSON files in results/) for the website.
WHY:     The backend must show the real saved numbers. It never changes or invents one.
HOW:     Every score of a main model is an average of several runs, because the privacy noise is
         random and one run can be lucky or unlucky:
         - WUSTL-EHMS-2020: the harder test of grouped_evaluation.py, 15 runs (5 folds x 3)
         - ECU-IoHT and CICIoMT2024: 3 runs (seeds 42, 43 and 44)
         A file that is missing gives a FileNotFoundError, and the route answers with 503.

VIVA: Why does WUSTL have a different test?
      Its records come in attack bursts that look almost equal. If one burst is in training and
      in the test, the score looks too good. The other two are already split by time or recording.
"""

import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DATASETS_OVERVIEW_FILE = "results/metrics/datasets_overview.json"
SUMMARY_FILE = "results/metrics/fedlgbm/summary.json"
GROUPED_FILE = "results/metrics/fedlgbm/grouped_split.json"
RUN_FILE = "results/metrics/fedlgbm/runs/{dataset}__{task}__{partition}__eps{epsilon}__seed{seed}.json"
EFFICIENCY_FILES = {
    "wustl_ehms": "results/federated_efficiency.json",
    "ecu_ioht": "results/federated_efficiency_ecu_ioht.json",
    "ciciomt2024": "results/federated_efficiency_ciciomt2024.json",
}
SAMPLES_FILE = "dataset/processed/sample_records.json"

EPSILONS = ("1", "5", "10", "inf")  # "inf" means no privacy noise
SEEDS = (42, 43, 44)  # only the main privacy level was trained with all three
SCORES = ("accuracy", "precision", "recall", "f1_score", "roc_auc", "fpr")
GROUPED_DATASET = "wustl_ehms"  # the dataset with the harder test


class MetricsService:
    """PURPOSE: Collects the saved results in the shape that the website needs."""

    def __init__(self, project_root: Optional[Path] = None):
        self.project_root = Path(project_root) if project_root else PROJECT_ROOT
        # Everything is read once at start-up, so a missing file is noticed at once.
        self._dashboard = self._build_dashboard()
        self._samples = self._read_json(SAMPLES_FILE)

    def get_dashboard(self) -> Dict[str, Any]:
        """PURPOSE: Facts and scores of all three datasets, for the Overview and Privacy pages."""
        return self._dashboard

    def get_samples(self) -> Dict[str, Any]:
        """PURPOSE: Real test records that the Prediction Lab can load."""
        return {"samples": self._samples}

    # ----- Reading files -----

    def _read_json(self, relative_path: str) -> Dict[str, Any]:
        path = self.project_root / relative_path
        if not path.exists():
            raise FileNotFoundError(f"Results not found: {relative_path}.")
        return json.loads(path.read_text(encoding="utf-8"))

    def _load_runs(self, dataset: str, task: str, partition: str, epsilon: str) -> List[Dict[str, Any]]:
        """PURPOSE: All saved runs with the same settings. Seed 42 must exist, 43 and 44 can be missing."""
        settings = {"dataset": dataset, "task": task, "partition": partition, "epsilon": epsilon}
        runs = [self._read_json(RUN_FILE.format(**settings, seed=SEEDS[0]))]
        for seed in SEEDS[1:]:
            path = RUN_FILE.format(**settings, seed=seed)
            if (self.project_root / path).exists():
                runs.append(self._read_json(path))
        return runs

    # ----- Building the answer -----

    def _build_dashboard(self) -> Dict[str, Any]:
        summary = self._read_json(SUMMARY_FILE)
        epsilon = str(summary["headline_epsilon"])
        grouped = self._read_json(GROUPED_FILE)["summary"]
        datasets = [
            self._dataset(entry, epsilon, grouped) for entry in self._read_json(DATASETS_OVERVIEW_FILE)["datasets"]
        ]
        return {
            "headline_epsilon": epsilon,
            "datasets": datasets,
            "attack_vectors": _attack_vectors(summary["abstract_attack_vectors_at_headline_epsilon"], datasets),
        }

    def _dataset(self, entry: Dict[str, Any], epsilon: str, grouped: Dict[str, Any]) -> Dict[str, Any]:
        """
        PURPOSE: Facts and scores of one dataset. Every dataset gets exactly the same fields.
        INPUT:   entry   - its part of datasets_overview.json
                 epsilon - the privacy level of our main model
                 grouped - the averages of the harder WUSTL test
        """
        dataset = entry["dataset_id"]
        report = self._read_json(entry["source_file"])
        if dataset == GROUPED_DATASET:
            binary = grouped["binary"]
            detector = _pick_scores(binary["iid"][epsilon])
            per_attack = binary["iid"][epsilon]["per_attack"]
            centralized = binary["all_records"]["centralized"]["f1_score"]
            train_records = round(entry["num_total_samples"] * 4 / 5)  # 4 of the 5 folds
            test_records = entry["num_total_samples"]  # every record is tested once
            privacy = {
                partition: [
                    {
                        "epsilon": eps,
                        "attack_f1": binary[partition][eps]["f1_score"],
                        "macro_f1": grouped["multiclass"][partition][eps]["macro_f1"],
                    }
                    for eps in EPSILONS
                ]
                for partition in ("iid", "non_iid")
            }
        else:
            runs = self._load_runs(dataset, "binary", "iid", epsilon)
            detector = _pick_scores(_average_runs(runs))
            per_attack = _average_attacks(runs)
            centralized = report["binary"]["comparison"]["Centralized_Baseline"]["f1_score"]
            train_records = sum(runs[0]["meta"]["client_partition_sizes"])
            test_records = entry["split_protocol"]["test_samples"]
            privacy = {
                partition: [self._privacy_point(dataset, partition, eps) for eps in EPSILONS]
                for partition in ("iid", "non_iid")
            }

        attack_f1 = {point["epsilon"]: point["attack_f1"] for point in privacy["iid"]}
        return {
            "dataset_id": dataset,
            "display_name": entry["display_name"],
            "num_features": entry["num_features"],
            "total_records": entry["num_total_samples"],
            "train_records": train_records,
            "test_records": test_records,
            "detector": detector,
            "per_attack": [
                {"name": name, "test_records": result["support"], "detection_rate": result["detection_rate"]}
                for name, result in per_attack.items()
            ],
            "attack_f1_by_method": {
                "centralized": centralized,
                "federated": attack_f1["inf"],
                "federated_private": attack_f1[epsilon],
            },
            "privacy": privacy,
            "edge": self._edge(dataset),
        }

    def _privacy_point(self, dataset: str, partition: str, epsilon: str) -> Dict[str, Any]:
        """PURPOSE: The scores at one privacy level: Normal/Attack, and naming the attack type."""
        return {
            "epsilon": epsilon,
            "attack_f1": mean(r["metrics"]["f1_score"] for r in self._load_runs(dataset, "binary", partition, epsilon)),
            "macro_f1": mean(
                r["metrics"]["macro_f1"] for r in self._load_runs(dataset, "multiclass", partition, epsilon)
            ),
        }

    def _edge(self, dataset: str) -> List[Dict[str, Any]]:
        """
        PURPOSE: Size and speed of our model and of other tree models.
        WHY no score here: this test trains every model again, so its F1 score is a different
                 number than the main result. Its purpose is size and speed.
        """
        return [
            {
                "method": method,
                "model_size_kb": result["global_model_size_kb"],
                "latency_ms": result["latency_1_record_p50_ms"],
            }
            for method, result in self._read_json(EFFICIENCY_FILES[dataset])["methods"].items()
        ]


# ----- Averages of several runs -----


def _average_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """PURPOSE: The average scores of runs with different seeds, with the lowest and highest F1."""
    metrics = [run["metrics"] for run in runs]
    f1_scores = [m["f1_score"] for m in metrics]
    return {
        **{name: mean(m[name] for m in metrics) for name in SCORES},
        "confusion_matrix": {
            name: round(mean(m["confusion_matrix"][name] for m in metrics)) for name in metrics[0]["confusion_matrix"]
        },
        "runs": len(runs),
        "lowest": min(f1_scores),
        "highest": max(f1_scores),
    }


def _average_attacks(runs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """PURPOSE: The average share that was found, for every attack type."""
    return {
        name: {
            "support": result["support"],
            "detection_rate": mean(run["per_attack"][name]["value"] for run in runs),
        }
        for name, result in runs[0]["per_attack"].items()
        if result["metric"] == "detection_rate"
    }


def _pick_scores(average: Dict[str, Any]) -> Dict[str, Any]:
    """PURPOSE: Keeps only the fields that the website shows."""
    return {name: average[name] for name in (*SCORES, "confusion_matrix", "runs", "lowest", "highest")}


def _attack_vectors(from_summary: Dict[str, Any], datasets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    PURPOSE: How many DDoS, Data Injection and MitM records are found in each dataset.
    HOW:     summary.json tells which labels belong to each attack. The rates are the averages of
             the same runs as everywhere else. None means the dataset does not have this attack.
    """
    rows = {dataset["dataset_id"]: {a["name"]: a for a in dataset["per_attack"]} for dataset in datasets}
    table = []
    for attack, by_dataset in from_summary.items():
        results: Dict[str, Any] = {}
        for dataset, info in by_dataset.items():
            found = [rows[dataset][label] for label in info["labels"]] if isinstance(info, dict) else []
            total = sum(row["test_records"] for row in found)
            results[dataset] = (
                {
                    "test_records": total,
                    "detection_rate": sum(row["test_records"] * row["detection_rate"] for row in found) / total,
                }
                if total
                else None
            )
        table.append({"attack": attack, "results": results})
    return table
