"""
Read-only Historical Metrics Service (Phase 6, Step 2).
Loads archived JSON evaluation artifacts verbatim without modifying files
and without inventing or substituting missing metrics.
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


class MetricsService:
    """Caches and serves read-only experimental evaluation artifacts."""

    def __init__(self, project_root: Optional[Path] = None):
        self.project_root = Path(project_root) if project_root else PROJECT_ROOT
        self._raw_cache: Dict[str, Dict[str, Any]] = {}
        self._efficiency_cache: Optional[Dict[str, Any]] = None
        self._datasets_cache: Optional[Dict[str, Any]] = None
        self._privacy_cache: Optional[Dict[str, Any]] = None
        self._edge_cache: Optional[Dict[str, Any]] = None
        self._load_all_read_only()

    def _load_all_read_only(self) -> None:
        """Reads all required metric JSON artifacts once in read-only mode."""
        loaded: Dict[str, Dict[str, Any]] = {}
        for key, rel_path in METRICS_FILES.items():
            full_path = self.project_root / rel_path
            if not full_path.exists():
                raise FileNotFoundError(f"Required metrics artifact not found: {full_path}")
            with open(full_path, "r", encoding="utf-8") as f:
                loaded[key] = json.load(f)
        self._raw_cache = loaded

        eff_path = self.project_root / EFFICIENCY_METRICS_FILE
        if eff_path.exists():
            with open(eff_path, "r", encoding="utf-8") as f:
                self._efficiency_cache = json.load(f)
        else:
            self._efficiency_cache = None

        self._datasets_cache = self._load_datasets_if_present()
        priv_path = self.project_root / PRIVACY_SWEEP_FILE
        if priv_path.exists():
            with open(priv_path, "r", encoding="utf-8") as f:
                self._privacy_cache = json.load(f)
        else:
            self._privacy_cache = None

        edge_path = self.project_root / EDGE_PROFILE_FILE
        if edge_path.exists():
            with open(edge_path, "r", encoding="utf-8") as f:
                self._edge_cache = json.load(f)
        else:
            self._edge_cache = None

    def _load_datasets_if_present(self) -> Optional[Dict[str, Any]]:
        overview_path = self.project_root / DATASETS_OVERVIEW_FILE
        if not overview_path.exists():
            return None
        with open(overview_path, "r", encoding="utf-8") as f:
            index_data = json.load(f)

        reports: Dict[str, Dict[str, Any]] = {}
        for entry in index_data.get("datasets", []):
            did = str(entry.get("dataset_id", ""))
            rel = str(entry.get("source_file", ""))
            if not did or not rel:
                continue
            ds_path = self.project_root / rel
            if ds_path.exists():
                with open(ds_path, "r", encoding="utf-8") as f:
                    reports[did] = json.load(f)

        return {
            "source_file": DATASETS_OVERVIEW_FILE,
            "datasets": index_data.get("datasets", []),
            "reports": reports,
            "honesty_notes": index_data.get("honesty_notes", []),
        }

    def get_datasets_metrics(self) -> Dict[str, Any]:
        """Returns multi-dataset binary & multiclass evaluation reports."""
        if self._datasets_cache is None:
            loaded = self._load_datasets_if_present()
            if loaded is None:
                raise FileNotFoundError(
                    f"Multi-dataset metrics overview not found at {DATASETS_OVERVIEW_FILE}."
                )
            self._datasets_cache = loaded
        return deepcopy(self._datasets_cache)

    def get_privacy_sweep(self) -> Dict[str, Any]:
        """Returns cached SecAgg + DP Histogram GBDT epsilon sweep metrics."""
        if self._privacy_cache is None:
            priv_path = self.project_root / PRIVACY_SWEEP_FILE
            if not priv_path.exists():
                raise FileNotFoundError(
                    f"Privacy sweep artifact not found at {PRIVACY_SWEEP_FILE}."
                )
            with open(priv_path, "r", encoding="utf-8") as f:
                self._privacy_cache = json.load(f)
        payload = deepcopy(self._privacy_cache)
        payload["source_file"] = PRIVACY_SWEEP_FILE
        return payload

    def get_edge_profile(self) -> Dict[str, Any]:
        """Returns cached constrained edge resource profile (1 CPU core / 512 MB budget)."""
        if self._edge_cache is None:
            edge_path = self.project_root / EDGE_PROFILE_FILE
            if not edge_path.exists():
                raise FileNotFoundError(
                    f"Edge resource profile artifact not found at {EDGE_PROFILE_FILE}."
                )
            with open(edge_path, "r", encoding="utf-8") as f:
                self._edge_cache = json.load(f)
        payload = deepcopy(self._edge_cache)
        payload["source_file"] = EDGE_PROFILE_FILE
        return payload

    def get_federated_lightgbm(self) -> Dict[str, Any]:
        """Returns the Flower + SecAgg+ + DP federated LightGBM results and edge benchmark."""
        out: Dict[str, Any] = {"source_files": []}
        for key, rel in (
            ("experiments", FEDLGBM_SUMMARY_FILE),
            ("grouped_split", FEDLGBM_GROUPED_FILE),
            ("edge_efficiency", FEDERATED_EFFICIENCY_FILE),
        ):
            path = self.project_root / rel
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    out[key] = json.load(f)
                out["source_files"].append(rel)
            else:
                out[key] = None
        if not out["source_files"]:
            raise FileNotFoundError(
                f"Federated LightGBM results not found at {FEDLGBM_SUMMARY_FILE} or {FEDERATED_EFFICIENCY_FILE}."
            )
        return out

    def get_efficiency(self) -> Dict[str, Any]:
        """Returns cached comparative efficiency benchmark metrics from results/model_efficiency.json."""
        if self._efficiency_cache is None:
            eff_path = self.project_root / EFFICIENCY_METRICS_FILE
            if not eff_path.exists():
                raise FileNotFoundError(
                    f"Model efficiency benchmark artifact not found at {EFFICIENCY_METRICS_FILE}."
                )
            with open(eff_path, "r", encoding="utf-8") as f:
                self._efficiency_cache = json.load(f)
        payload = deepcopy(self._efficiency_cache)
        payload["source_file"] = EFFICIENCY_METRICS_FILE
        return payload

    def get_overview(self) -> Dict[str, Any]:
        """Returns consolidated read-only metrics overview across Phases 3, 4, and 5."""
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
