"""
PURPOSE: The shape of the other answers: errors, health, model list, results and system values.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    """Consistent error envelope returned across all API error handlers."""

    success: bool = False
    error: str
    detail: Any


class HealthResponse(BaseModel):
    """Backend and cached model health status."""

    success: bool
    status: str
    models_loaded: bool
    loaded_models: List[str]
    model_load_error: Optional[str] = None
    uptime_seconds: float = Field(..., ge=0.0)


class ModelMetadata(BaseModel):
    """Metadata describing an authoritative loaded model."""

    model_id: str
    model_type: str
    dataset_id: str = "wustl_ehms"
    task_type: str = "binary"
    num_features: int
    feature_names: Optional[List[str]] = None
    class_names: Optional[List[str]] = None
    artifact_paths: List[str]
    decision_threshold: Optional[float] = None
    client_weights: Optional[Dict[str, float]] = None


class ModelsListResponse(BaseModel):
    """Catalog of authoritative WUSTL and multi-dataset models and expected schemas."""

    success: bool = True
    models: List[ModelMetadata]
    supported_input_modes: List[str]
    feature_count: int
    feature_names: List[str]
    dataset_schemas: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    max_batch_size: int
    excluded_experimental_note: str


class MetricsOverviewResponse(BaseModel):
    """Read-only overview of archived Phase 3, 4, and 5 experimental JSON artifacts."""

    success: bool = True
    source_files: Dict[str, str]
    baseline_evaluation: Dict[str, Any]
    federated_evaluation: Dict[str, Any]
    comparative_experiments: Dict[str, Any]
    privacy_feasibility_stage1b: Dict[str, Any]
    privacy_option_c_summary: Dict[str, Any]
    scientific_disclaimers: List[str]


class EfficiencyStatEntry(BaseModel):
    """Mean, standard deviation, and per-seed measurements for a benchmark metric."""

    mean: float
    std: float
    values: Optional[List[float]] = None


class EfficiencyModelEntry(BaseModel):
    """Aggregated 5-seed benchmark entry for one tree classifier."""

    model: str
    num_seeds: int
    seeds: List[int]
    native_model_size_kb: Optional[EfficiencyStatEntry] = None
    metrics: Dict[str, EfficiencyStatEntry]


class MetricsEfficiencyResponse(BaseModel):
    """Read-only comparative tree-model efficiency and accuracy benchmark response."""

    success: bool = True
    source_file: str
    benchmark_name: str
    dataset: str
    split_protocol: Dict[str, Any]
    measurement_methodology: Dict[str, Any]
    models: List[EfficiencyModelEntry]
    honesty_observations: List[str]


class MultiDatasetMetricsResponse(BaseModel):
    """Read-only multi-dataset binary & multi-class Centralized vs Flower FL results."""

    success: bool = True
    source_file: str
    datasets: List[Dict[str, Any]]
    reports: Dict[str, Dict[str, Any]]
    honesty_notes: List[str]


class PrivacySweepResponse(BaseModel):
    """Read-only SecAgg + DP Histogram GBDT privacy-utility sweep response."""

    success: bool = True
    source_file: str
    benchmark_name: str
    dataset: str
    privacy_mechanism: Dict[str, Any]
    partitions: Dict[str, Any]
    deprecated_posthoc_comparison: Optional[Dict[str, Any]] = None
    limitations_and_gaps_ref: str
    honesty_notes: List[str]


class DashboardResponse(BaseModel):
    """Facts and scores of all three datasets, with the same fields for each."""

    success: bool = True
    headline_epsilon: str = Field(..., description="Privacy level of the main models.")
    datasets: List[Dict[str, Any]]
    attack_vectors: List[Dict[str, Any]] = Field(
        ..., description="Detection of the attacks named in the abstract; null if a dataset does not have the attack."
    )


class FederatedLightGBMMetricsResponse(BaseModel):
    """Federated LightGBM results (Flower + SecAgg+ + Differential Privacy)."""

    success: bool = True
    source_files: List[str]
    experiments: Optional[Dict[str, Any]] = Field(
        None, description="Every dataset / task / partition / epsilon run, plus detection per attack type."
    )
    grouped_split: Optional[Dict[str, Any]] = Field(
        None, description="WUSTL-EHMS-2020 scores when whole attack bursts are kept out of training."
    )
    edge_efficiency: Optional[Dict[str, Any]] = Field(
        None, description="Memory, speed and size compared with other tree models on one CPU core."
    )


class EdgeProfileResponse(BaseModel):
    """Read-only constrained edge device (1 CPU core / 512 MB budget) profile."""

    success: bool = True
    source_file: str
    benchmark_name: str
    dataset: str
    execution_environment: Dict[str, Any]
    models: List[Dict[str, Any]]


class SystemMonitoringResponse(BaseModel):
    """Host/application-machine CPU, memory, and uptime measurements via psutil."""

    success: bool = True
    measurement_scope: str
    note: str
    cpu_usage_percent: float = Field(..., ge=0.0)
    ram_usage_percent: float = Field(..., ge=0.0, le=100.0)
    ram_used_bytes: int = Field(..., ge=0)
    ram_used_mb: float = Field(..., ge=0.0)
    ram_available_bytes: int = Field(..., ge=0)
    ram_available_mb: float = Field(..., ge=0.0)
    ram_total_mb: float = Field(..., ge=0.0)
    backend_uptime_seconds: float = Field(..., ge=0.0)
