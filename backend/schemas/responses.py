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


class DashboardResponse(BaseModel):
    """Facts and scores of all three datasets, with the same fields for each."""

    success: bool = True
    headline_epsilon: str = Field(..., description="Privacy level of the main models.")
    datasets: List[Dict[str, Any]]
    attack_vectors: List[Dict[str, Any]] = Field(
        ..., description="Detection of the attacks named in the abstract; null if a dataset does not have the attack."
    )


class SamplesResponse(BaseModel):
    """Test records of every dataset that the Prediction Lab can load."""

    success: bool = True
    samples: Dict[str, Dict[str, Dict[str, Any]]] = Field(
        ..., description="samples[dataset][kind]; kind is normal, attack or (only WUSTL) missed."
    )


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
