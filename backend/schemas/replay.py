"""
PURPOSE: The shape of the replay requests and answers (JSON).
WHY:     It also checks that the chosen file, the input mode and the model fit together.
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.schemas.prediction import InputModeLiteral

ReplayModelIdLiteral = Literal[
    "centralized_baseline",
    "federated_iid",
    "federated_non_iid",
    # Federated LightGBM via Flower + SecAgg+ (+DP); reads raw values -> requires a raw source.
    "wustl_ehms__fedlgbm_secagg_dp",
    "wustl_ehms__fedlgbm_secagg",
]


SourceDatasetLiteral = Literal["wustl_raw_test", "wustl_processed_test", "wustl_raw"]
ReplayStateLiteral = Literal["stopped", "running", "stopping", "completed", "error"]

EXPECTED_SOURCE_INPUT_MODE = {
    "wustl_raw_test": "raw_wustl",
    "wustl_processed_test": "prescaled_processed",
    "wustl_raw": "raw_wustl",
}


class ReplayStartRequest(BaseModel):
    """Configuration payload to start a controlled recorded-traffic replay session."""

    model_config = ConfigDict(extra="forbid")

    model_id: ReplayModelIdLiteral = Field(
        default="wustl_ehms__fedlgbm_secagg_dp",
        description="Authoritative detector model identifier.",
    )
    source_dataset: SourceDatasetLiteral = Field(
        default="wustl_raw_test",
        description=(
            "Approved WUSTL source: 'wustl_raw_test' (raw values, 3,264 held-out test rows), "
            "'wustl_processed_test' (the same rows, already scaled) or 'wustl_raw' (the full capture; "
            "80% of it was used for training, so its scores are too high)."
        ),
    )
    input_mode: InputModeLiteral = Field(
        default="raw_wustl",
        description="Must match the selected source_dataset.",
    )
    batch_size: int = Field(
        default=25,
        ge=1,
        le=100,
        description="Incremental CSV chunk size per replay step (1 to 100).",
    )
    interval_ms: int = Field(
        default=200,
        ge=0,
        le=10000,
        description="Delay in milliseconds between replay batches (0 to 10000).",
    )
    max_records: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional cap on total records to replay before completing.",
    )

    @model_validator(mode="after")
    def validate_source_mode_alignment(self) -> "ReplayStartRequest":
        expected_mode = EXPECTED_SOURCE_INPUT_MODE[self.source_dataset]
        if self.input_mode != expected_mode:
            raise ValueError(
                f"source_dataset '{self.source_dataset}' requires input_mode '{expected_mode}', "
                f"got '{self.input_mode}'."
            )
        if "fedlgbm" in self.model_id and expected_mode != "raw_wustl":
            raise ValueError(
                f"model '{self.model_id}' reads raw feature values; "
                f"use source_dataset 'wustl_raw_test' or 'wustl_raw'."
            )
        return self


class EvaluationSummary(BaseModel):
    """
    Optional ground-truth evaluation metrics computed separately from operational
    monitoring counters. Ground truth never triggers or suppresses alerts.
    """

    evaluated_records: int = 0
    true_positive: int = 0
    false_positive: int = 0
    true_negative: int = 0
    false_negative: int = 0


class SeverityBreakdown(BaseModel):
    """Cumulative operational alert severity breakdown across the replay session."""

    high: int = 0
    medium: int = 0


class ReplayStatusResponse(BaseModel):
    """Current replay lifecycle state, counters, and configuration."""

    success: bool = True
    status: ReplayStateLiteral
    is_running: bool
    termination_pending: bool = False
    status_detail: Optional[str] = None
    model_id: Optional[str] = None
    source_dataset: Optional[str] = None
    input_mode: Optional[str] = None
    batch_size: Optional[int] = None
    interval_ms: Optional[int] = None
    max_records: Optional[int] = None
    processed_count: int = 0
    normal_count: int = 0
    attack_alert_count: int = 0
    severity_breakdown: Optional[SeverityBreakdown] = None
    error_count: int = 0
    last_error: Optional[str] = None
    started_at: Optional[str] = None
    stopped_at: Optional[str] = None
    timestamp_source: str = "replay_application_clock"
    simulation_note: str
    evaluation_summary: Optional[EvaluationSummary] = None


class PredictionEventItem(BaseModel):
    """Bounded operational prediction event emitted during replay (no ground-truth labels)."""

    event_id: str
    batch_id: str
    record_index: int
    timestamp: str
    timestamp_source: str = "replay_application_clock"
    timestamp_scope: str = "batch"
    model_id: str
    prediction: Literal["Normal", "Attack"]
    predicted_label: Literal[0, 1]
    attack_probability: float = Field(..., ge=0.0, le=1.0)
    inference_latency_ms: float = Field(..., ge=0.0)
    inference_latency_scope: str = "batch_amortized_per_sample"


class ReplayEventsResponse(BaseModel):
    """Response wrapper for recent buffered prediction events."""

    success: bool = True
    total_buffered: int
    returned_count: int
    max_buffer_size: int
    timestamp_source: str = "replay_application_clock"
    timestamp_scope: str = "batch"
    inference_latency_scope: str = "batch_amortized_per_sample"
    events: List[PredictionEventItem]


class AlertItem(BaseModel):
    """Attack alert emitted exclusively when the model classifies a record as Attack."""

    alert_id: str
    event_id: str
    batch_id: str
    record_index: int
    timestamp: str
    timestamp_source: str = "replay_application_clock"
    timestamp_scope: str = "batch"
    model_id: str
    prediction: Literal["Attack"] = "Attack"
    attack_probability: float = Field(..., ge=0.0, le=1.0)
    severity: Literal["high", "medium"]
    inference_latency_ms: float = Field(..., ge=0.0)
    inference_latency_scope: str = "batch_amortized_per_sample"


class ReplayAlertsResponse(BaseModel):
    """Response wrapper for recent buffered attack alerts."""

    success: bool = True
    total_buffered: int
    returned_count: int
    max_buffer_size: int
    timestamp_source: str = "replay_application_clock"
    timestamp_scope: str = "batch"
    inference_latency_scope: str = "batch_amortized_per_sample"
    alerts: List[AlertItem]
