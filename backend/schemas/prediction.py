"""
Pydantic request and response schemas for prediction endpoints (Phase 6, Step 2).
Enforces explicit model_id, explicit input_mode, bounded batch size (<= 500),
and rejects non-finite numeric values (NaN / Inf).
"""

import math
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


ModelIdLiteral = Literal[
    "centralized_baseline",
    "federated_iid",
    "federated_non_iid",
]
InputModeLiteral = Literal[
    "raw_wustl",
    "prescaled_processed",
]

MAX_BATCH_SIZE = 500
MAX_FEATURE_KEYS = 64
MAX_STRING_VALUE_LEN = 128


def _reject_non_finite_mapping(mapping: Dict[str, Any]) -> Dict[str, Any]:
    """Validates feature dictionary bounds and rejects NaN, +Inf, or -Inf values."""
    if not mapping:
        raise ValueError("Feature dictionary cannot be empty.")
    if len(mapping) > MAX_FEATURE_KEYS:
        raise ValueError(
            f"Feature dictionary has {len(mapping)} keys, exceeding maximum of {MAX_FEATURE_KEYS}."
        )
    for key, val in mapping.items():
        if len(key) > MAX_FEATURE_KEYS:
            raise ValueError(f"Feature key length exceeds maximum of {MAX_FEATURE_KEYS} characters.")
        if isinstance(val, float) and not math.isfinite(val):
            raise ValueError(f"Non-finite float value in feature '{key}': {val}")
        if isinstance(val, str):
            if len(val) > MAX_STRING_VALUE_LEN:
                raise ValueError(
                    f"String value in feature '{key}' exceeds maximum length of {MAX_STRING_VALUE_LEN}."
                )
            if val.strip().lower() in {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}:
                raise ValueError(f"Non-finite string value in feature '{key}': {val!r}")
    return mapping


class SinglePredictionRequest(BaseModel):
    """Single-record intrusion detection request."""

    model_config = ConfigDict(extra="forbid")

    model_id: ModelIdLiteral = Field(
        ...,
        description="Authoritative detector model identifier.",
        examples=["federated_iid"],
    )
    input_mode: InputModeLiteral = Field(
        ...,
        description="Explicit preprocessing mode ('raw_wustl' or 'prescaled_processed').",
        examples=["raw_wustl"],
    )
    features: Dict[str, Any] = Field(
        ...,
        description="Feature dictionary containing all 31 required WUSTL-EHMS-2020 features.",
    )

    @field_validator("features")
    @classmethod
    def validate_features(cls, value: Dict[str, Any]) -> Dict[str, Any]:
        return _reject_non_finite_mapping(value)


class BatchPredictionRequest(BaseModel):
    """Batch intrusion detection request bounded to 500 records."""

    model_config = ConfigDict(extra="forbid")

    model_id: ModelIdLiteral = Field(
        ...,
        description="Authoritative detector model identifier.",
        examples=["federated_non_iid"],
    )
    input_mode: InputModeLiteral = Field(
        ...,
        description="Explicit preprocessing mode ('raw_wustl' or 'prescaled_processed').",
        examples=["prescaled_processed"],
    )
    features: List[Dict[str, Any]] = Field(
        ...,
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        description=f"List of feature dictionaries (1 to {MAX_BATCH_SIZE} records).",
    )

    @field_validator("features")
    @classmethod
    def validate_features_list(cls, value: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        for idx, item in enumerate(value):
            try:
                _reject_non_finite_mapping(item)
            except ValueError as exc:
                raise ValueError(f"Record at index {idx}: {exc}") from exc
        return value


class SinglePredictionResponse(BaseModel):
    """Single-record prediction response."""

    success: bool = True
    model_id: ModelIdLiteral
    input_mode: InputModeLiteral
    prediction: Literal["Normal", "Attack"]
    predicted_label: Literal[0, 1]
    is_intrusion: bool
    attack_probability: float = Field(..., ge=0.0, le=1.0)
    inference_latency_ms: float = Field(..., ge=0.0)
    client_probabilities: Optional[Dict[str, float]] = None


class BatchPredictionItem(BaseModel):
    """Per-record item inside a batch prediction response."""

    prediction: Literal["Normal", "Attack"]
    predicted_label: Literal[0, 1]
    is_intrusion: bool
    attack_probability: float = Field(..., ge=0.0, le=1.0)
    client_probabilities: Optional[Dict[str, float]] = None


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""

    success: bool = True
    model_id: ModelIdLiteral
    input_mode: InputModeLiteral
    total_records: int = Field(..., ge=1, le=MAX_BATCH_SIZE)
    inference_latency_ms: float = Field(..., ge=0.0)
    latency_ms_per_sample: float = Field(..., ge=0.0)
    predictions: List[BatchPredictionItem]
