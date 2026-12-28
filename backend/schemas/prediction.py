"""
PURPOSE: The shape of the requests and answers of /predict and /predict/batch (JSON).
WHY:     FastAPI refuses a request with an unknown model, too many records or a wrong type
         before our code runs.

VIVA: What is a schema?
      A list of the fields a JSON must have, and the type of each field.
"""

import math
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


ModelIdLiteral = Literal[
    # The three original WUSTL models
    "centralized_baseline",
    "federated_iid",
    "federated_non_iid",
    # Normal / Attack models with the dataset name
    "wustl_ehms__centralized_baseline",
    "wustl_ehms__federated_iid",
    "wustl_ehms__federated_non_iid",
    "ecu_ioht__centralized_baseline",
    "ecu_ioht__federated_iid",
    "ecu_ioht__federated_non_iid",
    "ciciomt2024__centralized_baseline",
    "ciciomt2024__federated_iid",
    "ciciomt2024__federated_non_iid",
    # Attack type models with the dataset name
    "wustl_ehms__multiclass__centralized_baseline",
    "wustl_ehms__multiclass__federated_iid",
    "wustl_ehms__multiclass__federated_non_iid",
    "ecu_ioht__multiclass__centralized_baseline",
    "ecu_ioht__multiclass__federated_iid",
    "ecu_ioht__multiclass__federated_non_iid",
    "ciciomt2024__multiclass__centralized_baseline",
    "ciciomt2024__multiclass__federated_iid",
    "ciciomt2024__multiclass__federated_non_iid",
    # Federated LightGBM via Flower + SecAgg+ (+ Differential Privacy)
    "wustl_ehms__fedlgbm_secagg_dp",
    "wustl_ehms__fedlgbm_secagg",
    "ecu_ioht__fedlgbm_secagg_dp",
    "ecu_ioht__fedlgbm_secagg",
    "ciciomt2024__fedlgbm_secagg_dp",
    "ciciomt2024__fedlgbm_secagg",
    "wustl_ehms__multiclass__fedlgbm_secagg_dp",
    "wustl_ehms__multiclass__fedlgbm_secagg",
    "ecu_ioht__multiclass__fedlgbm_secagg_dp",
    "ecu_ioht__multiclass__fedlgbm_secagg",
    "ciciomt2024__multiclass__fedlgbm_secagg_dp",
    "ciciomt2024__multiclass__fedlgbm_secagg",
]
LegacyWustlModelIdLiteral = Literal[
    "centralized_baseline",
    "federated_iid",
    "federated_non_iid",
]
InputModeLiteral = Literal[
    "raw_wustl",
    "raw_dataset",
    "prescaled_processed",
]

MAX_BATCH_SIZE = 500
MAX_FEATURE_KEYS = 64
MAX_STRING_VALUE_LEN = 128
ATTACK_PROBABILITY_NOTE = (
    "Binary models: the label is Attack when this is 0.5 or more. Multiclass models: this is 1 minus the "
    "Normal probability, while the label is the single most likely class. The two can therefore disagree "
    "near 0.5 (for example Normal 0.45, Spoofing 0.30, Data Alteration 0.25 gives label Normal and 0.55 here)."
)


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
            if val.strip().lower() in {
                "nan",
                "+nan",
                "-nan",
                "inf",
                "+inf",
                "-inf",
                "infinity",
                "+infinity",
                "-infinity",
            }:
                raise ValueError(f"Non-finite string value in feature '{key}': {val!r}")
    return mapping


class SinglePredictionRequest(BaseModel):
    """Single-record intrusion detection request."""

    model_config = ConfigDict(extra="forbid")

    model_id: ModelIdLiteral = Field(
        ...,
        description="Detector model identifier (legacy WUSTL ID or dataset-prefixed ID).",
        examples=["wustl_ehms__fedlgbm_secagg_dp"],
    )
    input_mode: InputModeLiteral = Field(
        ...,
        description="Explicit preprocessing mode ('raw_wustl', 'raw_dataset', or 'prescaled_processed').",
        examples=["raw_wustl"],
    )
    features: Dict[str, Any] = Field(
        ...,
        description="Feature dictionary matching the target dataset's exact schema.",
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
        description="Detector model identifier (legacy WUSTL ID or dataset-prefixed ID).",
        examples=["wustl_ehms__fedlgbm_secagg_dp"],
    )
    input_mode: InputModeLiteral = Field(
        ...,
        description="Explicit preprocessing mode ('raw_wustl', 'raw_dataset', or 'prescaled_processed').",
        examples=["raw_wustl"],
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
    dataset_id: str = "wustl_ehms"
    task_type: Literal["binary", "multiclass"] = "binary"
    prediction: str
    predicted_label: int = Field(..., ge=0)
    is_intrusion: bool
    attack_probability: float = Field(..., ge=0.0, le=1.0, description=ATTACK_PROBABILITY_NOTE)
    inference_latency_ms: float = Field(..., ge=0.0)
    client_probabilities: Optional[Dict[str, float]] = None
    class_probabilities: Optional[Dict[str, float]] = None


class BatchPredictionItem(BaseModel):
    """Per-record item inside a batch prediction response."""

    prediction: str
    predicted_label: int = Field(..., ge=0)
    is_intrusion: bool
    attack_probability: float = Field(..., ge=0.0, le=1.0, description=ATTACK_PROBABILITY_NOTE)
    client_probabilities: Optional[Dict[str, float]] = None
    class_probabilities: Optional[Dict[str, float]] = None


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""

    success: bool = True
    model_id: ModelIdLiteral
    input_mode: InputModeLiteral
    dataset_id: str = "wustl_ehms"
    task_type: Literal["binary", "multiclass"] = "binary"
    total_records: int = Field(..., ge=1, le=MAX_BATCH_SIZE)
    inference_latency_ms: float = Field(..., ge=0.0)
    latency_ms_per_sample: float = Field(..., ge=0.0)
    predictions: List[BatchPredictionItem]
