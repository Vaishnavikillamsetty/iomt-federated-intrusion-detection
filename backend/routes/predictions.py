"""
PURPOSE: The addresses that check records: POST /predict (one) and POST /predict/batch (up to 500).
HOW:     1. FastAPI checks the token, the role and the shape of the JSON
         2. the coordinator runs the model
         3. the answer goes back as JSON: Normal or Attack, with the probability

VIVA: What does the website send to /predict?
      Three things: the model ID, the input mode and the feature values of one record.
VIVA: Who can use it?
      Admin and analyst. A viewer gets error 403.
"""

from fastapi import APIRouter, Depends, HTTPException, Request, status
from starlette.concurrency import run_in_threadpool
from backend.schemas.prediction import (
    BatchPredictionItem,
    BatchPredictionRequest,
    BatchPredictionResponse,
    SinglePredictionRequest,
    SinglePredictionResponse,
)
from backend.schemas.responses import ErrorResponse
from backend.services.auth import require_roles

router = APIRouter(tags=["Predictions"])


def _require_coordinator(request: Request):
    """PURPOSE: Gives the part that runs the models, or error 503 if the models are not loaded."""
    coordinator = getattr(request.app.state, "inference_coordinator", None)
    if coordinator is None:
        detail = getattr(request.app.state, "model_load_error", "Models are not loaded.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        )
    return coordinator


@router.post(
    "/predict",
    response_model=SinglePredictionResponse,
    dependencies=[Depends(require_roles("admin", "analyst"))],
    responses={
        400: {"model": ErrorResponse, "description": "Invalid feature values or schema mismatch"},
        401: {"model": ErrorResponse, "description": "Authentication required"},
        403: {"model": ErrorResponse, "description": "Admin or Analyst role required"},
        422: {"model": ErrorResponse, "description": "Request validation error"},
        503: {"model": ErrorResponse, "description": "Model service unavailable"},
    },
    summary="Run single-record IoMT intrusion prediction",
)
async def predict_single(payload: SinglePredictionRequest, request: Request):
    """Preprocesses one network+biometric flow record in threadpool and predicts intrusion probability."""
    coordinator = _require_coordinator(request)
    try:
        # The model runs in another thread, so the backend can still answer other requests.
        result = await run_in_threadpool(
            coordinator.predict_record,
            payload.features,
            payload.model_id,
            payload.input_mode,
        )
    except (ValueError, TypeError, OverflowError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return SinglePredictionResponse(
        success=True,
        model_id=result["model_id"],
        input_mode=result["input_mode"],
        dataset_id=result.get("dataset_id", "wustl_ehms"),
        task_type=result.get("task_type", "binary"),
        prediction=result["predicted_class"],
        predicted_label=result["predicted_label"],
        is_intrusion=result["is_intrusion"],
        attack_probability=result["attack_probability"],
        inference_latency_ms=result["inference_latency_ms"],
        client_probabilities=result.get("client_probabilities"),
        class_probabilities=result.get("class_probabilities"),
    )


@router.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    dependencies=[Depends(require_roles("admin", "analyst"))],
    responses={
        400: {"model": ErrorResponse, "description": "Invalid feature values or schema mismatch"},
        401: {"model": ErrorResponse, "description": "Authentication required"},
        403: {"model": ErrorResponse, "description": "Admin or Analyst role required"},
        422: {"model": ErrorResponse, "description": "Request validation error or batch > 500"},
        503: {"model": ErrorResponse, "description": "Model service unavailable"},
    },
    summary="Run bounded batch IoMT intrusion prediction (max 500 records)",
)
async def predict_batch(payload: BatchPredictionRequest, request: Request):
    """Preprocesses and scores 1..500 records using cached authoritative model in threadpool."""
    coordinator = _require_coordinator(request)
    try:
        result = await run_in_threadpool(
            coordinator.predict_batch,
            payload.features,
            payload.model_id,
            payload.input_mode,
        )
    except (ValueError, TypeError, OverflowError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    items = [
        BatchPredictionItem(
            prediction=entry["predicted_class"],
            predicted_label=entry["predicted_label"],
            is_intrusion=entry["is_intrusion"],
            attack_probability=entry["attack_probability"],
            client_probabilities=entry.get("client_probabilities"),
            class_probabilities=entry.get("class_probabilities"),
        )
        for entry in result["predictions"]
    ]

    return BatchPredictionResponse(
        success=True,
        model_id=result["model_id"],
        input_mode=result["input_mode"],
        dataset_id=result.get("dataset_id", "wustl_ehms"),
        task_type=result.get("task_type", "binary"),
        total_records=result["num_samples"],
        inference_latency_ms=result["inference_latency_ms"],
        latency_ms_per_sample=result["latency_ms_per_sample"],
        predictions=items,
    )
