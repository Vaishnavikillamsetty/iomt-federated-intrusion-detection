"""Single and batch intrusion prediction routes (Phase 6, Step 2)."""

from fastapi import APIRouter, HTTPException, Request, status
from starlette.concurrency import run_in_threadpool
from backend.schemas.prediction import (
    BatchPredictionItem,
    BatchPredictionRequest,
    BatchPredictionResponse,
    SinglePredictionRequest,
    SinglePredictionResponse,
)
from backend.schemas.responses import ErrorResponse

router = APIRouter(tags=["Predictions"])


def _require_model_service(request: Request):
    model_service = getattr(request.app.state, "model_service", None)
    if model_service is None:
        detail = getattr(request.app.state, "model_load_error", "Models are not loaded.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        )
    return model_service


@router.post(
    "/predict",
    response_model=SinglePredictionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid feature values or schema mismatch"},
        422: {"model": ErrorResponse, "description": "Request validation error"},
        503: {"model": ErrorResponse, "description": "Model service unavailable"},
    },
    summary="Run single-record IoMT intrusion prediction",
)
async def predict_single(payload: SinglePredictionRequest, request: Request):
    """Preprocesses one network+biometric flow record in threadpool and predicts intrusion probability."""
    model_service = _require_model_service(request)
    try:
        result = await run_in_threadpool(
            model_service.predict_record,
            payload.features,
            payload.model_id,
            payload.input_mode,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return SinglePredictionResponse(
        success=True,
        model_id=result["model_id"],
        input_mode=result["input_mode"],
        prediction=result["predicted_class"],
        predicted_label=result["predicted_label"],
        is_intrusion=result["is_intrusion"],
        attack_probability=result["attack_probability"],
        inference_latency_ms=result["inference_latency_ms"],
        client_probabilities=result.get("client_probabilities"),
    )


@router.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid feature values or schema mismatch"},
        422: {"model": ErrorResponse, "description": "Request validation error or batch > 500"},
        503: {"model": ErrorResponse, "description": "Model service unavailable"},
    },
    summary="Run bounded batch IoMT intrusion prediction (max 500 records)",
)
async def predict_batch(payload: BatchPredictionRequest, request: Request):
    """Preprocesses and scores 1..500 records using cached authoritative model in threadpool."""
    model_service = _require_model_service(request)
    try:
        result = await run_in_threadpool(
            model_service.predict_batch,
            payload.features,
            payload.model_id,
            payload.input_mode,
        )
    except (ValueError, TypeError) as exc:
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
        )
        for entry in result["predictions"]
    ]

    return BatchPredictionResponse(
        success=True,
        model_id=result["model_id"],
        input_mode=result["input_mode"],
        total_records=result["num_samples"],
        inference_latency_ms=result["inference_latency_ms"],
        latency_ms_per_sample=result["latency_ms_per_sample"],
        predictions=items,
    )
