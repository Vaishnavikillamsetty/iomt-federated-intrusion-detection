"""Historical and benchmark metrics routes."""

from fastapi import APIRouter, Depends, HTTPException, Request, status
from starlette.concurrency import run_in_threadpool
from backend.schemas.responses import (
    EdgeProfileResponse,
    ErrorResponse,
    FederatedLightGBMMetricsResponse,
    MetricsEfficiencyResponse,
    MetricsOverviewResponse,
    MultiDatasetMetricsResponse,
    PrivacySweepResponse,
)
from backend.services.auth import require_roles

router = APIRouter(tags=["Metrics"])


@router.get(
    "/metrics/overview",
    response_model=MetricsOverviewResponse,
    dependencies=[Depends(require_roles("admin", "analyst", "viewer"))],
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required"},
        403: {"model": ErrorResponse, "description": "Insufficient role permissions"},
        503: {"model": ErrorResponse, "description": "Metrics artifacts unavailable"},
    },
    summary="Read-only historical Phase 3, 4, and 5 experimental metrics overview",
)
async def get_metrics_overview(request: Request):
    """Returns consolidated read-only experimental metrics from archived JSON files."""
    metrics_service = getattr(request.app.state, "metrics_service", None)
    if metrics_service is None:
        detail = getattr(request.app.state, "metrics_load_error", "Metrics service unavailable.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        )

    overview = await run_in_threadpool(metrics_service.get_overview)
    return MetricsOverviewResponse(success=True, **overview)


@router.get(
    "/metrics/efficiency",
    response_model=MetricsEfficiencyResponse,
    dependencies=[Depends(require_roles("admin", "analyst", "viewer"))],
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required"},
        403: {"model": ErrorResponse, "description": "Insufficient role permissions"},
        503: {"model": ErrorResponse, "description": "Efficiency benchmark artifact unavailable"},
    },
    summary="Read-only comparative tree-model efficiency benchmark metrics",
)
async def get_metrics_efficiency(request: Request):
    """Returns executed 5-seed WUSTL-EHMS-2020 efficiency benchmark metrics."""
    metrics_service = getattr(request.app.state, "metrics_service", None)
    if metrics_service is None:
        detail = getattr(request.app.state, "metrics_load_error", "Metrics service unavailable.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        )

    try:
        efficiency = await run_in_threadpool(metrics_service.get_efficiency)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return MetricsEfficiencyResponse(success=True, **efficiency)


@router.get(
    "/metrics/datasets",
    response_model=MultiDatasetMetricsResponse,
    dependencies=[Depends(require_roles("admin", "analyst", "viewer"))],
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required"},
        403: {"model": ErrorResponse, "description": "Insufficient role permissions"},
        503: {"model": ErrorResponse, "description": "Multi-dataset evaluation artifacts unavailable"},
    },
    summary="Read-only multi-dataset binary & multi-class evaluation metrics",
)
async def get_metrics_datasets(request: Request):
    """Returns Centralized vs Flower IID/Non-IID metrics for WUSTL, ECU-IoHT, and CICIoMT2024."""
    metrics_service = getattr(request.app.state, "metrics_service", None)
    if metrics_service is None:
        detail = getattr(request.app.state, "metrics_load_error", "Metrics service unavailable.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        )

    try:
        ds_metrics = await run_in_threadpool(metrics_service.get_datasets_metrics)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return MultiDatasetMetricsResponse(success=True, **ds_metrics)


@router.get(
    "/metrics/privacy",
    response_model=PrivacySweepResponse,
    dependencies=[Depends(require_roles("admin", "analyst", "viewer"))],
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required"},
        403: {"model": ErrorResponse, "description": "Insufficient role permissions"},
        503: {"model": ErrorResponse, "description": "Privacy sweep artifacts unavailable"},
    },
    summary="Read-only SecAgg + DP Histogram GBDT epsilon sweep metrics",
)
async def get_metrics_privacy(request: Request):
    """Returns 5-seed epsilon={1,5,10,inf} utility sweep and non-private baseline comparison."""
    metrics_service = getattr(request.app.state, "metrics_service", None)
    if metrics_service is None:
        detail = getattr(request.app.state, "metrics_load_error", "Metrics service unavailable.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        )

    try:
        priv = await run_in_threadpool(metrics_service.get_privacy_sweep)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return PrivacySweepResponse(success=True, **priv)


@router.get(
    "/metrics/edge",
    response_model=EdgeProfileResponse,
    dependencies=[Depends(require_roles("admin", "analyst", "viewer"))],
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required"},
        403: {"model": ErrorResponse, "description": "Insufficient role permissions"},
        503: {"model": ErrorResponse, "description": "Edge resource profile artifact unavailable"},
    },
    summary="Read-only constrained edge device (1 CPU core / 512 MB) resource profile",
)
async def get_metrics_edge(request: Request):
    """Returns measured edge memory, latency, and throughput profile under 1-core constraints."""
    metrics_service = getattr(request.app.state, "metrics_service", None)
    if metrics_service is None:
        detail = getattr(request.app.state, "metrics_load_error", "Metrics service unavailable.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        )

    try:
        edge = await run_in_threadpool(metrics_service.get_edge_profile)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return EdgeProfileResponse(success=True, **edge)


@router.get(
    "/metrics/federated",
    response_model=FederatedLightGBMMetricsResponse,
    dependencies=[Depends(require_roles("admin", "analyst", "viewer"))],
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required"},
        403: {"model": ErrorResponse, "description": "Insufficient role permissions"},
        503: {"model": ErrorResponse, "description": "Federated LightGBM results unavailable"},
    },
    summary="Read-only federated LightGBM (Flower + SecAgg+ + DP) results and edge benchmark",
)
async def get_metrics_federated(request: Request):
    """Returns every dataset / task / partition / epsilon run plus the edge efficiency benchmark."""
    metrics_service = getattr(request.app.state, "metrics_service", None)
    if metrics_service is None:
        detail = getattr(request.app.state, "metrics_load_error", "Metrics service unavailable.")
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail)
    try:
        payload = await run_in_threadpool(metrics_service.get_federated_lightgbm)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    return FederatedLightGBMMetricsResponse(success=True, **payload)
