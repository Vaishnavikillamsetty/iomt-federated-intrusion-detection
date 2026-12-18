"""Historical and benchmark metrics routes."""

from fastapi import APIRouter, Depends, HTTPException, Request, status
from starlette.concurrency import run_in_threadpool
from backend.schemas.responses import (
    ErrorResponse,
    MetricsEfficiencyResponse,
    MetricsOverviewResponse,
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
