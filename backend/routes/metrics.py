"""
PURPOSE: Gives the saved test results to the website.
WHY:     The results were calculated during training. The backend only reads the saved files,
         so the numbers on the website are always the same as in the results/ folder.
HOW:     Every address uses the same helper, load_saved_metrics.

VIVA: Does the website calculate the scores when I open the page?
      No. It shows the scores that were saved after the training and test runs.
"""

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from backend.schemas.responses import (
    DashboardResponse,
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

EVERY_ROLE = [Depends(require_roles("admin", "analyst", "viewer"))]


def possible_errors(text_for_503: str) -> Dict[int, Dict[str, Any]]:
    """PURPOSE: The list of errors that is shown on the /docs page."""
    return {
        401: {"model": ErrorResponse, "description": "Authentication required"},
        403: {"model": ErrorResponse, "description": "Insufficient role permissions"},
        503: {"model": ErrorResponse, "description": text_for_503},
    }


async def load_saved_metrics(request: Request, function_name: str) -> Dict[str, Any]:
    """
    PURPOSE: Reads one group of saved results.
    INPUT:   function_name - the MetricsService function to call, for example "get_overview"
    HOW:     If the results are missing, the website gets error 503 with the reason.
    """
    metrics_service = getattr(request.app.state, "metrics_service", None)
    if metrics_service is None:
        reason = getattr(request.app.state, "metrics_load_error", "Metrics service unavailable.")
        raise HTTPException(status_code=503, detail=reason)
    try:
        return await run_in_threadpool(getattr(metrics_service, function_name))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get(
    "/metrics/dashboard",
    response_model=DashboardResponse,
    dependencies=EVERY_ROLE,
    responses=possible_errors("Training results unavailable"),
    summary="Facts and main-model scores of all three datasets for the overview page",
)
async def get_metrics_dashboard(request: Request):
    """Returns the same facts, scores and measurements for WUSTL-EHMS-2020, ECU-IoHT and CICIoMT2024."""
    return DashboardResponse(success=True, **await load_saved_metrics(request, "get_dashboard"))


@router.get(
    "/metrics/overview",
    response_model=MetricsOverviewResponse,
    dependencies=EVERY_ROLE,
    responses=possible_errors("Metrics artifacts unavailable"),
    summary="Read-only historical Phase 3, 4, and 5 experimental metrics overview",
)
async def get_metrics_overview(request: Request):
    """Returns consolidated read-only experimental metrics from archived JSON files."""
    return MetricsOverviewResponse(success=True, **await load_saved_metrics(request, "get_overview"))


@router.get(
    "/metrics/efficiency",
    response_model=MetricsEfficiencyResponse,
    dependencies=EVERY_ROLE,
    responses=possible_errors("Efficiency benchmark artifact unavailable"),
    summary="Read-only comparative tree-model efficiency benchmark metrics",
)
async def get_metrics_efficiency(request: Request):
    """Returns executed 5-seed WUSTL-EHMS-2020 efficiency benchmark metrics."""
    return MetricsEfficiencyResponse(success=True, **await load_saved_metrics(request, "get_efficiency"))


@router.get(
    "/metrics/datasets",
    response_model=MultiDatasetMetricsResponse,
    dependencies=EVERY_ROLE,
    responses=possible_errors("Multi-dataset evaluation artifacts unavailable"),
    summary="Read-only multi-dataset binary & multi-class evaluation metrics",
)
async def get_metrics_datasets(request: Request):
    """Returns Centralized vs Flower IID/Non-IID metrics for WUSTL, ECU-IoHT, and CICIoMT2024."""
    return MultiDatasetMetricsResponse(success=True, **await load_saved_metrics(request, "get_datasets_metrics"))


@router.get(
    "/metrics/privacy",
    response_model=PrivacySweepResponse,
    dependencies=EVERY_ROLE,
    responses=possible_errors("Privacy sweep artifacts unavailable"),
    summary="Read-only SecAgg + DP Histogram GBDT epsilon sweep metrics",
)
async def get_metrics_privacy(request: Request):
    """Returns 5-seed epsilon={1,5,10,inf} utility sweep and non-private baseline comparison."""
    return PrivacySweepResponse(success=True, **await load_saved_metrics(request, "get_privacy_sweep"))


@router.get(
    "/metrics/edge",
    response_model=EdgeProfileResponse,
    dependencies=EVERY_ROLE,
    responses=possible_errors("Edge resource profile artifact unavailable"),
    summary="Read-only constrained edge device (1 CPU core / 512 MB) resource profile",
)
async def get_metrics_edge(request: Request):
    """Returns measured edge memory, latency, and throughput profile under 1-core constraints."""
    return EdgeProfileResponse(success=True, **await load_saved_metrics(request, "get_edge_profile"))


@router.get(
    "/metrics/federated",
    response_model=FederatedLightGBMMetricsResponse,
    dependencies=EVERY_ROLE,
    responses=possible_errors("Federated LightGBM results unavailable"),
    summary="Read-only federated LightGBM (Flower + SecAgg+ + DP) results and edge benchmark",
)
async def get_metrics_federated(request: Request):
    """Returns every dataset / task / partition / epsilon run plus the edge efficiency benchmark."""
    return FederatedLightGBMMetricsResponse(success=True, **await load_saved_metrics(request, "get_federated_lightgbm"))
