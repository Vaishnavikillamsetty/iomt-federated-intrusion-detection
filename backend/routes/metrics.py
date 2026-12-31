"""
PURPOSE: Gives the saved test results to the website.
WHY:     The results were calculated during training. The backend only reads the saved files,
         so the numbers on the website are always the same as in the results/ folder.
HOW:     Both addresses use the same helper, load_saved_metrics.

VIVA: Does the website calculate the scores when I open the page?
      No. It shows the scores that were saved after the training and test runs.
"""

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from backend.schemas.responses import DashboardResponse, ErrorResponse, SamplesResponse
from backend.services.auth import require_roles

router = APIRouter(tags=["Metrics"])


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
    INPUT:   function_name - the MetricsService function to call, for example "get_dashboard"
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
    dependencies=[Depends(require_roles("admin", "analyst", "viewer"))],
    responses=possible_errors("Training results unavailable"),
    summary="Facts and main-model scores of all three datasets for the overview page",
)
async def get_metrics_dashboard(request: Request):
    """Returns the same facts, scores and measurements for WUSTL-EHMS-2020, ECU-IoHT and CICIoMT2024."""
    return DashboardResponse(success=True, **await load_saved_metrics(request, "get_dashboard"))


@router.get(
    "/predict/samples",
    response_model=SamplesResponse,
    dependencies=[Depends(require_roles("admin", "analyst"))],
    responses=possible_errors("Sample records unavailable"),
    summary="Real test records for the Prediction Lab",
)
async def get_samples(request: Request):
    """Returns a normal and an attack record of every dataset, and one WUSTL attack that the main model misses."""
    return SamplesResponse(success=True, **await load_saved_metrics(request, "get_samples"))
