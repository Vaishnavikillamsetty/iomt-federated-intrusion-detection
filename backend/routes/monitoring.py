"""
PURPOSE: GET /monitoring/system shows CPU, memory and running time of our own computer.
WHY:     Only for the System page. These are NOT values of medical devices.
"""

from fastapi import APIRouter, Depends, Request
from starlette.concurrency import run_in_threadpool
from backend.schemas.responses import ErrorResponse, SystemMonitoringResponse
from backend.services.auth import require_roles

router = APIRouter(tags=["Monitoring"])


@router.get(
    "/monitoring/system",
    response_model=SystemMonitoringResponse,
    dependencies=[Depends(require_roles("admin"))],
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required"},
        403: {"model": ErrorResponse, "description": "Admin role required"},
        503: {"model": ErrorResponse, "description": "Authentication service unavailable"},
    },
    summary="Host/application-machine CPU, RAM, and backend uptime",
)
async def get_system_monitoring(request: Request):
    """Returns host/application-machine resource metrics via psutil (not IoMT device telemetry)."""
    system_service = request.app.state.system_service
    metrics = await run_in_threadpool(system_service.get_system_metrics)
    return SystemMonitoringResponse(success=True, **metrics)
