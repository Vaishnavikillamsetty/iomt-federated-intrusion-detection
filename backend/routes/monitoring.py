"""Host/application-machine system monitoring route (Phase 6, Step 2)."""

from fastapi import APIRouter, Request
from starlette.concurrency import run_in_threadpool
from backend.schemas.responses import SystemMonitoringResponse

router = APIRouter(tags=["Monitoring"])


@router.get(
    "/monitoring/system",
    response_model=SystemMonitoringResponse,
    summary="Host/application-machine CPU, RAM, and backend uptime",
)
async def get_system_monitoring(request: Request):
    """Returns host/application-machine resource metrics via psutil (not IoMT device telemetry)."""
    system_service = request.app.state.system_service
    metrics = await run_in_threadpool(system_service.get_system_metrics)
    return SystemMonitoringResponse(success=True, **metrics)
