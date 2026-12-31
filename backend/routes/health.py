"""
PURPOSE: GET /health tells if the backend is ready and which models are loaded.
WHY:     The website uses it to show "online" or "offline". No login is needed.
"""

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse
from backend.schemas.responses import HealthResponse
from backend.security import is_production

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse, "description": "Model artifacts failed to load"}},
    summary="Backend and cached model health",
)
async def get_health(request: Request):
    """Returns backend health, cached model status, load errors (if any), and uptime."""
    system_service = getattr(request.app.state, "system_service", None)
    uptime = system_service.get_uptime_seconds() if system_service else 0.0
    model_service = getattr(request.app.state, "model_service", None)
    model_load_error = getattr(request.app.state, "model_load_error", None)
    auth_service = getattr(request.app.state, "auth_service", None)
    auth_load_error = getattr(request.app.state, "auth_load_error", None)

    if model_service is None or auth_service is None:
        loaded = list(model_service.list_models().keys()) if model_service is not None else []
        reason = model_load_error or auth_load_error or "Service initialization failed."
        if is_production():
            reason = "Service initialization failed."  # the real reason is in the log
        payload = HealthResponse(
            success=False,
            status="unhealthy",
            models_loaded=model_service is not None,
            loaded_models=loaded,
            model_load_error=reason,
            uptime_seconds=round(uptime, 3),
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(),
        )

    loaded_models = list(model_service.list_models().keys())
    return HealthResponse(
        success=True,
        status="healthy",
        models_loaded=True,
        loaded_models=loaded_models,
        model_load_error=None,
        uptime_seconds=round(uptime, 3),
    )
