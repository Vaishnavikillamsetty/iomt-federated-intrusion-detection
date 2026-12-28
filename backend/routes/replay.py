"""
PURPOSE: The addresses that control the replay page.
HOW:     POST /replay/start, /replay/stop             - only admin
         GET  /replay/status, /replay/events, /alerts - every role
         The work is done in services/replay_service.py. This file only passes it on.
"""

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from starlette.concurrency import run_in_threadpool

from backend.schemas.replay import (
    ReplayAlertsResponse,
    ReplayEventsResponse,
    ReplayStartRequest,
    ReplayStatusResponse,
)
from backend.schemas.responses import ErrorResponse
from backend.services.auth import require_roles
from backend.services.replay_service import ReplayConflictError

router = APIRouter(prefix="/replay", tags=["Replay & Alerts"])


def _require_replay_service(request: Request):
    """PURPOSE: Gives the replay service, or error 503 if the models are not loaded."""
    replay_service = getattr(request.app.state, "replay_service", None)
    if replay_service is None:
        detail = getattr(
            request.app.state,
            "model_load_error",
            "Replay service unavailable because models are not loaded.",
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        )
    return replay_service


@router.get(
    "/status",
    response_model=ReplayStatusResponse,
    dependencies=[Depends(require_roles("admin", "analyst", "viewer"))],
    responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Get recorded WUSTL replay status and counters",
)
async def get_replay_status(request: Request):
    """Returns current replay lifecycle state, counters, and optional evaluation summary."""
    replay_service = _require_replay_service(request)
    return ReplayStatusResponse(success=True, **replay_service.get_status())


@router.post(
    "/start",
    response_model=ReplayStatusResponse,
    dependencies=[Depends(require_roles("admin"))],
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse, "description": "Admin role required"},
        409: {"model": ErrorResponse, "description": "Replay already running or stopping"},
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Start a controlled recorded WUSTL replay session",
)
async def start_replay(payload: ReplayStartRequest, request: Request):
    """Starts incremental CSV replay on a single background worker thread."""
    replay_service = _require_replay_service(request)
    try:
        state = replay_service.start_replay(
            model_id=payload.model_id,
            source_dataset=payload.source_dataset,
            input_mode=payload.input_mode,
            batch_size=payload.batch_size,
            interval_ms=payload.interval_ms,
            max_records=payload.max_records,
        )
    except ReplayConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return ReplayStatusResponse(success=True, **state)


@router.post(
    "/stop",
    response_model=ReplayStatusResponse,
    dependencies=[Depends(require_roles("admin"))],
    responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse, "description": "Admin role required"},
        503: {"model": ErrorResponse},
    },
    summary="Stop the active replay session deterministically",
)
async def stop_replay(request: Request):
    """
    Signals stop, waits up to timeout for worker termination, and reports
    'stopping' with termination_pending=true if timeout expires while worker is alive.
    """
    replay_service = _require_replay_service(request)
    state = await run_in_threadpool(replay_service.stop_replay)
    return ReplayStatusResponse(success=True, **state)


@router.get(
    "/events",
    response_model=ReplayEventsResponse,
    dependencies=[Depends(require_roles("admin", "analyst", "viewer"))],
    responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Retrieve recent bounded prediction events",
)
async def get_replay_events(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
):
    """Returns recent timestamped prediction events from bounded in-memory storage."""
    replay_service = _require_replay_service(request)
    return ReplayEventsResponse(success=True, **replay_service.get_recent_events(limit=limit))


@router.get(
    "/alerts",
    response_model=ReplayAlertsResponse,
    dependencies=[Depends(require_roles("admin", "analyst", "viewer"))],
    responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Retrieve recent bounded attack alerts",
)
async def get_replay_alerts(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
):
    """Returns recent attack alerts generated strictly from model predictions."""
    replay_service = _require_replay_service(request)
    return ReplayAlertsResponse(success=True, **replay_service.get_recent_alerts(limit=limit))
