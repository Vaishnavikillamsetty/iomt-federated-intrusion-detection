"""
IoMT Intrusion Detection System - FastAPI Backend Application (Phase 6, Step 2).
Connects FastAPI routes to cached Step 1 inference/preprocessing services, read-only
metrics artifacts, and host-machine psutil telemetry.
"""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import time
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from backend.routes.health import router as health_router
from backend.routes.metrics import router as metrics_router
from backend.routes.models import router as models_router
from backend.routes.monitoring import router as monitoring_router
from backend.routes.predictions import router as predictions_router
from backend.routes.replay import router as replay_router
from backend.schemas.responses import ErrorResponse
from backend.services.inference_coordinator import InferenceCoordinator
from backend.services.metrics_service import MetricsService
from backend.services.model_service import UnifiedModelService
from backend.services.replay_service import ReplayService
from backend.services.system_service import SystemService

logger = logging.getLogger("backend.main")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


def create_app(project_root: Optional[Path] = None) -> FastAPI:
    """Application factory enabling clean startup caching and isolated HTTP tests."""
    resolved_root: Optional[Path] = project_root
    if resolved_root is None:
        env_root = os.environ.get("IOMT_PROJECT_ROOT")
        resolved_root = Path(env_root) if env_root else PROJECT_ROOT

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        start_t = time.monotonic()
        app_instance.state.system_service = SystemService(start_monotonic=start_t)
        app_instance.state.model_service = None
        app_instance.state.model_load_error = None
        app_instance.state.inference_coordinator = None
        app_instance.state.replay_service = None
        app_instance.state.metrics_service = None
        app_instance.state.metrics_load_error = None

        try:
            model_svc = UnifiedModelService(project_root=resolved_root)
            app_instance.state.model_service = model_svc
            coordinator = InferenceCoordinator(model_svc)
            app_instance.state.inference_coordinator = coordinator
            app_instance.state.replay_service = ReplayService(
                coordinator=coordinator,
                project_root=resolved_root,
            )
        except Exception as exc:
            app_instance.state.model_service = None
            app_instance.state.inference_coordinator = None
            app_instance.state.replay_service = None
            app_instance.state.model_load_error = f"{type(exc).__name__}: {exc}"

        try:
            app_instance.state.metrics_service = MetricsService(project_root=resolved_root)
        except Exception as exc:
            app_instance.state.metrics_service = None
            app_instance.state.metrics_load_error = f"{type(exc).__name__}: {exc}"

        yield

        replay_svc = getattr(app_instance.state, "replay_service", None)
        if replay_svc is not None:
            final_state = await run_in_threadpool(replay_svc.stop_replay)
            if final_state.get("termination_pending"):
                logger.warning("Shutdown stop timeout expired while replay worker was still active.")

        app_instance.state.replay_service = None
        app_instance.state.inference_coordinator = None
        app_instance.state.model_service = None
        app_instance.state.metrics_service = None

    app_instance = FastAPI(
        title="IoMT Intrusion Detection API",
        description=(
            "Unified FastAPI backend serving authoritative Phase 3 centralized and Phase 4 "
            "federated LightGBM intrusion detection models on WUSTL-EHMS-2020 features. "
            "Excludes Phase 5 noisy experimental models and makes no Differential Privacy claims."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    app_instance.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app_instance.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        if exc.status_code == 503:
            err_code = "service_unavailable"
        elif exc.status_code == 409:
            err_code = "conflict"
        else:
            err_code = "bad_request"
        body = ErrorResponse(
            success=False,
            error=err_code,
            detail=exc.detail,
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @app_instance.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        cleaned_errors = [
            {
                "loc": [str(part) for part in err.get("loc", ())],
                "msg": str(err.get("msg", "Validation error")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        body = ErrorResponse(
            success=False,
            error="validation_error",
            detail=cleaned_errors,
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=body.model_dump(),
        )

    @app_instance.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
        body = ErrorResponse(
            success=False,
            error="internal_server_error",
            detail="An unexpected internal server error occurred.",
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=body.model_dump(),
        )

    app_instance.include_router(health_router)
    app_instance.include_router(models_router)
    app_instance.include_router(metrics_router)
    app_instance.include_router(predictions_router)
    app_instance.include_router(monitoring_router)
    app_instance.include_router(replay_router)

    return app_instance


app = create_app()
