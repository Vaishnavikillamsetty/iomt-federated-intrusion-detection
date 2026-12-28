"""
IoMT Intrusion Detection System - FastAPI Backend Application (Phase 6, Step 2).
Connects FastAPI routes to cached Step 1 inference/preprocessing services, read-only
metrics artifacts, and host-machine psutil telemetry.
"""

from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import time
from typing import List, Optional

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.routes.auth import router as auth_router
from backend.routes.health import router as health_router
from backend.routes.metrics import router as metrics_router
from backend.routes.models import router as models_router
from backend.routes.monitoring import router as monitoring_router
from backend.routes.predictions import router as predictions_router
from backend.routes.replay import router as replay_router
from backend.schemas.responses import ErrorResponse
from backend.services.auth import AuthService
from backend.services.inference_coordinator import InferenceCoordinator
from backend.services.metrics_service import MetricsService
from backend.services.model_service import UnifiedModelService
from backend.services.replay_service import ReplayService
from backend.services.security_utils import sanitize_error_message
from backend.services.system_service import SystemService

logger = logging.getLogger("backend.main")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
CORS_ORIGINS = list(DEFAULT_CORS_ORIGINS)
MAX_REQUEST_BODY_BYTES = 2 * 1024 * 1024  # 2 MiB (covers max batch=500 with headroom)


class PayloadTooLargeError(Exception):
    """Raised when a streamed HTTP request body exceeds MAX_REQUEST_BODY_BYTES."""


def _resolve_cors_origins() -> List[str]:
    """Resolves CORS origins from IOMT_CORS_ORIGINS env var or safe loopback defaults."""
    raw = os.environ.get("IOMT_CORS_ORIGINS", "").strip()
    if not raw:
        return list(CORS_ORIGINS)
    origins = [item.strip() for item in raw.split(",") if item.strip() and item.strip() != "*"]
    return origins if origins else list(CORS_ORIGINS)


class MaxBodySizeMiddleware:
    """Enforces an upper bound on HTTP request body sizes before JSON allocation."""

    def __init__(self, app: ASGIApp, max_body_bytes: int = MAX_REQUEST_BODY_BYTES) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers") or ())
        raw_cl = headers.get(b"content-length")
        if raw_cl is not None:
            try:
                content_length = int(raw_cl.decode("ascii"))
            except (UnicodeDecodeError, ValueError):
                await self._send_error(send, status.HTTP_400_BAD_REQUEST, "bad_request", "Invalid Content-Length header.")
                return
            if content_length > self.max_body_bytes:
                await self._send_error(
                    send,
                    status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    "payload_too_large",
                    f"Request body exceeds maximum allowed size of {self.max_body_bytes} bytes.",
                )
                return

        bytes_seen = 0
        too_large = False

        async def limited_receive() -> Message:
            nonlocal bytes_seen, too_large
            message = await receive()
            if message["type"] == "http.request":
                bytes_seen += len(message.get("body", b""))
                if bytes_seen > self.max_body_bytes:
                    too_large = True
                    raise PayloadTooLargeError(
                        f"Request body exceeds maximum allowed size of {self.max_body_bytes} bytes."
                    )
            return message

        async def guarded_send(message: Message) -> None:
            # FastAPI wraps request.body() exceptions into HTTP 400; suppress that so we emit 413.
            if too_large:
                return
            await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except PayloadTooLargeError:
            too_large = True

        if too_large:
            await self._send_error(
                send,
                status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                "payload_too_large",
                f"Request body exceeds maximum allowed size of {self.max_body_bytes} bytes.",
            )

    @staticmethod
    async def _send_error(send: Send, status_code: int, err_code: str, detail: str) -> None:
        body = json.dumps({"success": False, "error": err_code, "detail": detail}).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


class SecurityHeadersMiddleware:
    """Adds baseline HTTP security headers without breaking local HTTP development."""

    _BASE_HEADERS = (
        (b"x-content-type-options", b"nosniff"),
        (b"x-frame-options", b"DENY"),
        (b"referrer-policy", b"strict-origin-when-cross-origin"),
        (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
    )

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        add_no_store = path not in {"/docs", "/redoc", "/openapi.json"}

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers") or ())
                existing = {k.lower() for k, _ in headers}
                for name, val in self._BASE_HEADERS:
                    if name not in existing:
                        headers.append((name, val))
                if add_no_store and b"cache-control" not in existing:
                    headers.append((b"cache-control", b"no-store"))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


def create_app(project_root: Optional[Path] = None) -> FastAPI:
    """Application factory enabling clean startup caching and isolated HTTP tests."""
    resolved_root: Optional[Path] = project_root
    if resolved_root is None:
        env_root = os.environ.get("IOMT_PROJECT_ROOT")
        resolved_root = Path(env_root) if env_root else PROJECT_ROOT

    disable_docs = os.environ.get("IOMT_DISABLE_DOCS", "").strip().lower() in {"1", "true", "yes"}

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        start_t = time.monotonic()
        app_instance.state.project_root = resolved_root
        app_instance.state.system_service = SystemService(start_monotonic=start_t)
        app_instance.state.model_service = None
        app_instance.state.model_load_error = None
        app_instance.state.inference_coordinator = None
        app_instance.state.replay_service = None
        app_instance.state.metrics_service = None
        app_instance.state.metrics_load_error = None
        app_instance.state.auth_service = None
        app_instance.state.auth_load_error = None

        try:
            raw_env = os.environ.get("IOMT_ENV", "development").strip().lower()
            raw_demo_env = os.environ.get("IOMT_ENABLE_DEMO_AUTH")
            raw_users_json = os.environ.get("IOMT_USERS_JSON", "").strip()
            # In local dev without custom IOMT_USERS_JSON or explicit false override, enable dev demo accounts.
            demo_opt = (
                True
                if raw_env == "development" and raw_demo_env is None and not raw_users_json
                else None
            )
            app_instance.state.auth_service = AuthService(enable_demo_auth=demo_opt)
        except Exception as exc:
            logger.error("Failed to initialize AuthService (%s): %s", type(exc).__name__, exc)
            app_instance.state.auth_service = None
            app_instance.state.auth_load_error = sanitize_error_message(exc, [resolved_root])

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
            logger.exception("Failed to initialize model or replay services at startup.")
            app_instance.state.model_service = None
            app_instance.state.inference_coordinator = None
            app_instance.state.replay_service = None
            app_instance.state.model_load_error = sanitize_error_message(exc, [resolved_root])

        try:
            app_instance.state.metrics_service = MetricsService(project_root=resolved_root)
        except Exception as exc:
            logger.exception("Failed to initialize metrics service at startup.")
            app_instance.state.metrics_service = None
            app_instance.state.metrics_load_error = sanitize_error_message(exc, [resolved_root])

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
        app_instance.state.auth_service = None

    app_instance = FastAPI(
        title="IoMT Intrusion Detection API",
        description=(
            "Detects attacks in Internet of Medical Things (IoMT) traffic with LightGBM models. "
            "The main models were trained with federated learning in Flower: SecAgg+ hides each gateway's "
            "update, and record-level Differential Privacy (epsilon = 10, delta = 1e-5) protects the training "
            "records. Their IDs end in 'fedlgbm_secagg_dp'. Models without privacy noise "
            "('fedlgbm_secagg'), older soft-voting federated models and centralized models are kept for "
            "comparison and carry no Differential Privacy guarantee. "
            "Datasets: WUSTL-EHMS-2020 (main), ECU-IoHT and CICIoMT2024. "
            "Replay uses recorded traffic, not a live hospital network."
        ),
        version="1.0.0",
        docs_url=None if disable_docs else "/docs",
        redoc_url=None if disable_docs else "/redoc",
        openapi_url=None if disable_docs else "/openapi.json",
        lifespan=lifespan,
    )

    # Order matters (LIFO): MaxBodySize -> CORS -> SecurityHeaders (outermost)
    app_instance.add_middleware(MaxBodySizeMiddleware, max_body_bytes=MAX_REQUEST_BODY_BYTES)
    app_instance.add_middleware(
        CORSMiddleware,
        allow_origins=_resolve_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )
    app_instance.add_middleware(SecurityHeadersMiddleware)

    @app_instance.exception_handler(PayloadTooLargeError)
    async def payload_too_large_handler(
        _request: Request, exc: PayloadTooLargeError
    ) -> JSONResponse:
        body = ErrorResponse(
            success=False,
            error="payload_too_large",
            detail=str(exc),
        )
        return JSONResponse(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            content=body.model_dump(),
        )

    @app_instance.exception_handler(StarletteHTTPException)
    async def http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        err_map = {
            401: "unauthorized",
            403: "forbidden",
            404: "not_found",
            405: "method_not_allowed",
            409: "conflict",
            413: "payload_too_large",
            429: "rate_limited",
            503: "service_unavailable",
        }
        err_code = err_map.get(exc.status_code, "bad_request")
        body = ErrorResponse(
            success=False,
            error=err_code,
            detail=exc.detail,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=body.model_dump(),
            headers=getattr(exc, "headers", None),
        )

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
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception during %s %s", request.method, request.url.path, exc_info=exc)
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
    app_instance.include_router(auth_router)
    app_instance.include_router(models_router)
    app_instance.include_router(metrics_router)
    app_instance.include_router(predictions_router)
    app_instance.include_router(monitoring_router)
    app_instance.include_router(replay_router)

    @app_instance.get("/", tags=["System"])
    async def root():
        return {
            "success": True,
            "message": "IoMT Intrusion Detection API is running",
            "version": "1.0.0",
            "docs": "/docs",
            "health": "/health"
        }

    return app_instance


app = create_app()
