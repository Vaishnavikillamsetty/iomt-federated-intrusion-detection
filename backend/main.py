"""
PURPOSE: Starts the backend (FastAPI) and connects all its parts.
WHY:     The website cannot run a model itself. It sends requests to this backend.
HOW:     When the backend starts:
         1. load users, models and saved results (start_services)
         2. add the safety checks (security.py) and the error answers (error_handlers.py)
         3. connect the routes, for example POST /predict

RUN:     python tasks.py serve      then open http://127.0.0.1:8000/docs

VIVA: What does the backend do?
      It loads the saved models once and answers requests from the website. It never trains.
VIVA: Why FastAPI?
      It is a Python framework, like our models. It checks the input for us and makes a test
      page (/docs) on its own.
"""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import time
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from backend.error_handlers import add_error_handlers
from backend.routes.auth import router as auth_router
from backend.routes.health import router as health_router
from backend.routes.metrics import router as metrics_router
from backend.routes.models import router as models_router
from backend.routes.monitoring import router as monitoring_router
from backend.routes.predictions import router as predictions_router
from backend.routes.replay import router as replay_router
from backend.security import MaxBodySizeMiddleware, SecurityHeadersMiddleware, allowed_websites, is_production
from backend.services.auth import AuthService
from backend.services.inference_coordinator import InferenceCoordinator
from backend.services.metrics_service import MetricsService
from backend.services.model_service import UnifiedModelService
from backend.services.replay_service import ReplayService
from backend.services.security_utils import sanitize_error_message
from backend.services.system_service import SystemService

logger = logging.getLogger("backend.main")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

API_DESCRIPTION = (
    "Detects attacks in Internet of Medical Things (IoMT) traffic with LightGBM models. "
    "The main models were trained with federated learning in Flower: SecAgg+ hides each gateway's "
    "update, and record-level Differential Privacy (epsilon = 10, delta = 1e-5) protects the training "
    "records. Their IDs end in 'fedlgbm_secagg_dp'. Models without privacy noise "
    "('fedlgbm_secagg'), older soft-voting federated models and centralized models are kept for "
    "comparison and carry no Differential Privacy guarantee. "
    "Datasets: WUSTL-EHMS-2020 (main), ECU-IoHT and CICIoMT2024. "
    "Replay uses recorded traffic, not a live hospital network."
)


# ----- Start-up and shutdown -----
# `state` is the shared memory of the backend. Every route can read the services from it.
# If a part fails to load, its service is None and the error text is kept. The backend still
# runs, and the routes that need this part answer with error 503.


def start_auth(state, project_root: Path) -> None:
    """PURPOSE: Loads the user accounts."""
    state.auth_service = None
    state.auth_load_error = None
    try:
        state.auth_service = AuthService(enable_demo_auth=use_demo_accounts())
    except Exception as exc:
        logger.error("Failed to initialize AuthService (%s): %s", type(exc).__name__, exc)
        state.auth_load_error = sanitize_error_message(exc, [project_root])


def use_demo_accounts() -> Optional[bool]:
    """
    PURPOSE: Turns on the three demo accounts when the project runs on our own computer.
    OUTPUT:  True = turn them on. None = AuthService decides from the environment settings.
    """
    is_development = os.environ.get("IOMT_ENV", "development").strip().lower() == "development"
    has_own_users = bool(os.environ.get("IOMT_USERS_JSON", "").strip())
    has_own_choice = os.environ.get("IOMT_ENABLE_DEMO_AUTH") is not None
    if is_development and not has_own_users and not has_own_choice:
        return True
    return None


def start_models(state, project_root: Path) -> None:
    """PURPOSE: Loads all models, and the replay service that uses them."""
    state.model_service = None
    state.inference_coordinator = None
    state.replay_service = None
    state.model_load_error = None
    try:
        model_service = UnifiedModelService(project_root=project_root)
        coordinator = InferenceCoordinator(model_service)
        replay_service = ReplayService(coordinator=coordinator, project_root=project_root)
    except Exception as exc:
        logger.exception("Failed to initialize model or replay services at startup.")
        state.model_load_error = sanitize_error_message(exc, [project_root])
        return
    state.model_service = model_service
    state.inference_coordinator = coordinator
    state.replay_service = replay_service


def start_metrics(state, project_root: Path) -> None:
    """PURPOSE: Loads the saved test results that the website shows."""
    state.metrics_service = None
    state.metrics_load_error = None
    try:
        state.metrics_service = MetricsService(project_root=project_root)
    except Exception as exc:
        logger.exception("Failed to initialize metrics service at startup.")
        state.metrics_load_error = sanitize_error_message(exc, [project_root])


def start_services(state, project_root: Path) -> None:
    """PURPOSE: Loads everything once, so that every request is fast."""
    state.project_root = project_root
    state.system_service = SystemService(start_monotonic=time.monotonic())
    start_auth(state, project_root)
    start_models(state, project_root)
    start_metrics(state, project_root)


async def stop_services(state) -> None:
    """PURPOSE: Stops a running replay and removes the services from memory."""
    if state.replay_service is not None:
        final_state = await run_in_threadpool(state.replay_service.stop_replay)
        if final_state.get("termination_pending"):
            logger.warning("Shutdown stop timeout expired while replay worker was still active.")
    state.replay_service = None
    state.inference_coordinator = None
    state.model_service = None
    state.metrics_service = None
    state.auth_service = None


# ----- The application -----


def create_app(project_root: Optional[Path] = None) -> FastAPI:
    """
    PURPOSE: Builds the complete backend application.
    INPUT:   project_root - folder with models/ and results/. Tests can give another folder.
    """
    root_folder = project_root or Path(os.environ.get("IOMT_PROJECT_ROOT") or PROJECT_ROOT)
    # The test page /docs lists every address of the backend, so the public website hides it.
    hide_docs = is_production() or os.environ.get("IOMT_DISABLE_DOCS", "").strip().lower() in {"1", "true", "yes"}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # FastAPI runs the part before "yield" at start-up and the part after it at shutdown.
        start_services(app.state, root_folder)
        yield
        await stop_services(app.state)

    app = FastAPI(
        title="IoMT Intrusion Detection API",
        description=API_DESCRIPTION,
        version="1.0.0",
        docs_url=None if hide_docs else "/docs",
        redoc_url=None if hide_docs else "/redoc",
        openapi_url=None if hide_docs else "/openapi.json",
        lifespan=lifespan,
    )

    # The last one added runs first: headers, then CORS, then the size check.
    app.add_middleware(MaxBodySizeMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_websites(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )
    app.add_middleware(SecurityHeadersMiddleware)
    add_error_handlers(app)

    app.include_router(health_router)  # /health
    app.include_router(auth_router)  # /auth/login, /auth/me ...
    app.include_router(models_router)  # /models
    app.include_router(metrics_router)  # /metrics/...
    app.include_router(predictions_router)  # /predict, /predict/batch
    app.include_router(monitoring_router)  # /monitoring/system
    app.include_router(replay_router)  # /replay/...

    @app.get("/", tags=["System"])
    async def root():
        return {
            "success": True,
            "message": "IoMT Intrusion Detection API is running",
            "version": "1.0.0",
            "docs": "/docs",
            "health": "/health",
        }

    return app


app = create_app()
