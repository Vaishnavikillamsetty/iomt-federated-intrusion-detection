"""
PURPOSE: Makes every error of the backend look the same for the frontend.
WHY:     The frontend can then show a clear message for any problem.
HOW:     Every error becomes {"success": false, "error": "...", "detail": "..."}.
         Unknown errors are written to the log, but their details are NOT sent to the user.
"""

import logging
from typing import Any, Dict, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.schemas.responses import ErrorResponse
from backend.security import PayloadTooLargeError

logger = logging.getLogger("backend.main")

ERROR_NAMES = {
    401: "unauthorized",  # not logged in
    403: "forbidden",  # logged in, but the role is not allowed
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",  # for example: a replay is already running
    413: "payload_too_large",
    429: "rate_limited",  # too many wrong logins
    503: "service_unavailable",  # models or results are not loaded
}


def error_answer(
    status_code: int, error: str, detail: Any, headers: Optional[Dict[str, str]] = None
) -> JSONResponse:
    """PURPOSE: Builds the error answer in the common shape."""
    body = ErrorResponse(success=False, error=error, detail=detail)
    return JSONResponse(status_code=status_code, content=body.model_dump(), headers=headers)


def add_error_handlers(app: FastAPI) -> None:
    """PURPOSE: Tells FastAPI which function handles which kind of error."""

    @app.exception_handler(PayloadTooLargeError)
    async def request_too_large(_request: Request, exc: PayloadTooLargeError) -> JSONResponse:
        return error_answer(413, "payload_too_large", str(exc))

    @app.exception_handler(StarletteHTTPException)
    async def known_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        name = ERROR_NAMES.get(exc.status_code, "bad_request")
        return error_answer(exc.status_code, name, exc.detail, getattr(exc, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def wrong_input(_request: Request, exc: RequestValidationError) -> JSONResponse:
        problems = [
            {
                "loc": [str(part) for part in problem.get("loc", ())],
                "msg": str(problem.get("msg", "Validation error")),
                "type": str(problem.get("type", "value_error")),
            }
            for problem in exc.errors()
        ]
        return error_answer(422, "validation_error", problems)

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception during %s %s", request.method, request.url.path, exc_info=exc)
        return error_answer(500, "internal_server_error", "An unexpected internal server error occurred.")
