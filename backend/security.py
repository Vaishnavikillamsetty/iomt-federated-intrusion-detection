"""
PURPOSE: Protects the backend at the HTTP level, before any route runs.
WHY:     A very large request could use all memory of the server, and a browser should not
         be able to show our pages inside another website.
HOW:     A "middleware" is code that sees every request and every answer.
         MaxBodySizeMiddleware     - refuses requests larger than 2 MB (error 413)
         SecurityHeadersMiddleware - adds safety headers to every answer
         allowed_websites          - the websites that may call this backend (CORS)

VIVA: What is CORS?
      A browser rule. A page may call our backend only if its address is on our list.
"""

import json
import os
from typing import List

from starlette.types import ASGIApp, Message, Receive, Scope, Send

DEFAULT_CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]  # our own frontend
MAX_REQUEST_BODY_BYTES = 2 * 1024 * 1024  # 2 MB is enough for a batch of 500 records


class PayloadTooLargeError(Exception):
    """PURPOSE: Raised when a request is larger than the limit."""


def allowed_websites() -> List[str]:
    """
    PURPOSE: The list of websites that may call this backend.
    HOW:     Uses the setting IOMT_CORS_ORIGINS if it is given, otherwise only our own frontend.
             "*" (everyone) is ignored on purpose.
    """
    setting = os.environ.get("IOMT_CORS_ORIGINS", "")
    websites = [website.strip() for website in setting.split(",")]
    websites = [website for website in websites if website and website != "*"]
    return websites or list(DEFAULT_CORS_ORIGINS)


class MaxBodySizeMiddleware:
    """
    PURPOSE: Refuses a request that is too large.
    HOW:     1. Look at the size that the request says it has (Content-Length).
             2. Also count the bytes that really arrive, because the first number can be wrong.
    """

    def __init__(self, app: ASGIApp, max_body_bytes: int = MAX_REQUEST_BODY_BYTES) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.too_large_message = f"Request body exceeds maximum allowed size of {max_body_bytes} bytes."

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Step 1: check the size that the request says it has.
        stated_size = dict(scope.get("headers") or ()).get(b"content-length")
        if stated_size is not None:
            try:
                stated_bytes = int(stated_size.decode("ascii"))
            except (UnicodeDecodeError, ValueError):
                await send_json_error(send, 400, "bad_request", "Invalid Content-Length header.")
                return
            if stated_bytes > self.max_body_bytes:
                await self._refuse(send)
                return

        # Step 2: count the bytes while they arrive.
        bytes_received = 0
        too_large = False

        async def receive_and_count() -> Message:
            nonlocal bytes_received, too_large
            message = await receive()
            if message["type"] == "http.request":
                bytes_received += len(message.get("body", b""))
                if bytes_received > self.max_body_bytes:
                    too_large = True
                    raise PayloadTooLargeError(self.too_large_message)
            return message

        async def send_if_allowed(message: Message) -> None:
            # FastAPI would answer with error 400 here. We hold it back and send 413 below.
            if not too_large:
                await send(message)

        try:
            await self.app(scope, receive_and_count, send_if_allowed)
        except PayloadTooLargeError:
            too_large = True
        if too_large:
            await self._refuse(send)

    async def _refuse(self, send: Send) -> None:
        await send_json_error(send, 413, "payload_too_large", self.too_large_message)


class SecurityHeadersMiddleware:
    """PURPOSE: Adds safety headers to every answer, for example "do not show this in a frame"."""

    HEADERS = (
        (b"x-content-type-options", b"nosniff"),
        (b"x-frame-options", b"DENY"),
        (b"referrer-policy", b"strict-origin-when-cross-origin"),
        (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
    )
    DOCUMENTATION_PAGES = {"/docs", "/redoc", "/openapi.json"}

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        new_headers = list(self.HEADERS)
        if scope.get("path", "") not in self.DOCUMENTATION_PAGES:
            # The browser must not keep a copy, because answers can contain patient values.
            new_headers.append((b"cache-control", b"no-store"))

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers") or ())
                existing_names = {name.lower() for name, _ in headers}
                headers += [(name, value) for name, value in new_headers if name not in existing_names]
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


async def send_json_error(send: Send, status_code: int, error: str, detail: str) -> None:
    """PURPOSE: Sends an error in the same JSON shape as all other errors of the backend."""
    body = json.dumps({"success": False, "error": error, "detail": detail}).encode("utf-8")
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode("ascii"))]
    await send({"type": "http.response.start", "status": status_code, "headers": headers})
    await send({"type": "http.response.body", "body": body})
