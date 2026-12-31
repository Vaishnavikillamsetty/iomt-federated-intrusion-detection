"""
PURPOSE: Login addresses. The user sends email and password and gets a token back.
HOW:     POST /auth/login - login from the website
         POST /auth/token - the same login for the /docs test page
         GET  /auth/me    - who is logged in now
         GET  /auth/mode  - are the demo accounts switched on?

VIVA: What is a token?
      Like an entry pass. After login, the website sends it with every request, so the
      password is not needed again. It is valid for one hour.
"""

import math

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordRequestForm

from backend.schemas.auth import (
    AuthMeResponse,
    AuthModeResponse,
    AuthenticatedUser,
    LoginRequest,
    LoginResponse,
)
from backend.schemas.responses import ErrorResponse
from backend.security import visitor_address
from backend.services.auth import get_auth_service, get_current_user

router = APIRouter(prefix="/auth", tags=["Authentication"])


# WHY plain `def` and not `async def`: checking a password is slow on purpose. With `def`,
# FastAPI does it in a separate thread, so other users do not have to wait.
def _authenticate_and_issue_token(request: Request, email: str, password: str) -> LoginResponse:
    """
    PURPOSE: Checks email and password, and gives back a token.
    HOW:     1. too many wrong tries? -> error 429, wait first
             2. wrong email or password -> error 401
             3. correct -> create the token
    """
    auth_svc = get_auth_service(request)
    address = visitor_address(request)
    wait_seconds = auth_svc.login_limiter.begin(address, email)
    if wait_seconds > 0:
        retry_after = max(1, math.ceil(wait_seconds))
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many failed logins. Try again in {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )
    user_record = auth_svc.authenticate(email, password)
    if user_record is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    auth_svc.login_limiter.succeeded(address, email)
    token, expires_in = auth_svc.create_access_token(user_record)
    return LoginResponse(
        success=True,
        access_token=token,
        token_type="bearer",
        expires_in=expires_in,
        user=user_record.to_public_user(),
    )


@router.get(
    "/mode",
    response_model=AuthModeResponse,
    responses={503: {"model": ErrorResponse}},
    summary="Check whether local development demo credentials are enabled",
)
async def get_auth_mode(request: Request):
    """Returns active auth environment and whether demo accounts are enabled (never exposes secrets)."""
    auth_svc = get_auth_service(request)
    return AuthModeResponse(
        success=True,
        environment=auth_svc.environment,  # type: ignore[arg-type]
        demo_auth_enabled=auth_svc.demo_auth_enabled,
    )


@router.post(
    "/token",
    response_model=LoginResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Invalid email or password"},
        429: {"model": ErrorResponse, "description": "Too many failed logins"},
        503: {"model": ErrorResponse, "description": "Authentication service unavailable"},
    },
    summary="OAuth2 Password token endpoint (enter email in username field)",
)
def issue_oauth2_token(
    request: Request,
    form_data: OAuth2PasswordRequestForm = Depends(),
):
    """OAuth2 Password flow endpoint used by Swagger UI Authorize. Treats username as the user's email address."""
    return _authenticate_and_issue_token(request, form_data.username, form_data.password)


@router.post(
    "/login",
    response_model=LoginResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Invalid credentials"},
        429: {"model": ErrorResponse, "description": "Too many failed logins"},
        503: {"model": ErrorResponse, "description": "Authentication service unavailable"},
    },
    summary="Authenticate with JSON email and password to receive a Bearer JWT",
)
def login(payload: LoginRequest, request: Request):
    """Validates JSON email/password credentials against salted bcrypt digests and returns a signed HS256 JWT."""
    return _authenticate_and_issue_token(request, payload.email, payload.password)


@router.get(
    "/me",
    response_model=AuthMeResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Missing, invalid, or expired token"},
        503: {"model": ErrorResponse, "description": "Authentication service unavailable"},
    },
    summary="Return the currently authenticated SOC user",
)
async def read_current_user(current_user: AuthenticatedUser = Depends(get_current_user)):
    """Validates OAuth2 Bearer JWT and returns authenticated user profile (email, name, role)."""
    return AuthMeResponse(success=True, user=current_user)
