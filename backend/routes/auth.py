"""Authentication endpoints for login, OAuth2 password token issuance, session check, and demo mode discovery."""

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
from backend.services.auth import get_auth_service, get_current_user

router = APIRouter(prefix="/auth", tags=["Authentication"])


# The two login routes are plain `def`, not `async def`: bcrypt is slow on purpose, so FastAPI must
# run it in a worker thread or every other request would wait for it.
def _authenticate_and_issue_token(request: Request, email: str, password: str) -> LoginResponse:
    """Single authentication and HS256 JWT issuance helper shared across JSON and OAuth2 endpoints."""
    auth_svc = get_auth_service(request)
    address = request.client.host if request.client else "unknown"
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
