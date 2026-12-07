"""Authentication endpoints for login, session verification, and demo mode discovery."""

from fastapi import APIRouter, Depends, HTTPException, Request, status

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
    "/login",
    response_model=LoginResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Invalid credentials"},
        503: {"model": ErrorResponse, "description": "Authentication service unavailable"},
    },
    summary="Authenticate with email and password to receive a Bearer JWT",
)
async def login(payload: LoginRequest, request: Request):
    """Validates credentials against salted bcrypt digests and returns a signed HS256 JWT."""
    auth_svc = get_auth_service(request)
    user_record = auth_svc.authenticate(payload.email, payload.password)
    if user_record is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token, expires_in = auth_svc.create_access_token(user_record)
    return LoginResponse(
        success=True,
        access_token=token,
        token_type="bearer",
        expires_in=expires_in,
        user=user_record.to_public_user(),
    )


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
    """Validates Bearer JWT and returns authenticated user profile (email, name, role)."""
    return AuthMeResponse(success=True, user=current_user)
