"""
PURPOSE: The shape of the login requests and answers (JSON).
WHY:     FastAPI checks every request with these classes, so wrong input stops here.
         No answer contains a password or a password hash.
"""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


RoleLiteral = Literal["admin", "analyst", "viewer"]


class LoginRequest(BaseModel):
    """Email and password authentication payload for POST /auth/login."""

    model_config = ConfigDict(extra="forbid")

    email: str = Field(..., min_length=3, max_length=120, description="User account email.")
    password: str = Field(..., min_length=1, max_length=256, description="Account password.")

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if "@" not in cleaned or "." not in cleaned.split("@", 1)[-1]:
            raise ValueError("A valid email address is required.")
        return cleaned


class AuthenticatedUser(BaseModel):
    """Public profile of an authenticated SOC user (no credential fields)."""

    model_config = ConfigDict(extra="forbid")

    email: str
    name: str
    role: RoleLiteral


class LoginResponse(BaseModel):
    """JWT Bearer login response."""

    success: bool = True
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(..., ge=1)
    user: AuthenticatedUser


class AuthMeResponse(BaseModel):
    """Response for GET /auth/me returning the current authenticated user."""

    success: bool = True
    user: AuthenticatedUser


class AuthModeResponse(BaseModel):
    """Read-only environment status indicating whether local demo auth is enabled."""

    success: bool = True
    environment: Literal["development", "production"]
    demo_auth_enabled: bool
