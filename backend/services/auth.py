"""
JWT Authentication and Role-Based Access Control (RBAC) Service.

Security invariants:
- Uses PyJWT with explicit HS256 algorithm enforcement (never accepts untrusted alg headers).
- Uses bcrypt for salted password hashing and constant-time verification.
- Never stores plaintext passwords in source code; env overrides and provisioned users
  are hashed at initialization.
- Disables default demo credentials and fails closed if production configuration
  (IOMT_JWT_SECRET, IOMT_USERS_JSON) is incomplete.
- Never logs passwords, JWT tokens, or Authorization headers.
"""

from dataclasses import dataclass
import json
import logging
import os
import secrets
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import bcrypt
from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import OAuth2PasswordBearer
import jwt

from backend.schemas.auth import AuthenticatedUser, RoleLiteral

logger = logging.getLogger("backend.auth")

LOGIN_MAX_FAILURES = 5
LOGIN_MAX_FAILURES_PER_ADDRESS = 30
LOGIN_BLOCK_SECONDS = 60.0


class LoginRateLimiter:
    """
    Blocks password guessing: after 5 failed logins for one account from one address, further
    tries are refused until a minute after the last one. A higher limit per address covers
    guessing across many accounts. Counts are kept in memory, per backend process.
    """

    def __init__(
        self,
        max_failures: int = LOGIN_MAX_FAILURES,
        max_failures_per_address: int = LOGIN_MAX_FAILURES_PER_ADDRESS,
        block_seconds: float = LOGIN_BLOCK_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.max_failures = max_failures
        self.max_failures_per_address = max_failures_per_address
        self.block_seconds = block_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._attempts: Dict[Tuple[str, str], List[float]] = {}

    def _limits(self, address: str, email: str) -> Tuple[Tuple[Tuple[str, str], int], ...]:
        account = email.strip().lower()[:120]
        return (((address, f"account:{account}"), self.max_failures), ((address, "all"), self.max_failures_per_address))

    def begin(self, address: str, email: str) -> float:
        """
        Counts an attempt before the password is checked, so parallel guesses are limited too.
        Returns 0 when the attempt may go on, otherwise the seconds left to wait.
        """
        with self._lock:
            now = self._clock()
            for key in [k for k, t in self._attempts.items() if now - t[-1] >= self.block_seconds]:
                del self._attempts[key]
            limits = self._limits(address, email)
            for key, limit in limits:
                times = self._attempts.get(key, [])
                if len(times) >= limit:
                    return self.block_seconds - (now - times[-1])
            for key, _ in limits:
                self._attempts.setdefault(key, []).append(now)
            return 0.0

    def succeeded(self, address: str, email: str) -> None:
        """A correct password clears the account's failures and takes back this attempt."""
        with self._lock:
            (account_key, _), (address_key, _) = self._limits(address, email)
            self._attempts.pop(account_key, None)
            times = self._attempts.get(address_key, [])
            if times:
                times.pop()
            if not times:
                self._attempts.pop(address_key, None)

JWT_ALGORITHM = "HS256"
VALID_ROLES: Tuple[RoleLiteral, ...] = ("admin", "analyst", "viewer")
DEFAULT_TOKEN_TTL_SECONDS = 3600
MIN_PROD_JWT_SECRET_LEN = 32

# Pre-hashed bcrypt digests for local development demo accounts only (never plaintext).
_DEV_DEMO_ACCOUNT_SEEDS = (
    {
        "username": "admin",
        "email": "admin@iomt-soc.local",
        "name": "SOC Administrator",
        "role": "admin",
        "default_hash": "$2b$10$7m4/3fo4BZtLT136lCz/jOvQd1c3YVf0ck9ZbiXLn9Jpae.ZAABQu",
        "env_email": "IOMT_DEMO_ADMIN_EMAIL",
        "env_password": "IOMT_DEMO_ADMIN_PASSWORD",
    },
    {
        "username": "analyst",
        "email": "analyst@iomt-soc.local",
        "name": "Security Analyst",
        "role": "analyst",
        "default_hash": "$2b$10$oEsba1jPFbXo9fvBrK9bQ.W4xfyFRl3sZqzmjHuqo8ZkW2R/qbNYe",
        "env_email": "IOMT_DEMO_ANALYST_EMAIL",
        "env_password": "IOMT_DEMO_ANALYST_PASSWORD",
    },
    {
        "username": "viewer",
        "email": "viewer@iomt-soc.local",
        "name": "SOC Auditor",
        "role": "viewer",
        "default_hash": "$2b$10$of9HtLlLdskCJpo7SBKRj.qXhgNGZXZpvQDka0eWruiY1xRMnO3km",
        "env_email": "IOMT_DEMO_VIEWER_EMAIL",
        "env_password": "IOMT_DEMO_VIEWER_PASSWORD",
    },
)

# Pre-computed dummy bcrypt hash used to equalize verification timing on unknown emails.
_DUMMY_BCRYPT_HASH = b"$2b$10$7m4/3fo4BZtLT136lCz/jOvQd1c3YVf0ck9ZbiXLn9Jpae.ZAABQu"

oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/auth/token",
    auto_error=False,
    description=(
        "OAuth2 Password login: enter your SOC email address in 'username' and your "
        "password to obtain and attach a Bearer JWT automatically "
        "(leave client_id and client_secret blank)."
    ),
)


class AuthConfigurationError(RuntimeError):
    """Raised when required authentication settings are missing or unsafe."""


@dataclass(frozen=True)
class AuthUserRecord:
    """Internal credential record; password_hash must never be serialized to HTTP."""

    username: str
    email: str
    name: str
    role: RoleLiteral
    password_hash: bytes

    def to_public_user(self) -> AuthenticatedUser:
        return AuthenticatedUser(email=self.email, name=self.name, role=self.role)


def _parse_bool_env(raw: Optional[str]) -> Optional[bool]:
    if raw is None or raw.strip() == "":
        return None
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    raise AuthConfigurationError(f"Invalid boolean setting value: {raw!r}")


def hash_password(plain_password: str) -> bytes:
    """Hashes a plaintext password using salted bcrypt."""
    if not isinstance(plain_password, str) or not plain_password:
        raise AuthConfigurationError("Password cannot be empty.")
    return bcrypt.hashpw(plain_password.encode("utf-8"), bcrypt.gensalt(rounds=10))


def verify_password(plain_password: str, password_hash: bytes) -> bool:
    """Constant-time bcrypt password verification."""
    if not plain_password:
        return False
    try:
        return bool(bcrypt.checkpw(plain_password.encode("utf-8"), password_hash))
    except ValueError:
        return False


class AuthService:
    """Manages SOC user store, password verification, and JWT issuance/validation."""

    def __init__(
        self,
        environment: Optional[str] = None,
        enable_demo_auth: Optional[bool] = None,
        jwt_secret: Optional[str] = None,
        token_ttl_seconds: Optional[int] = None,
        users_json: Optional[str] = None,
    ) -> None:
        raw_env = (environment or os.environ.get("IOMT_ENV") or "development").strip().lower()
        if raw_env not in {"development", "production"}:
            raise AuthConfigurationError(
                f"Invalid IOMT_ENV '{raw_env}'. Must be 'development' or 'production'."
            )
        self.environment: str = raw_env

        if enable_demo_auth is not None:
            demo_flag = bool(enable_demo_auth)
        else:
            env_demo = _parse_bool_env(os.environ.get("IOMT_ENABLE_DEMO_AUTH"))
            demo_flag = False if self.environment == "production" else (
                env_demo if env_demo is not None else False
            )

        if self.environment == "production" and demo_flag:
            raise AuthConfigurationError(
                "Development demo authentication cannot be enabled when IOMT_ENV=production."
            )
        self.demo_auth_enabled: bool = demo_flag

        raw_ttl = (
            token_ttl_seconds
            if token_ttl_seconds is not None
            else int(os.environ.get("IOMT_JWT_EXPIRE_SECONDS", str(DEFAULT_TOKEN_TTL_SECONDS)))
        )
        if raw_ttl < 1:
            raise AuthConfigurationError("IOMT_JWT_EXPIRE_SECONDS must be >= 1.")
        self.token_ttl_seconds: int = int(raw_ttl)

        configured_secret = (
            jwt_secret if jwt_secret is not None else os.environ.get("IOMT_JWT_SECRET", "")
        ).strip()
        if self.environment == "production":
            if len(configured_secret) < MIN_PROD_JWT_SECRET_LEN:
                raise AuthConfigurationError(
                    f"Production mode requires IOMT_JWT_SECRET of at least {MIN_PROD_JWT_SECRET_LEN} characters."
                )
            self._jwt_secret: str = configured_secret
        else:
            if configured_secret:
                if len(configured_secret) < 16:
                    raise AuthConfigurationError(
                        "IOMT_JWT_SECRET must be at least 16 characters when explicitly set."
                    )
                self._jwt_secret = configured_secret
            else:
                # Ephemeral cryptographically random key in local dev when IOMT_JWT_SECRET is unset.
                self._jwt_secret = secrets.token_urlsafe(48)

        self.login_limiter = LoginRateLimiter()
        self._users_by_email: Dict[str, AuthUserRecord] = {}
        self._users_by_username: Dict[str, AuthUserRecord] = {}
        self._load_users(users_json=users_json)

    def _register_user(self, record: AuthUserRecord) -> None:
        self._users_by_email[record.email] = record
        self._users_by_username[record.username] = record

    def _load_users(self, users_json: Optional[str] = None) -> None:
        raw_users = (
            users_json if users_json is not None else os.environ.get("IOMT_USERS_JSON", "")
        ).strip()

        if raw_users:
            try:
                parsed = json.loads(raw_users)
            except json.JSONDecodeError as exc:
                raise AuthConfigurationError("IOMT_USERS_JSON is not valid JSON.") from exc
            if not isinstance(parsed, list) or not parsed:
                raise AuthConfigurationError("IOMT_USERS_JSON must be a non-empty JSON array.")
            for idx, entry in enumerate(parsed):
                if not isinstance(entry, dict):
                    raise AuthConfigurationError(f"IOMT_USERS_JSON[{idx}] must be an object.")
                email = str(entry.get("email", "")).strip().lower()
                name = str(entry.get("name", "")).strip()
                role = str(entry.get("role", "")).strip()
                username = str(entry.get("username") or email).strip().lower()
                if "@" not in email or not name or role not in VALID_ROLES:
                    raise AuthConfigurationError(
                        f"IOMT_USERS_JSON[{idx}] must specify valid email, name, and role."
                    )
                pw_hash_raw = entry.get("password_hash")
                pw_plain = entry.get("password")
                if isinstance(pw_hash_raw, str) and pw_hash_raw.startswith(("$2a$", "$2b$", "$2y$")):
                    pw_hash = pw_hash_raw.encode("utf-8")
                elif isinstance(pw_plain, str) and pw_plain:
                    pw_hash = hash_password(pw_plain)
                else:
                    raise AuthConfigurationError(
                        f"IOMT_USERS_JSON[{idx}] requires 'password' or a bcrypt 'password_hash'."
                    )
                self._register_user(
                    AuthUserRecord(
                        username=username,
                        email=email,
                        name=name,
                        role=role,  # type: ignore[arg-type]
                        password_hash=pw_hash,
                    )
                )

        if self.demo_auth_enabled:
            for spec in _DEV_DEMO_ACCOUNT_SEEDS:
                email = os.environ.get(spec["env_email"], spec["email"]).strip().lower()
                if email in self._users_by_email:
                    continue
                pw_override = os.environ.get(spec["env_password"])
                pw_hash = (
                    hash_password(pw_override)
                    if pw_override is not None and pw_override != ""
                    else spec["default_hash"].encode("utf-8")
                )
                self._register_user(
                    AuthUserRecord(
                        username=spec["username"],
                        email=email,
                        name=spec["name"],
                        role=spec["role"],  # type: ignore[arg-type]
                        password_hash=pw_hash,
                    )
                )
            logger.info(
                "Development demo authentication enabled (%d demo accounts active; disabled in IOMT_ENV=production).",
                len(self._users_by_email),
            )
        elif not self._users_by_email:
            raise AuthConfigurationError(
                "No authentication users configured. Set IOMT_USERS_JSON for provisioned accounts "
                "or explicitly set IOMT_ENABLE_DEMO_AUTH=true in development."
            )

    def authenticate(self, email: str, password: str) -> Optional[AuthUserRecord]:
        """Verifies email and password against salted bcrypt digests without exposing hashes."""
        normalized = email.strip().lower() if isinstance(email, str) else ""
        if not normalized or len(normalized) > 120 or not isinstance(password, str) or not password or len(password) > 256:
            verify_password("bound_check", _DUMMY_BCRYPT_HASH)
            return None
        user = self._users_by_email.get(normalized)
        if user is None:
            # Equalize timing work when email does not match any record.
            verify_password(password, _DUMMY_BCRYPT_HASH)
            return None
        if not verify_password(password, user.password_hash):
            return None
        return user

    def create_access_token(self, user: AuthUserRecord) -> Tuple[str, int]:
        """Issues a signed HS256 JWT containing sub, role, iat, and exp claims."""
        now_ts = int(time.time())
        payload = {
            "sub": user.username,
            "role": user.role,
            "iat": now_ts,
            "exp": now_ts + self.token_ttl_seconds,
        }
        token = jwt.encode(payload, self._jwt_secret, algorithm=JWT_ALGORITHM)
        return token, self.token_ttl_seconds

    def decode_access_token(self, token: str) -> AuthenticatedUser:
        """Verifies JWT signature, explicit algorithm, required claims, and active user role."""
        try:
            claims = jwt.decode(
                token,
                self._jwt_secret,
                algorithms=[JWT_ALGORITHM],
                options={"require": ["sub", "role", "iat", "exp"]},
            )
        except jwt.ExpiredSignatureError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication token has expired.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc
        except jwt.InvalidTokenError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication token.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

        sub = claims.get("sub")
        role = claims.get("role")
        if not isinstance(sub, str) or role not in VALID_ROLES:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token subject or role claim.",
                headers={"WWW-Authenticate": "Bearer"},
            )

        user = self._users_by_username.get(sub)
        if user is None or user.role != role:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authenticated account is unavailable or role changed.",
                headers={"WWW-Authenticate": "Bearer"},
            )

        return user.to_public_user()


def get_auth_service(request: Request) -> AuthService:
    """Retrieves initialized AuthService or fails closed with HTTP 503."""
    auth_svc = getattr(request.app.state, "auth_service", None)
    if auth_svc is None:
        detail = getattr(
            request.app.state,
            "auth_load_error",
            "Authentication service is unavailable.",
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        )
    return auth_svc


def get_current_user(
    request: Request,
    token: Optional[str] = Security(oauth2_scheme),
) -> AuthenticatedUser:
    """FastAPI dependency validating OAuth2 Bearer JWT authentication on protected endpoints."""
    auth_svc = get_auth_service(request)
    if not token or not token.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Bearer authentication credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return auth_svc.decode_access_token(token.strip())


def require_roles(*allowed_roles: RoleLiteral):
    """Dependency factory enforcing authoritative server-side RBAC on routes."""
    allowed_set = frozenset(allowed_roles)

    def _authorize(
        current_user: AuthenticatedUser = Depends(get_current_user),
    ) -> AuthenticatedUser:
        if current_user.role not in allowed_set:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access denied: requires role in {sorted(allowed_set)}.",
            )
        return current_user

    return _authorize
