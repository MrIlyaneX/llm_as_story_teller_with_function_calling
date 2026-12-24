from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sys
from datetime import datetime, timedelta, timezone
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv не обязателен
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv()

JWT_SECRET = os.environ.get("JWT_SECRET")
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_MINUTES = int(os.environ.get("JWT_EXPIRE_MINUTES", "60"))

AUTH_USERNAME = os.environ.get("AUTH_USERNAME")
AUTH_PASSWORD_HASH = os.environ.get("AUTH_PASSWORD_HASH")

PBKDF2_ITERATIONS = 210_000

bearer_scheme = HTTPBearer(auto_error=False)


def validate_auth_config() -> None:
    """Проверить, что обязательные секреты заданы в окружении."""
    missing = [
        name
        for name, value in (
            ("JWT_SECRET", JWT_SECRET),
            ("AUTH_USERNAME", AUTH_USERNAME),
            ("AUTH_PASSWORD_HASH", AUTH_PASSWORD_HASH),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            "Missing required environment variables: "
            + ", ".join(missing)
            + ". Copy .env.example to .env and fill in the values."
        )


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), PBKDF2_ITERATIONS
    )
    return f"pbkdf2_sha256:{PBKDF2_ITERATIONS}:{salt}:{digest.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, iterations_raw, salt_hex, digest_hex = encoded.split(":")
        if algorithm != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            int(iterations_raw),
        )
        return hmac.compare_digest(digest.hex(), digest_hex)
    except (ValueError, TypeError):
        return False


def authenticate_user(username: str, password: str) -> bool:
    return (
        AUTH_USERNAME is not None
        and AUTH_PASSWORD_HASH is not None
        and username == AUTH_USERNAME
        and verify_password(password, AUTH_PASSWORD_HASH)
    )


def create_access_token(subject: str) -> str:
    if not JWT_SECRET:
        raise RuntimeError("JWT_SECRET is not configured")
    now = datetime.now(timezone.utc)
    payload = {
        "sub": subject,
        "iat": now,
        "exp": now + timedelta(minutes=JWT_EXPIRE_MINUTES),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def decode_token(token: str) -> dict:
    if not JWT_SECRET:
        raise RuntimeError("JWT_SECRET is not configured")
    try:
        return jwt.decode(
            token,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],
            options={"require": ["exp", "sub"]},
        )
    except jwt.ExpiredSignatureError as error:
        raise _unauthorized("Token expired") from error
    except jwt.InvalidTokenError as error:
        raise _unauthorized("Invalid token") from error


def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> str:
    if credentials is None:
        raise _unauthorized("Not authenticated")
    payload = decode_token(credentials.credentials)
    subject = payload.get("sub")
    if not isinstance(subject, str) or subject != AUTH_USERNAME:
        raise _unauthorized("Unknown user")
    return subject


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m src.api.security <password>")
    print(hash_password(sys.argv[1]))