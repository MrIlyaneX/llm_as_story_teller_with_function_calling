from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sys
from datetime import datetime, timedelta, timezone
from getpass import getpass
from typing import Annotated, Any

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from .db.models import User
from .db.session import HistorySession, create_history_engine
from .exceptions import AuthConfigError, Unauthorized

try:
    from dotenv import load_dotenv
except ImportError:
    pass
else:
    load_dotenv()

JWT_SECRET = os.environ.get("JWT_SECRET")
JWT_ALGORITHM = "HS256"
try:
    JWT_EXPIRE_MINUTES = int(os.environ.get("JWT_EXPIRE_MINUTES", "60"))
except ValueError as error:
    raise AuthConfigError("JWT_EXPIRE_MINUTES must be an integer") from error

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
        raise AuthConfigError(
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


def bootstrap_admin(engine: Engine) -> None:
    """Сохранить действующие учетные данные администратора из окружения"""
    validate_auth_config()
    with Session(engine) as db, db.begin():
        db.merge(User(username=AUTH_USERNAME, password_hash=AUTH_PASSWORD_HASH))


def authenticate_user(db: Session, username: str, password: str) -> bool:
    user = db.get(User, username)
    return user is not None and verify_password(password, user.password_hash)


def create_access_token(subject: str) -> str:
    if not JWT_SECRET:
        raise AuthConfigError("JWT_SECRET is not configured")
    now = datetime.now(timezone.utc)
    payload = {
        "sub": subject,
        "iat": now,
        "exp": now + timedelta(minutes=JWT_EXPIRE_MINUTES),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_token(token: str) -> dict[str, Any]:
    if not JWT_SECRET:
        raise AuthConfigError("JWT_SECRET is not configured")
    try:
        return jwt.decode(
            token,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],
            options={"require": ["exp", "sub"]},
        )
    except jwt.ExpiredSignatureError as error:
        raise Unauthorized("Token expired") from error
    except jwt.InvalidTokenError as error:
        raise Unauthorized("Invalid token") from error


def get_current_user(
    db: HistorySession,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> str:
    if credentials is None:
        raise Unauthorized("Not authenticated")
    payload = decode_token(credentials.credentials)
    subject = payload.get("sub")
    with db.begin():
        if not isinstance(subject, str) or db.get(User, subject) is None:
            raise Unauthorized("Unknown user")
    return subject


def get_admin(user: Annotated[str, Depends(get_current_user)]) -> str:
    if user != AUTH_USERNAME:
        raise HTTPException(403, "Требуются права администратора")
    return user


def add_user(username: str) -> None:
    """Создать локальную учетную запись без передачи пароля в аргументах"""
    if not 1 <= len(username.strip()) <= 128 or username == AUTH_USERNAME:
        raise SystemExit("Недопустимое или зарезервированное имя")
    password = getpass("Пароль: ")
    if not 1 <= len(password) <= 256 or password != getpass("Повторите пароль: "):
        raise SystemExit("Проверьте длину и совпадение паролей")
    engine = create_history_engine()
    try:
        with Session(engine) as db, db.begin():
            if db.get(User, username) is not None:
                raise SystemExit("Пользователь уже существует")
            db.add(User(username=username, password_hash=hash_password(password)))
    finally:
        engine.dispose()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--add-user":
        add_user(sys.argv[2].strip())
    elif len(sys.argv) == 2:
        print(hash_password(sys.argv[1]))
    else:
        raise SystemExit(
            "python -m src.api.security <password> | --add-user <username>"
        )
