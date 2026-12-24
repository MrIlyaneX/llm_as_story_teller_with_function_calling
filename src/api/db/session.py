"""Для каждого запроса к игровому миру создаётся отдельная сессия SQLAlchemy."""

from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends
from sqlalchemy import URL, Engine, create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool


@lru_cache(maxsize=32)
def world_engine(path: Path) -> Engine:
    return create_engine(URL.create("sqlite", database=str(path)), poolclass=NullPool)


def get_db() -> Iterator[Session]:
    with Session() as db:
        yield db


DbSession = Annotated[Session, Depends(get_db)]
