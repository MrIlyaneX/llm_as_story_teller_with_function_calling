"""Для игрового мира и истории запросов используются разные сессии SQLAlchemy."""

import os
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy import URL, Engine, create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool

from src.config import ROOT

from .models import HistoryBase


def data_dir() -> Path:
    return Path(os.getenv("DATA_DIR", str(ROOT / "data" / "worlds")))


@lru_cache(maxsize=32)
def world_engine(path: Path) -> Engine:
    return create_engine(URL.create("sqlite", database=str(path)), poolclass=NullPool)


def get_db() -> Iterator[Session]:
    with Session() as db:
        yield db


def create_history_engine() -> Engine:
    database_url = os.getenv("DATABASE_URL")
    if database_url:
        engine = create_engine(database_url, pool_pre_ping=True)
    else:
        path = data_dir() / "history.sqlite3"
        path.parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(URL.create("sqlite", database=str(path)))
    if engine.dialect.name == "sqlite":
        HistoryBase.metadata.create_all(engine)
    return engine


def get_history_db(request: Request) -> Iterator[Session]:
    with Session(request.app.state.history_engine) as db:
        yield db


DbSession = Annotated[Session, Depends(get_db)]
HistorySession = Annotated[Session, Depends(get_history_db)]
