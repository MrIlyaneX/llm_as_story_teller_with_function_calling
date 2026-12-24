"""Модуль отвечает за создание, чтение и сброс игровых миров в SQLite."""

import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.config import ROOT
from src.engine.store import init_world

from .models import Entity, Event
from .session import world_engine

DEFAULT_DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT / "data" / "worlds")))
_world_init_lock = threading.Lock()


def _db_path_for(world_id: str) -> Path:
    safe = world_id.replace("/", "__").replace("\\", "__")
    if not safe or safe.startswith(".") or ".." in safe:
        raise ValueError(f"Invalid world_id: {world_id!r}")
    return DEFAULT_DATA_DIR / f"{safe}.db"


def ensure_world(
    db: Session,
    world_id: str,
    load_entities: Callable[[str], list[dict[str, Any]]],
    *,
    reset: bool = False,
) -> Path:
    path = _db_path_for(world_id)
    with _world_init_lock:
        if reset or not path.exists():
            entities = load_entities(world_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            if reset:
                path.unlink(missing_ok=True)
            init_world(path, entities)
    db.bind = world_engine(path)
    return path


def read_world_state(
    db: Session,
) -> tuple[int, list[tuple[str, str | None, str]], list[tuple[int, str, str]]]:
    with db.begin():
        db.connection().exec_driver_sql("BEGIN")
        entities = [
            (entity.id, entity.state.get("kind"), entity.description)
            for entity in db.scalars(select(Entity).order_by(Entity.id))
        ]
        events = [
            (event.id, event.scene_id, event.text)
            for event in db.scalars(select(Event).order_by(Event.id))
        ]
    current = events[-1][0] if events else 0
    return current, entities, events


def entity_kinds(db: Session, scene_id: str, actor_id: str) -> dict[str, str | None]:
    query = select(Entity.id, Entity.state).where(Entity.id.in_((scene_id, actor_id)))
    with db.begin():
        return {eid: state.get("kind") for eid, state in db.execute(query)}
