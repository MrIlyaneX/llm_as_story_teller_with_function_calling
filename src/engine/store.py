"""Память мира: исходные сущности и атомарный журнал событий в SQLite."""

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, TypedDict, cast


class WorldEntity(TypedDict):
    id: str
    description: str
    state: dict[str, Any]


class WorldEvent(TypedDict):
    id: int
    scene_id: str
    text: str
    changes: list[dict[str, Any]]


def encoded(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def init_world(path: str | Path, initial_entities: list[dict[str, Any]]) -> None:
    """Создать новое хранилище; повторный вызов не меняет существующий мир."""
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS entities (
                id TEXT PRIMARY KEY, description TEXT NOT NULL, state TEXT NOT NULL,
                known_by TEXT NOT NULL, created_version INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, call_id TEXT UNIQUE NOT NULL,
                scene_id TEXT NOT NULL, text TEXT NOT NULL, known_by TEXT NOT NULL,
                changes TEXT NOT NULL, request TEXT NOT NULL, result TEXT NOT NULL);
        """)
        with db:
            if db.execute("SELECT 1 FROM entities LIMIT 1").fetchone():
                return
            for entity in initial_entities:
                state = dict(entity.get("state", {}))
                if "kind" in entity:
                    state["kind"] = entity["kind"]
                db.execute(
                    "INSERT INTO entities VALUES (?, ?, ?, ?, 0)",
                    (
                        entity["id"],
                        entity.get("description", ""),
                        encoded(state),
                        encoded(entity.get("known_by", [])),
                    ),
                )


def version(db: sqlite3.Connection) -> int:
    return cast(
        int, db.execute("SELECT COALESCE(MAX(id), 0) FROM events").fetchone()[0]
    )


def apply_change(entities: dict[str, WorldEntity], change: dict[str, Any]) -> None:
    identity = change["entity_id"]
    if identity not in entities:
        entities[identity] = {"id": identity, "description": "", "state": {}}
    entity = entities[identity]
    description = change["description"].strip()
    if description:
        entity["description"] = "\n".join(
            filter(None, [entity["description"], description])
        )
    entity["state"].update(change["state"])


def reconstruct(
    db: sqlite3.Connection, perspective: str
) -> tuple[dict[str, WorldEntity], list[WorldEvent]]:
    """Видимое состояние собирается без наследования скрытых полей мира."""
    entities: dict[str, WorldEntity] = {}
    events: list[WorldEvent] = []
    for identity, description, state, known_by in db.execute(
        "SELECT id, description, state, known_by FROM entities "
        "WHERE created_version = 0"
    ):
        if perspective == "world" or perspective in json.loads(known_by):
            entities[identity] = {
                "id": identity,
                "description": description,
                "state": json.loads(state),
            }
    for identity, scene, text, audience, changes in db.execute(
        "SELECT id, scene_id, text, known_by, changes FROM events ORDER BY id"
    ):
        if perspective != "world" and perspective not in json.loads(audience):
            continue
        changes = json.loads(changes)
        for change in changes:
            apply_change(entities, change)
        events.append(
            {"id": identity, "scene_id": scene, "text": text, "changes": changes}
        )
    return entities, events


def read_world(
    path: str | Path,
    query: str,
    perspective: str,
    max_records: int = 20,
    max_chars: int = 8000,
) -> dict[str, Any]:
    """Ограниченный поиск; отсутствие результата не доказывает отсутствие факта."""
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN")
        current = version(db)
        entities, events = reconstruct(db, perspective)
    terms = set(re.findall(r"\w+", query.casefold()))
    matches = []
    for kind, records in (("entities", entities.values()), ("events", events)):
        for record in records:
            text = encoded(record).casefold()
            score = sum(term in text for term in terms)
            if score or not terms:
                matches.append((score, kind, record))
    matches.sort(
        key=lambda item: (item[0], item[2]["id"] if item[1] == "events" else 0),
        reverse=True,
    )
    result: dict[str, Any] = {
        "ok": True,
        "world_version": current,
        "context": "Relevant recorded entities and events.",
        "entities": [],
        "events": [],
        "truncated": False,
    }
    for _, kind, record in matches:
        if len(result["entities"]) + len(result["events"]) >= max_records:
            result["truncated"] = True
            break
        result[kind].append(record)
        if len(encoded(result)) > max_chars:
            result[kind].pop()
            result["truncated"] = True
    return result


def record_event(
    path: str | Path,
    call_id: str,
    base_version: int,
    scene_id: str,
    text: str,
    known_by: list[str],
    changes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Проверить предложение целиком и сохранить событие одним коммитом."""
    request = encoded(
        {
            "base_version": base_version,
            "scene_id": scene_id,
            "text": text,
            "known_by": known_by,
            "changes": changes,
        }
    )
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        current = version(db)
        previous = db.execute(
            "SELECT request, result FROM events WHERE call_id = ?", (call_id,)
        ).fetchone()
        if previous:
            return (
                json.loads(previous[1])
                if previous[0] == request
                else {
                    "ok": False,
                    "error": "call_id_conflict",
                    "world_version": current,
                }
            )
        failure = {"ok": False, "world_version": current}
        if type(base_version) is not int or base_version != current:
            return {**failure, "error": "stale_version"}
        entities, _ = reconstruct(db, "world")
        if scene_id not in entities or entities[scene_id]["state"].get("kind") not in (
            "scene",
            "region",
        ):
            return {**failure, "error": "unknown_scene"}
        if (
            not isinstance(call_id, str)
            or not call_id
            or not isinstance(text, str)
            or not text.strip()
        ):
            return {**failure, "error": "invalid_event"}
        if not isinstance(changes, list):
            return {**failure, "error": "invalid_changes"}
        created = []
        for change in changes:
            if not isinstance(change, dict) or set(change) != {
                "operation",
                "entity_id",
                "description",
                "state",
            }:
                return {**failure, "error": "invalid_change"}
            operation, identity = change["operation"], change["entity_id"]
            if (
                operation not in ("create", "update")
                or not isinstance(identity, str)
                or not identity
                or not isinstance(change["description"], str)
                or not isinstance(change["state"], dict)
            ):
                return {**failure, "error": "invalid_change"}
            if (operation == "create" and identity in entities) or (
                operation == "update" and identity not in entities
            ):
                return {
                    **failure,
                    "error": "identity_conflict"
                    if operation == "create"
                    else "unknown_entity",
                }
            if operation == "create":
                created.append(identity)
            apply_change(entities, change)
        if not isinstance(known_by, list) or any(
            not isinstance(actor, str)
            or actor not in entities
            or entities[actor]["state"].get("kind")
            not in ("character", "actor", "npc", "player")
            for actor in known_by
        ):
            return {**failure, "error": "unknown_audience"}
        cursor = db.execute(
            "INSERT INTO events(call_id, scene_id, text, known_by, "
            "changes, request, result) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                call_id,
                scene_id,
                text,
                encoded(known_by),
                encoded(changes),
                request,
                "{}",
            ),
        )
        event_id = cursor.lastrowid
        result = {
            "ok": True,
            "event_id": event_id,
            "world_version": event_id,
            "created_ids": created,
        }
        db.execute(
            "UPDATE events SET result = ? WHERE id = ?", (encoded(result), event_id)
        )
        for identity in created:
            entity = entities[identity]
            db.execute(
                "INSERT INTO entities VALUES (?, ?, ?, ?, ?)",
                (
                    identity,
                    entity["description"],
                    encoded(entity["state"]),
                    encoded(known_by),
                    event_id,
                ),
            )
        return result
