"""Бизнес-логика API: кэш конфига/LLM, реестр миров, вызов run_turn."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml

from src.config import ROOT, load_config

from .schemas import (
    CommittedEvent,
    ForwardRequest,
    ForwardResponse,
    ModelInfo,
    TechnicalCounters,
    WorldDefinition,
    WorldEntitySummary,
    WorldState,
)

DEFAULT_CONFIG_PATH = Path(os.getenv("CONFIG_PATH", str(ROOT / "configs/project.yaml")))
DEFAULT_WORLDS_DIR = Path(os.getenv("WORLDS_DIR", str(ROOT / "worlds")))
DEFAULT_DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT / "data" / "worlds")))

_llm_lock = threading.Lock()
_generation_lock = threading.Lock()
_world_init_lock = threading.Lock()
_llm_cache: dict[str, object] = {}


def get_config_path() -> Path:
    return DEFAULT_CONFIG_PATH


@lru_cache(maxsize=4)
def _load_config_cached(path_str: str) -> dict:
    return load_config(path_str)


def get_config() -> dict:
    return _load_config_cached(str(get_config_path()))


def _engine_settings(cfg: dict) -> dict:
    """vLLM LLM(...) получает kwargs движка.

    В runner.py видно, что cfg["model"]["engine"] используется отдельно
    (max_model_len), а load_llm(...) у вас в других скриптах принимает
    именно его. Если у вас load_llm вызывается иначе — поправьте только тут.
    """
    model = cfg["model"]
    engine = model.get("engine")
    return engine if isinstance(engine, dict) else model


def get_llm() -> object:
    path = str(get_config_path())
    with _llm_lock:
        if path not in _llm_cache:
            from src.inference import load_llm

            _llm_cache[path] = load_llm(_engine_settings(get_config()))
        return _llm_cache[path]


def llm_loaded() -> bool:
    return str(get_config_path()) in _llm_cache


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def _pack_dirs() -> list[Path]:
    root = DEFAULT_WORLDS_DIR
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir())


def _db_path_for(world_id: str) -> Path:
    safe = world_id.replace("/", "__").replace("\\", "__")
    if not safe or safe.startswith(".") or ".." in safe:
        raise ValueError(f"Invalid world_id: {world_id!r}")
    return DEFAULT_DATA_DIR / f"{safe}.db"


def list_world_definitions() -> list[WorldDefinition]:
    definitions: list[WorldDefinition] = []
    for pack_dir in _pack_dirs():
        pack = pack_dir.name

        setting_path = pack_dir / "setting.yaml"
        if setting_path.is_file():
            data = _read_yaml(setting_path)
            entities = data.get("initial_entities", [])
            definitions.append(WorldDefinition(
                world_id=pack,
                pack=pack,
                source="setting",
                name=str(data.get("name", pack)),
                description=str(data.get("premise", "")).strip(),
                entity_count=len(entities),
            ))

        scenarios_path = pack_dir / "scenarios.yaml"
        if scenarios_path.is_file():
            data = _read_yaml(scenarios_path)
            for case in data.get("cases", []) or []:
                case_id = case.get("id")
                if not case_id:
                    continue
                definitions.append(WorldDefinition(
                    world_id=f"{pack}/{case_id}",
                    pack=pack,
                    source="scenario",
                    name=str(case.get("title", case_id)),
                    description=str(case.get("player_action", "")).strip(),
                    scene_id=case.get("scene_id"),
                    actor_id=case.get("actor_id"),
                    player_action=case.get("player_action"),
                    entity_count=len(case.get("initial_entities", []) or []),
                ))
    return definitions


def get_world_definition(world_id: str) -> WorldDefinition:
    for definition in list_world_definitions():
        if definition.world_id == world_id:
            return definition
    raise KeyError(f"Unknown world_id: {world_id}")


def _initial_entities_for(world_id: str) -> list[dict]:
    definition = get_world_definition(world_id)
    if definition.source == "setting":
        path = DEFAULT_WORLDS_DIR / definition.pack / "setting.yaml"
        return list(_read_yaml(path).get("initial_entities", []) or [])
    case_id = world_id.split("/", 1)[1]
    path = DEFAULT_WORLDS_DIR / definition.pack / "scenarios.yaml"
    for case in _read_yaml(path).get("cases", []) or []:
        if case.get("id") == case_id:
            return list(case.get("initial_entities", []) or [])
    raise KeyError(f"Scenario case not found: {world_id}")


def _world_defaults(world_id: str) -> tuple[str | None, str | None]:
    """(world_rules, setting) из setting.yaml, если они там есть."""
    definition = get_world_definition(world_id)
    if definition.source != "setting":
        return None, None
    data = _read_yaml(DEFAULT_WORLDS_DIR / definition.pack / "setting.yaml")
    rules = data.get("rules")
    world_rules = "\n".join(f"- {r}" for r in rules) if isinstance(rules, list) else None
    parts: list[str] = []
    if data.get("premise"):
        parts.append(str(data["premise"]).strip())
    if data.get("tone"):
        parts.append(str(data["tone"]).strip())
    setting = "\n\n".join(parts) if parts else None
    return world_rules, setting


def ensure_world_initialized(world_id: str) -> Path:
    """Создать SQLite-файл мира из YAML, если его ещё нет."""
    get_world_definition(world_id)
    db_path = _db_path_for(world_id)
    if db_path.exists():
        return db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _world_init_lock:
        if db_path.exists():
            return db_path
        entities = _initial_entities_for(world_id)
        from src.engine.store import init_world

        init_world(db_path, entities)
    return db_path


def reset_world(world_id: str) -> Path:
    db_path = _db_path_for(world_id)
    with _world_init_lock:
        if db_path.exists():
            db_path.unlink()
    return ensure_world_initialized(world_id)


def world_state(world_id: str) -> WorldState:
    db_path = ensure_world_initialized(world_id)
    with sqlite3.connect(db_path) as db:
        current = db.execute("SELECT COALESCE(MAX(id), 0) FROM events").fetchone()[0]
        entities: list[WorldEntitySummary] = []
        for eid, description, state_json in db.execute(
            "SELECT id, description, state FROM entities ORDER BY id"
        ):
            state = json.loads(state_json)
            entities.append(WorldEntitySummary(
                id=eid, kind=state.get("kind"), description=description,
            ))
        events = [
            {"id": row[0], "scene_id": row[1], "text": row[2]}
            for row in db.execute("SELECT id, scene_id, text FROM events ORDER BY id")
        ]
    return WorldState(
        world_id=world_id, world_version=current, entities=entities, events=events,
    )


def _check_scene_and_actor(db_path: Path, scene_id: str, actor_id: str) -> None:
    with sqlite3.connect(db_path) as db:
        scene = db.execute("SELECT state FROM entities WHERE id = ?", (scene_id,)).fetchone()
        if not scene:
            raise ValueError(f"scene_id not found in world: {scene_id}")
        if json.loads(scene[0]).get("kind") not in ("scene", "region"):
            raise ValueError(f"scene_id is not a scene/region: {scene_id}")

        actor = db.execute("SELECT state FROM entities WHERE id = ?", (actor_id,)).fetchone()
        if not actor:
            raise ValueError(f"actor_id not found in world: {actor_id}")
        if json.loads(actor[0]).get("kind") not in ("character", "actor", "npc", "player"):
            raise ValueError(f"actor_id is not a character/actor: {actor_id}")


def _check_world_exists(world_id: str) -> None:
    get_world_definition(world_id)


def list_world_definitions_cached() -> list[WorldDefinition]:
    return list_world_definitions()



def model_info(cfg: dict) -> ModelInfo:
    model = cfg["model"]
    engine = model.get("engine", {})
    return ModelInfo(
        name=str(model.get("name") or engine.get("model") or "unknown"),
        base_model=engine.get("model"),
        adapter=model.get("lora_path"),
        lora_id=model.get("lora_id"),
        tools_in_system=bool(model.get("tools_in_system", False)),
        max_model_len=engine.get("max_model_len"),
        description=model.get("description"),
    )



def run_forward(req: ForwardRequest) -> ForwardResponse:
    cfg = get_config()
    llm = get_llm()

    world_path = ensure_world_initialized(req.world_id)
    _check_scene_and_actor(world_path, req.scene_id, req.actor_id)

    default_rules, default_setting = _world_defaults(req.world_id)
    world_rules = req.world_rules if req.world_rules is not None else default_rules
    setting = req.setting if req.setting is not None else default_setting

    turn: dict = {
        "mode": req.mode,
        "scene_id": req.scene_id,
        "actor_id": req.actor_id,
        "player_action": req.player_action,
        "event_trigger": req.event_trigger,
    }
    if world_rules:
        turn["world_rules"] = world_rules
    if setting:
        turn["setting"] = setting

    turn_id = req.turn_id or uuid4().hex

    t0 = time.perf_counter()
    with _generation_lock:
        from src.runner import run_turn

        result = run_turn(llm, cfg, world_path, turn, turn_id)
    latency_ms = (time.perf_counter() - t0) * 1000

    return ForwardResponse(
        turn_id=result["turn_id"],
        mode=result["mode"],
        stop_reason=result["stop_reason"],
        narration=result["narration"],
        rounds=result["rounds"],
        technical=TechnicalCounters(**result["technical"]),
        committed_events=[
            CommittedEvent.model_validate(event)
            for event in result["committed_events"]
        ],
        initial_context=result["initial_context"],
        actor_context_before=result["actor_context_before"],
        narration_context=result.get("narration_context"),
        trace=result["trace"] if req.include_trace else None,
        latency_ms=latency_ms,
        world_id=req.world_id,
    )