"""Бизнес-логика API: кэш конфига/LLM, реестр миров, вызов run_turn."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import fmean, quantiles
from typing import Any
from uuid import uuid4

import yaml
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.config import ROOT, load_config

from .db import history, repository
from .db.models import PredictionHistory
from .schemas import (
    CommittedEvent,
    ForwardError,
    ForwardRequest,
    ForwardResponse,
    HistoryDeleted,
    HistoryItem,
    ModelInfo,
    ResponseTimeStats,
    StatsResponse,
    TechnicalCounters,
    WorldDefinition,
    WorldEntitySummary,
    WorldState,
)

DEFAULT_CONFIG_PATH = Path(os.getenv("CONFIG_PATH", str(ROOT / "configs/project.yaml")))
DEFAULT_WORLDS_DIR = Path(os.getenv("WORLDS_DIR", str(ROOT / "worlds")))

logger = logging.getLogger(__name__)

_llm_lock = threading.Lock()
_generation_lock = threading.Lock()
_llm_cache: dict[str, object] = {}


def get_config_path() -> Path:
    return DEFAULT_CONFIG_PATH


@lru_cache(maxsize=4)
def _load_config_cached(path_str: str) -> dict:
    return load_config(path_str)


def get_config() -> dict:
    return _load_config_cached(str(get_config_path()))


def _engine_settings(cfg: dict) -> dict:
    """Готовит параметры запуска vLLM, сохраняя исходные настройки модели."""
    model = cfg["model"]
    engine = model.get("engine")
    if not isinstance(engine, dict):
        return model
    settings = engine.copy()
    if "model" not in settings:
        settings["model"] = model["id"]
    return settings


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


def _initial_entities_for(world_id: str) -> list[dict[str, Any]]:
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
    """Возвращает правила и описание мира, если они заданы в файле setting.yaml."""
    definition = get_world_definition(world_id)
    if definition.source != "setting":
        return None, None
    data = _read_yaml(DEFAULT_WORLDS_DIR / definition.pack / "setting.yaml")
    rules = data.get("rules")
    world_rules = (
        "\n".join(f"- {r}" for r in rules) if isinstance(rules, list) else None
    )
    parts: list[str] = []
    if data.get("premise"):
        parts.append(str(data["premise"]).strip())
    if data.get("tone"):
        parts.append(str(data["tone"]).strip())
    setting = "\n\n".join(parts) if parts else None
    return world_rules, setting


def ensure_world_initialized(
    world_id: str, db: Session, *, reset: bool = False
) -> Path:
    get_world_definition(world_id)
    return repository.ensure_world(db, world_id, _initial_entities_for, reset=reset)


def world_state(world_id: str, db: Session, *, reset: bool = False) -> WorldState:
    ensure_world_initialized(world_id, db, reset=reset)
    current, entities, events = repository.read_world_state(db)
    return WorldState(
        world_id=world_id,
        world_version=current,
        entities=[
            WorldEntitySummary(id=eid, kind=kind, description=description)
            for eid, kind, description in entities
        ],
        events=[
            {"id": eid, "scene_id": scene, "text": text}
            for eid, scene, text in events
        ],
    )


def _check_scene_and_actor(db: Session, scene_id: str, actor_id: str) -> None:
    kinds = repository.entity_kinds(db, scene_id, actor_id)
    if scene_id not in kinds:
        raise ValueError(f"scene_id not found in world: {scene_id}")
    if kinds[scene_id] not in ("scene", "region"):
        raise ValueError(f"scene_id is not a scene/region: {scene_id}")
    if actor_id not in kinds:
        raise ValueError(f"actor_id not found in world: {actor_id}")
    if kinds[actor_id] not in ("character", "actor", "npc", "player"):
        raise ValueError(f"actor_id is not a character/actor: {actor_id}")


def _check_world_exists(world_id: str) -> None:
    get_world_definition(world_id)


def list_world_definitions_cached() -> list[WorldDefinition]:
    return list_world_definitions()



def model_info(cfg: dict) -> ModelInfo:
    model = cfg["model"]
    engine = model.get("engine", {})
    base_model = engine.get("model") or model.get("id")
    return ModelInfo(
        name=str(model.get("name") or base_model or "unknown"),
        base_model=base_model,
        adapter=model.get("lora_path"),
        lora_id=model.get("lora_id"),
        tools_in_system=bool(model.get("tools_in_system", False)),
        max_model_len=engine.get("max_model_len"),
        description=model.get("description"),
    )



def run_forward(req: ForwardRequest, db: Session) -> ForwardResponse:
    cfg = get_config()
    llm = get_llm()

    world_path = ensure_world_initialized(req.world_id, db)
    _check_scene_and_actor(db, req.scene_id, req.actor_id)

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


def record_prediction(
    db: Session,
    req: ForwardRequest,
    response: ForwardResponse | ForwardError | None,
    status_code: int,
    response_time_ms: float,
) -> None:
    model_id = None
    if isinstance(response, ForwardResponse):
        model_id = model_info(get_config()).base_model
    prediction = PredictionHistory(
        model_id=model_id,
        request=req.model_dump(mode="json"),
        response=response.model_dump(mode="json") if response else None,
        status_code=status_code,
        response_time_ms=response_time_ms,
    )
    try:
        history.save_prediction(db, prediction)
    except SQLAlchemyError as error:
        # Движок уже мог изменить мир, поэтому возвращаем игроку результат хода.
        logger.error("Не удалось записать запрос в историю (%s).", type(error).__name__)


def prediction_history(
    db: Session, world_id: str | None, limit: int, offset: int
) -> list[HistoryItem]:
    records = history.list_predictions(db, world_id, limit, offset)
    return [HistoryItem.model_validate(record) for record in records]


def prediction_stats(db: Session) -> StatsResponse:
    records = history.prediction_timings(db)
    counts = Counter(status for status, _ in records)
    times = [elapsed for _, elapsed in records]
    successful = sum(count for status, count in counts.items() if 200 <= status < 300)
    timing = None
    if times:
        if len(times) == 1:
            p50 = p95 = p99 = times[0]
        else:
            percentiles = quantiles(times, n=100, method="inclusive")
            p50, p95, p99 = percentiles[49], percentiles[94], percentiles[98]
        timing = ResponseTimeStats(mean=fmean(times), p50=p50, p95=p95, p99=p99)
    return StatsResponse(
        total_requests=len(times),
        successful_requests=successful,
        failed_requests=len(times) - successful,
        by_status=dict(counts),
        response_time_ms=timing,
    )


def clear_history(db: Session) -> HistoryDeleted:
    return HistoryDeleted(deleted=history.delete_predictions(db))
