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
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import yaml
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.config import ROOT, load_config

from .db import history, repository
from .db.models import PredictionHistory
from .exceptions import InvalidTurn, InvalidWorldData, WorldNotFound
from .schemas import (
    ErrorResponse,
    ForwardRequest,
    ForwardResponse,
    HistoryDeleted,
    HistoryItem,
    ModelInfo,
    ResponseTimeStats,
    StatsResponse,
    WorldDefinition,
    WorldEntitySummary,
    WorldState,
)

if TYPE_CHECKING:
    from vllm import LLM

DEFAULT_CONFIG_PATH = Path(os.getenv("CONFIG_PATH", str(ROOT / "configs/project.yaml")))
DEFAULT_WORLDS_DIR = Path(os.getenv("WORLDS_DIR", str(ROOT / "worlds")))

logger = logging.getLogger(__name__)

_llm_lock = threading.Lock()
_generation_lock = threading.Lock()
_llm: LLM | None = None


@lru_cache(maxsize=1)
def get_config() -> dict[str, Any]:
    return load_config(DEFAULT_CONFIG_PATH)


def _engine_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    """Готовит параметры запуска vLLM, сохраняя исходные настройки модели."""
    model: dict[str, Any] = cfg["model"]
    engine = model.get("engine")
    if not isinstance(engine, dict):
        return model
    settings = engine.copy()
    if "model" not in settings:
        settings["model"] = model["id"]
    return settings


def get_llm() -> LLM:
    global _llm
    with _llm_lock:
        if _llm is None:
            from src.inference import load_llm

            _llm = load_llm(_engine_settings(get_config()))
        return _llm


def llm_loaded() -> bool:
    return _llm is not None


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as error:
        raise InvalidWorldData(f"Invalid YAML: {path}") from error
    if not isinstance(data, dict):
        raise InvalidWorldData(f"YAML root must be a mapping: {path}")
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


def _load_world(world_id: str) -> dict[str, Any]:
    """Читает описание одного мира или сценария из соответствующего файла."""
    pack, separator, case_id = world_id.partition("/")
    filename = "scenarios.yaml" if separator else "setting.yaml"
    for directory in _pack_dirs():
        if directory.name != pack:
            continue
        path = directory / filename
        if not path.is_file():
            break
        data = _read_yaml(path)
        if not separator:
            return data
        cases: list[dict[str, Any]] = data.get("cases") or []
        for case in cases:
            if case.get("id") and str(case["id"]) == case_id:
                return case
    raise WorldNotFound(f"Unknown world_id: {world_id}")


def _world_defaults(
    world_id: str, data: dict[str, Any]
) -> tuple[str | None, str | None]:
    """Сценарии не наследуют правила и описание основного мира."""
    if "/" in world_id:
        return None, None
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


def _open_world(
    world_id: str, db: Session, *, reset: bool = False
) -> tuple[Path, dict[str, Any]]:
    data = _load_world(world_id)
    entities = data.get("initial_entities") or []
    path = repository.ensure_world(db, world_id, entities, reset=reset)
    return path, data


def world_state(world_id: str, db: Session, *, reset: bool = False) -> WorldState:
    _open_world(world_id, db, reset=reset)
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
        raise InvalidTurn(f"scene_id not found in world: {scene_id}")
    if kinds[scene_id] not in ("scene", "region"):
        raise InvalidTurn(f"scene_id is not a scene/region: {scene_id}")
    if actor_id not in kinds:
        raise InvalidTurn(f"actor_id not found in world: {actor_id}")
    if kinds[actor_id] not in ("character", "actor", "npc", "player"):
        raise InvalidTurn(f"actor_id is not a character/actor: {actor_id}")


def model_info(cfg: dict[str, Any]) -> ModelInfo:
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
    world_path, data = _open_world(req.world_id, db)
    _check_scene_and_actor(db, req.scene_id, req.actor_id)

    default_rules, default_setting = _world_defaults(req.world_id, data)
    world_rules = req.world_rules if req.world_rules is not None else default_rules
    setting = req.setting if req.setting is not None else default_setting

    turn = req.model_dump(
        include={"mode", "scene_id", "actor_id", "player_action", "event_trigger"}
    )
    if world_rules:
        turn["world_rules"] = world_rules
    if setting:
        turn["setting"] = setting

    turn_id = req.turn_id or uuid4().hex
    cfg = get_config()
    llm = get_llm()

    t0 = time.perf_counter()
    with _generation_lock:
        from src.runner import run_turn

        result = run_turn(llm, cfg, world_path, turn, turn_id)
    latency_ms = (time.perf_counter() - t0) * 1000

    return ForwardResponse.model_validate(
        {
            **result,
            "trace": result["trace"] if req.include_trace else None,
            "latency_ms": latency_ms,
            "world_id": req.world_id,
        }
    )


def record_prediction(
    db: Session,
    req: ForwardRequest,
    response: ForwardResponse | ErrorResponse | None,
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
